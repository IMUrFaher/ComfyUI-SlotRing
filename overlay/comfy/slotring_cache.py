# -*- coding: utf-8 -*-
"""slotring_cache —— requant 缓存子系统。

锁页宿主内存（`_cache_*` 池/隔离区 + `_ring_requant_*` 存取）。
锁页注册一律走 comfy.slotring_hostpin 账本；ops.py 保留 re-export。
"""
import logging
import os
import threading
import time
import weakref

import torch

import comfy.memory_management
import comfy.slotring_config as slotring_config
import comfy.slotring_guard as slotring_guard
import comfy.slotring_hostpin as slotring_hostpin
import comfy_aimdo.host_buffer
import comfy_aimdo.torch


_RING_DIAG = slotring_config.env("COMFY_RING_DIAG", "0") == "1"


# ===== 一次性 requant 缓存 =====
# 仅当环模块（prefetch["ring"] is True）且 COMFY_RING_REQUANT_MATCH=1 时启用：
#   首次 cast 执行 dequant → lowvram/LoRA → requantize_from_float，
#   结果写入 pinned 宿主缓冲并替换 H2D 权重源；后续 cast 直接命中跳过重算。
# 缓存键包含 dtype/device/compute_dtype/seed_key/LoRA patch 指纹；
# 含 weight_function、update_weight 或非 QuantizedTensor 时跳过缓存、按块重算。
_MEM_FIX = slotring_config.env("COMFY_MEM_FIX", "1") == "1"


_RING_REQ_ST = {"n": 0, "hit": 0, "miss": 0, "skip_fns": 0, "skip_other": 0,
                "skip_room": 0, "fail": 0, "d2h_s": 0.0, "bytes": 0}


# D2H 用独立拷贝流，与冷轮后续块的计算重叠；下一次 pin_modules 前等待完成
# （见 overlay/comfy/model_prefetch.py 的 hook）。只在 env=1 + 环模块时使用。
_RING_REQ_D2H = {"stream": None, "ev": None, "n": 0}


# 压力下按 LRU 驱逐 pinned 缓存；条目带 H2D 完成事件，在飞的跳过。
_CACHE_LOCK = threading.RLock()


_CACHE_MODS = []            # weakref.ref(module)，跨模块按 LRU 驱逐用


_CACHE_MOD_IDS = set()      # id(module)，防重复登记


_CACHE_LRU = {"tick": 0}


_CACHE_EV = {"n": 0, "bytes": 0, "last_avail_gb": -1.0, "busy_skip": 0}


_CACHE_FLOOR_GB = float(slotring_config.env("COMFY_RING_CACHE_FLOOR_GB", "4") or 0)


_CACHE_TARGET_GB = float(slotring_config.env("COMFY_RING_CACHE_TARGET_GB",
                                        "%g" % (_CACHE_FLOOR_GB + 4)) or 0)


# 真正见底才驱逐。低于 floor 只停止进新条目，不动已有条目：一条缓存被赶掉，
# 下一步就得用一整块 dequant+LoRA+requant 换回来，比少缓存一条贵得多；
# 反复"驱逐→重算→再填"会让每一步都缺同一批块。
_CACHE_HARD_GB = max(1.0, _CACHE_FLOOR_GB * 0.5)


_CACHE_CHK = {"t": 0.0}


def _cache_avail_gb():
    """系统可用物理内存（GB）。拿不到返回 -1 ⇒ 调用方不驱逐（不干预）。"""
    try:
        import comfy.system_memory as _sm
        return float(_sm.virtual_memory_available()) / (1 << 30)
    except Exception:
        return -1.0


def _cache_can_admit(need):
    """再放一条缓存会不会把可用内存压到 floor 以下。压到就不放。
    拿不到内存数字时照放（与旧行为一致，不因测量失败而少缓存）。"""
    avail = _cache_avail_gb()
    if avail < 0:
        return True
    return avail - need / float(1 << 30) >= _CACHE_FLOOR_GB


def _cache_touch(entry):
    _CACHE_LRU["tick"] += 1
    entry["tick"] = _CACHE_LRU["tick"]


def _cache_register(s):
    with _CACHE_LOCK:
        if id(s) in _CACHE_MOD_IDS:
            return
        try:
            _CACHE_MODS.append(weakref.ref(s))
            _CACHE_MOD_IDS.add(id(s))
        except Exception:
            pass


# 缓存宿主缓冲走 aimdo HostBuffer + cudart 注册：torch 的 pin_memory 释放后内存
# 这条路 unregister + truncate(0) 即真释放。HostBuffer 对象只进池、永不给 GC
# 回收（hostbuf_free 路径不稳）；空 buffer 只剩 VA 预留，不占物理页。
_CACHE_HB_POOL = []


def _cache_hb_take(need):
    with _CACHE_LOCK:
        for i, hb in enumerate(_CACHE_HB_POOL):
            if getattr(hb, "size", 1) == 0 and getattr(hb, "_cache_max", 0) >= need:
                del _CACHE_HB_POOL[i]
                return hb
    return None


def _cache_hb_park(hb):
    try:
        if getattr(hb, "size", 0):
            hb.truncate(0, do_unregister=False)
    except Exception:
        pass
    with _CACHE_LOCK:
        _CACHE_HB_POOL.append(hb)


_CACHE_HB_QUARANTINE = []      # 注册状态不明的缓冲：只保活、绝不重入池


_CUDA_HOST_ALREADY_REGISTERED = 712


def _cache_hb_quarantine(hb, why):
    with _CACHE_LOCK:
        _CACHE_HB_QUARANTINE.append(hb)
    if not globals().get("_CACHE_QUARANTINE_LOGGED"):
        globals()["_CACHE_QUARANTINE_LOGGED"] = True
        logging.warning("[ring-requant-cache] 宿主缓冲隔离（%s）：不再重入池", why)


def _cache_host_alloc(size):
    """注册宿主缓冲：优先取池，extend 后 cudart 注册成 pinned。
    失败时隔离（不入池）并抛错（调用方回退每块 requant）。"""
    import comfy_aimdo.host_buffer as _hbmod
    from_pool = True
    hb = _cache_hb_take(size)
    if hb is None:
        from_pool = False
        hb = _hbmod.HostBuffer(0, prewarm=0, max_grow_size=int(size), mark_cold=False)
        hb._cache_max = int(size)
    try:
        ptr = hb.extend(int(size), register=False)
        if not ptr:
            raise RuntimeError("hostbuf extend failed")
        t = comfy_aimdo.torch.hostbuf_to_tensor(hb)[:int(size)]
        if t.numel() * t.element_size() < int(size):
            raise RuntimeError("hostbuf extend clipped")
        rc = comfy.pinned_memory.host_register(t.data_ptr(), int(size), 1, hostbuf=hb)
        if rc == _CUDA_HOST_ALREADY_REGISTERED:
            # 已有注册可能只是【包含】本指针。拿本指针盲注销 ⇒ ROCclr
            # "Memobj map does not have ptr" __fastfail（0xC0000409，DiT 块 0 会崩）。
            # 只按账上基址清重叠注册；账上没有 ⇒ 放弃
            if comfy.pinned_memory.host_recover_already_registered(t.data_ptr(), int(size)):
                rc = comfy.pinned_memory.host_register(t.data_ptr(), int(size), 1, hostbuf=hb)
        if rc != 0:
            comfy.model_management.discard_cuda_async_error()
            if not globals().get("_CACHE_REGFAIL_LOGGED"):
                globals()["_CACHE_REGFAIL_LOGGED"] = True
                logging.warning("[ring-requant-cache] cudaHostRegister 失败 rc=%d size=%.1fMB pool=%s；后续同类只计数",
                                rc, size / 1048576.0, from_pool)
            raise RuntimeError("cudaHostRegister failed for requant cache rc=%d" % rc)
        return hb, t
    except Exception:
        # 失败后绝不回池：注册状态可能仍残留在同一 VA 上，重入池会让每个复用者
        # 永久撞 712。隔离 = 只保活该对象，不 truncate、不再取用。
        _cache_hb_quarantine(hb, "alloc-fail")
        raise


def _cache_entry_release(e, force=False):
    """真释放条目的宿主缓冲：先确保没有在飞拷贝（fill 事件 sync、store 的 D2H
    等全局事件），再注销注册、truncate 还物理页。ev 为 None（fill 在飞）且非
    force 时返回 False，交还调用方跳过。"""
    ev = e.get("ev", "never")
    if ev is None and not force:
        return False
    if ev == "never":
        _ring_requant_wait_d2h("cache-release")
    elif ev is not None:
        try:
            ev.synchronize()
        except Exception:
            if not force:
                return False
    hb = e.pop("hb", None)
    buf = e.pop("buf", None)
    e.pop("host", None)
    _unreg_fail = False
    if buf is not None:
        try:
            # 走账本：基址不在账上 ⇒ 已被别处注销（截断路径），按已注销处理；
            # 绝不向驱动提交未登记的注销（同 _cache_host_alloc 的根修）。
            _urc = comfy.pinned_memory.host_unregister(buf.data_ptr())
            _unreg_fail = (_urc is not None and _urc != 0)
        except Exception:
            _unreg_fail = True
    if _unreg_fail:
        _RING_REQ_ST["unreg_fail"] = _RING_REQ_ST.get("unreg_fail", 0) + 1
        if hb is not None:
            _cache_hb_quarantine(hb, "unregister-fail")
        return True
    if hb is not None:
        _cache_hb_park(hb)
    return True


def _cache_make_room(need_bytes=0, device=None):
    """可用内存真正见底（< hard）时才按 LRU 驱逐，直到回到 target。
    floor 与 hard 之间只由 _cache_can_admit 挡住新条目，已有条目保留。
    返回释放的字节数。失败/拿不到内存数字 ⇒ 不驱逐、不改行为。"""
    target = max(_CACHE_TARGET_GB, _CACHE_FLOOR_GB)
    avail = _cache_avail_gb()
    if avail < 0:
        return 0
    _CACHE_EV["last_avail_gb"] = avail
    if avail >= _CACHE_HARD_GB:
        return 0
    picked = []
    with _CACHE_LOCK:
        for wr in list(_CACHE_MODS):
            s = wr()
            if s is None:
                continue
            cache = getattr(s, "_ring_match_cache", None)
            if not cache:
                continue
            for k, e in list(cache.items()):
                if not isinstance(e, dict) or e.get("buf") is None:
                    continue
                picked.append((float(e.get("tick", 0.0)), wr, k))
        picked.sort(key=lambda x: x[0])
        freed = 0
        n_ev = 0
        for _tick, wr, k in picked:
            s = wr()
            if s is None:
                continue
            cache = getattr(s, "_ring_match_cache", None)
            e = cache.get(k) if isinstance(cache, dict) else None
            if not isinstance(e, dict) or e.get("buf") is None:
                continue
            try:
                _n = int(e["buf"].numel())
            except Exception:
                _n = 0
            if not _cache_entry_release(e):
                # 已交给某个工人，拷贝正在飞；下一次再收
                _CACHE_EV["busy_skip"] += 1
                continue
            cache.pop(k, None)
            freed += _n
            n_ev += 1
            _CACHE_EV["n"] += 1
            _CACHE_EV["bytes"] += _n
            _RING_REQ_ST["bytes"] = max(0, _RING_REQ_ST.get("bytes", 0) - _n)
            if _cache_avail_gb() >= target:
                break
    if freed:
        logging.warning("[ring-requant-cache] 压力驱逐 %d 项 / %.2fGB（可用 %.2fGB < %.1fGB 硬门槛"
                        " ⇒ 目标 %.1fGB；累计 %d 项 / %.2fGB）",
                        n_ev, freed / (1 << 30), avail, _CACHE_HARD_GB, target,
                        _CACHE_EV["n"], _CACHE_EV["bytes"] / (1 << 30))
    # pin 池不在这里回收：注销会碰到别的分片正在读的宿主内存，只能放在装载/卸载边界。
    return freed


def release_all(reason="load"):
    """释放全部模块的 requant 缓存，把 pinned 宿主内存还给系统。

    调用点必须在【装载方开始读权重文件之前】：缓存允许把宿主可用压到
    _CACHE_FLOOR_GB，而下一个模型的权重文件要靠页缓存顺序读进来；等到
    驱逐/收尾路径再放，读盘已经在缺页上打转。
    返回释放字节数。"""
    holder = _CACHE_MODS
    with _CACHE_LOCK:
        refs = list(holder)
    total = 0
    n = 0
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    for wr in refs:
        s = wr()
        if s is None:
            continue
        try:
            b = int(_cache_drop_module(s, all_entries=True))
        except Exception:
            b = 0
        if b:
            total += b
            n += 1
    if total:
        logging.info("[ring-requant-cache] 装载前释放 %d 个模块 %.2fGB pinned 缓存（reason=%s）",
                     n, total / (1 << 30), reason)
    return total


def _cache_drop_module(s, all_entries=False):
    """释放一个模块的全部 requant 缓存（真释放：注销注册 + truncate 还物理页）。
    有拷贝在飞（ev 为 None）的条目默认跳过，下次再收；卸载路径可以 all_entries=True。
    返回释放字节数。"""
    cache = getattr(s, "_ring_match_cache", None)
    if not cache:
        return 0
    if all_entries:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
    freed = 0
    with _CACHE_LOCK:
        for k, e in list(cache.items()):
            if not isinstance(e, dict) or e.get("buf") is None:
                cache.pop(k, None)
                continue
            try:
                _n = int(e["buf"].numel())
            except Exception:
                _n = 0
            if not _cache_entry_release(e, force=all_entries):
                continue
            cache.pop(k, None)
            freed += _n
            _RING_REQ_ST["bytes"] = max(0, _RING_REQ_ST.get("bytes", 0) - _n)
    return freed


def _ring_requant_key(s, param_key, orig, dtype, device, compute_dtype,
                      want_requant, update_weight, lowvram_fn, fns):
    """缓存键：所有会影响 requant 结果的输入（含 LoRA patch 指纹）。
    注意：不能用 id(lowvram_fn)/id(patch tensor) —— ComfyUI 每次执行可能
    改用稳定的 patch 列表身份：LoRA key + 强度序列 + patch 数。"""
    try:
        _lv_key = getattr(lowvram_fn, "key", None)
        _patches = getattr(lowvram_fn, "patches", None)
        _pl = _patches.get(_lv_key, ()) if (isinstance(_patches, dict) and _lv_key is not None) else ()
        _pk = (str(_lv_key), tuple(round(float(p[0]), 6) for p in _pl),
               len(_pl), len(_patches) if isinstance(_patches, dict) else 0)
    except Exception:
        _pk = (None, (), 0, 0)
    return (param_key, str(dtype), str(device), str(compute_dtype),
            bool(want_requant), bool(update_weight), getattr(s, "seed_key", None),
            str(getattr(orig, "dtype", None)), tuple(getattr(orig, "shape", ())),
            _pk, len(fns))


def _ring_requant_cache_store(s, param_key, key, y, shape_hint=None):
    """把 y（GPU QuantizedTensor）精确复制到 pinned 宿主缓冲并登记为模块缓存。
    环的 fill（cast_modules_with_vbar）在后续轮次直接用这份宿主张量作为 H2D 源；
    不修改 s.weight / 不替换 Parameter / 不碰 comfy 的 pin 存储。
    返回字节数。任何异常由调用方捕获并回退到每块 requant。"""
    import time as _t
    _t0 = _t.perf_counter()
    need = int(comfy.memory_management.vram_aligned_size(y))
    _cache_register(s)
    # 装不下就不装（已有条目保持不动）；只有真正见底才走 _cache_make_room 的 LRU。
    if _MEM_FIX:
        try:
            if not _cache_can_admit(need):
                _RING_REQ_ST["skip_room"] = _RING_REQ_ST.get("skip_room", 0) + 1
                return 0
        except Exception:
            pass

    buf_hb, buf = _cache_host_alloc(need)
    dst = comfy.memory_management.interpret_gathered_like([y], buf)[0]
    di, _ = dst.__tensor_flatten__()
    si, _ = y.__tensor_flatten__()
    _st = _RING_REQ_D2H
    if _st["stream"] is None:
        _st["stream"] = torch.cuda.Stream(device=y.device)
    _cur = torch.cuda.current_stream(y.device)
    _ev0 = torch.cuda.Event()
    _ev0.record(_cur)
    _st["stream"].wait_event(_ev0)  # 等 y 的 requant 完成，不阻塞消费线程
    with torch.cuda.stream(_st["stream"]):
        with torch.no_grad():
            for a, b in zip(di, si):
                # ★ 跨流分配器防复用：D2H 在专用流上异步读 y 的内部张量，
                # 若不 record_stream，y 在消费流结束块后可能被 caching allocator
                try:
                    getattr(y, b).record_stream(_st["stream"])
                except Exception:
                    pass
                getattr(dst, a).copy_(getattr(y, b), non_blocking=True)
        _ev1 = torch.cuda.Event()
        _ev1.record(_st["stream"])
    _st["ev"] = _ev1  # 流内有序：最后一个事件覆盖此前所有 D2H
    _st["n"] += 1
    cache = getattr(s, "_ring_match_cache", None)
    if cache is None:
        cache = {}
        object.__setattr__(s, "_ring_match_cache", cache)
    # 同一个 param_key 只保留一份缓存：换 LoRA 时旧键丢弃并真释放，不叠加。
    with _CACHE_LOCK:
        for _k2 in [k for k, e in cache.items()
                    if isinstance(e, dict) and e.get("param_key") == param_key and k != key]:
            _e2 = cache.get(_k2)
            if _e2 is None:
                continue
            # 先释放、成功后才摘除：在飞（ev None）的条目留在表里下次再收，
            # 直接 pop 会把它的注册/宿主缓冲丢在半空（VA 复用后撞 712 或崩溃）。
            if not _cache_entry_release(_e2):
                continue
            cache.pop(_k2, None)
            try:
                _n2 = int(_e2["buf"].numel())
                _RING_REQ_ST["bytes"] = max(0, _RING_REQ_ST.get("bytes", 0) - _n2)
            except Exception:
                pass
            _RING_REQ_ST["replaced"] = _RING_REQ_ST.get("replaced", 0) + 1
    _entry = {"host": dst, "buf": buf, "hb": buf_hb, "param_key": param_key, "ev": "never"}
    with _CACHE_LOCK:
        cache[key] = _entry
        _cache_touch(_entry)
        if param_key == "weight":
            try:
                object.__setattr__(s, "_ring_cache_owner", True)
            except Exception:
                pass
    _RING_REQ_ST["d2h_s"] += _t.perf_counter() - _t0
    _RING_REQ_ST["bytes"] += need
    if _RING_DIAG or _RING_REQ_ST["miss"] <= 3:
        logging.info("[ring-requant-cache] store mod=%s key=%s bytes=%.1fMB enqueue=%.1fms",
                     tuple(shape_hint or getattr(y, "shape", ())), key[0],
                     need / 1048576.0, (_t.perf_counter() - _t0) * 1000.0)
    return need


def _ring_requant_stat(s=None, hit=False):
    st = _RING_REQ_ST
    st["n"] += 1
    if hit:
        st["hit"] += 1
    if st["n"] % 25 == 0:
        try:
            _pin_gb = float(comfy.model_management.TOTAL_PINNED_MEMORY) / (1 << 30)
        except Exception:
            _pin_gb = -1.0
        logging.info("[ring-requant-cache] calls=%d hit=%d miss=%d skip_fns=%d "
                     "skip_other=%d replaced=%d fail=%d enqueue=%.3fs d2h_wait=%.3fs bytes=%.2fGB "
                     "| 宿主可用=%.2fGB comfy-pin=%.2fGB 驱逐=%d 项/%.2fGB",
                     st["n"], st["hit"], st["miss"], st["skip_fns"], st["skip_other"],
                     st.get("replaced", 0),
                     st["fail"], st["d2h_s"], st.get("d2h_sync_s", 0.0),
                     st["bytes"] / (1 << 30), _cache_avail_gb(), _pin_gb,
                     _CACHE_EV["n"], _CACHE_EV["bytes"] / (1 << 30))


def _ring_requant_wait_d2h(reason=""):
    """等待异步 D2H 完成（下一次环 pin 前调用；流内有序，等最后一个事件即可）。"""
    st = _RING_REQ_D2H
    ev = st.get("ev")
    if ev is None:
        return
    import time as _t
    _t0 = _t.perf_counter()
    ev.synchronize()
    _w = _t.perf_counter() - _t0
    _RING_REQ_ST["d2h_sync_s"] = _RING_REQ_ST.get("d2h_sync_s", 0.0) + _w
    st["ev"] = None
    if _RING_DIAG:
        logging.info("[ring-requant-cache] d2h wait=%.3fs reason=%s", _w, reason)
