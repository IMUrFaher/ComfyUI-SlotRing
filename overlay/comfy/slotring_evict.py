# -*- coding: utf-8 -*-
"""slotring_evict —— 驱逐/装载决策的单一实现。

这里住的是：环装载预算（_slotring_incoming_need/_need_evict/_vbar_estimate/
_param_bytes）、驱逐三件套（_evict_release_pins/_evict_drop_tensors/
_reset_model_vbar）、cast 缓冲清理（_drop_cast_buffers）、压力驱逐
（pressure_evict + _PRESSURE_EVICT_*）与拷贝采集计数 _CG。

规矩（新调用点必须遵守）：
1. 上游符号（LoadedModel/load_models_gpu/free_memory/current_loaded_models/
   …）留在 comfy.model_management——本模块引用它们一律走函数内
   `import comfy.model_management as _mm` 属性式访问（顶层互 import 会成环）。
2. `_CG` 是原地累加的共享 dict（slotring_core 做 pin 前后差分、fast_read 侧
   累加）：**禁止任何形式的 `mm._CG = ...` / `_CG = ...` 重绑定**，否则
   `_mm` 属性读取。
4. 环境变量读取一律 comfy.slotring_config.env。
"""

import logging
import gc
import torch
import comfy.slotring_config as slotring_config
import comfy.slotring_guard as slotring_guard
def _reset_model_vbar(lm):
    """环模型卸载时把整条 vbar 关掉（下次装载重建）。

    为什么：环模型跨 prompt 复用同一 ModelVBAR + 同一批模块 `_v`。第二次任务装载时
    `load()` 复用旧 `_v`、vbar 里还留着上一次的页记账，随后 block0 的 fault/unmap
    会对同一 VA 做二次 unmap —— ROCclr `MemObjMap::RemoveMemObj` 直接
    guarantee 断言（device.cpp:362, 0xC0000409）。第一条任务（vbar 全新建）永远正常，
    关掉 vbar + 清 `_v` 后，下一次装载走和首次完全相同的路径。
    """
    if slotring_config.env("COMFY_RING_VBAR_RESET", "1") != "1":
        return False
    patcher = getattr(lm, "model", None)
    base = getattr(patcher, "model", None)
    if base is None:
        return False
    vb = getattr(base, "dynamic_vbars", None)
    if not vb:
        return False
    # 解码在旧 vbar 上崩（0xC0000005 原生线程 / hipErrorLaunchFailure）——与
    # 环模型当初同一个病：页记账跨装载陈旧。COMFY_VBAR_RESET_ALL=1（默认）
    # 让非环模型卸载时同样整条重建，下一次装载走与首次完全相同的路径
    # （首次永远正常）。=0 可退回只重置环模型。
    if not slotring_guard.ring_managed(patcher) and slotring_config.env("COMFY_VBAR_RESET_ALL", "1") != "1":
        return False
    for m in base.modules():
        if getattr(m, "_v", None) is not None:
            try:
                delattr(m, "_v")
            except Exception:
                pass
        for _a in ("_v_signature", "_prefetch", "_v_block_faulted"):
            if hasattr(m, _a):
                try:
                    delattr(m, _a)
                except Exception:
                    pass
    for _dev, _v in list(vb.items()):
        try:
            _v.close()
        except Exception:
            pass
        vb.pop(_dev, None)
    return True


def _evict_release_pins(lm, hostbuf_too=True):
    """Unpin vbar pages and drop pinned hostbufs before unloading a model.

    aimdo's `vbar_free_memory` skips pages with pin_count > 0 (`do_free = ...
    && (do_unpin || rp->pin_count == 0)`), so a model whose weights were pinned
    for the fast-disk path reports 13.5GB freed while the driver reclaims only a
    fraction. The pinned hostbufs behind those pins are also kept alive by the
    model object, which stays referenced by the cached CLIP node output. Drop
    both here: the model is going away, and a later reload re-pins from scratch.

    ★ hostbuf_too=False（unpinonly）：只做 vbar_unpin，不动 hostbuf。
    hostbuf 的 truncate(0, do_unregister=True) 会拆掉仍被缓存的模型对象
    （CLIP node output）引用的锁页区，留悬空指针给后续 cudaHostRegister/
    hostbuf 分配踩。
    """
    patcher = getattr(lm, "model", None)
    base = getattr(patcher, "model", None)
    if base is None:
        return 0
    if slotring_guard.ring_managed(patcher):
        # 环的槽在每块 cleanup_prefetched_modules 里已经 vbar_unpin 过；
        # 这里再 unpin 同一批 _v = 二次 unpin。aimdo 0.6.0 的 vbar_unpin
        # 会动页记账（返回 bool / 失败抛错），二次操作把页状态改坏后，
        # 下一次新模型（AudioVAE）的 vbar 分配/拷贝就在 HIP 里 0xC0000005。
        return 0
    n = 0
    for m in base.modules():
        v = getattr(m, "_v", None)
        if v is None:
            continue
        if slotring_guard.vbar_unpin_safe(v):
            n += 1
    if not hostbuf_too:
        return n
    # 解注册/truncate 之前等设备空转，否则在飞拷贝读已释放宿主内存（门控默认关）。
    slotring_guard.sync_before_free()
    try:
        pins = getattr(base, "dynamic_pins", None) or {}
        for st in list(pins.values()):
            for key in ("weights", "patches", "weights-loaded", "patches-loaded",
                        "weights-fast", "patches-fast"):
                entry = st.get(key)
                if not entry:
                    continue
                hb = entry[0]
                slotring_guard.hostbuf_truncate_safe(hb, 0)
                try:
                    entry[1].clear()
                    entry[2][0] = -1
                    entry[3][0] = 0
                except Exception:
                    pass
    except Exception:
        pass
    return n


def _evict_drop_tensors(lm):
    """Move an unloaded model's non-vbar CUDA tensors to the host.

    The CLIP node output stays in the execution cache, so the text encoder
    object survives the unload and keeps its non-vbar tensors (the quantised
    already freed by then; moving those would touch dangling pointers, so the
    vbar address range is skipped.
    """
    patcher = getattr(lm, "model", None)
    base = getattr(patcher, "model", None)
    if base is None:
        return 0
    vb = None
    try:
        getter = getattr(patcher, "_vbar_get", None)
        v = getter() if getter is not None else None
        if v is not None:
            vb = (int(v.base_addr), int(v.base_addr) + int(v.max_size))
    except Exception:
        vb = None
    freed = [0]
    seen = set()

    def _drop(t):
        try:
            if t is None or t.device.type != "cuda":
                return
            ptr = t.data_ptr()
            if vb is not None and vb[0] <= ptr < vb[1]:
                return
            freed[0] += t.numel() * t.element_size()
            t.data = t.data.cpu()
        except Exception:
            pass

    stats = {"mods": 0, "tensors": 0, "cuda": 0}

    def _walk(val, depth=0):
        if depth > 6:
            return
        try:
            if isinstance(val, torch.nn.Module):
                if id(val) in seen:
                    return
                seen.add(id(val))
                stats["mods"] += 1
                vbar_mod = getattr(val, "_v", None) is not None
                for k, v in list(vars(val).items()):
                    if k == "_v":
                        continue
                    if vbar_mod and k in ("_parameters", "_buffers", "weight", "bias",
                                          "qdata", "params", "scales", "qscale"):
                        continue
                    _walk(v, depth + 1)
                return
            if isinstance(val, torch.Tensor):
                stats["tensors"] += 1
                if val.device.type == "cuda":
                    stats["cuda"] += 1
                _drop(val)
                return
            if id(val) in seen:
                return
            seen.add(id(val))
            if isinstance(val, (list, tuple)):
                for v in val:
                    _walk(v, depth + 1)
                return
            d = getattr(val, "__dict__", None)
            if isinstance(d, dict):
                for v in list(d.values()):
                    _walk(v, depth + 1)
            for cls in type(val).__mro__:
                sl = getattr(cls, "__slots__", ())
                if isinstance(sl, str):
                    sl = (sl,)
                for name in sl:
                    try:
                        _walk(getattr(val, name, None), depth + 1)
                    except Exception:
                        pass
        except Exception:
            pass

    _walk(patcher)
    _walk(base)
    logging.info("[unload-drop] mods=%d tensors=%d cuda=%d freed=%.2fGiB",
                 stats["mods"], stats["tensors"], stats["cuda"], freed[0] / (1 << 30))
    return freed[0]


def _drop_cast_buffers():
    """Release the per-stream cast buffers (torch tensors and aimdo VRAMBuffer).

    Both caches are keyed by offload stream and never evicted; a cast buffer
    grown during the text-encoder load stays resident for the whole run even
    though the ring does its own copies.
    """
    import comfy.model_management as _mm
    try:
        for k in list(_mm.STREAM_CAST_BUFFERS):
            _mm.STREAM_CAST_BUFFERS.pop(k, None)
        for k in list(_mm.STREAM_AIMDO_CAST_BUFFERS):
            _mm.STREAM_AIMDO_CAST_BUFFERS.pop(k, None)
        gc.collect()
    except Exception as exc:
        logging.warning("[unload-unused] cast buffer drop failed: %r", exc)


def _slotring_optin(patcher):
    ""
    try:
        mo = getattr(patcher, "model_options", None) or {}
        if bool((mo.get("transformer_options") or {}).get("slotring", False)):
            return True
        import comfy.model_prefetch as _mpf
        return slotring_guard.ring_managed(patcher)
    except Exception:
        return False


def _slotring_param_bytes(model):
    """模型权重的真实字节数（meta 张量也能算；model_size() 在动态模型上可能报 0）。"""
    total = 0
    try:
        for p in model.parameters():
            total += p.numel() * p.element_size()
        for b in model.buffers():
            total += b.numel() * b.element_size()
    except Exception:
        pass
    return total


def _slotring_vbar_estimate(msize, measured):
    """
    不按模型名写死。"""
    if measured > 0:
        return measured
    if msize > 0:
        return min(int(msize * 0.20), 2 << 30)
    return 0


def _slotring_incoming_need(models_to_load, device):
    """

    归槽环管理的模型：已驻留（loaded_size>0）⇒ 0；未驻留 ⇒
    min(model_size, ring + vbar)。ring 用该模型自己的 nslot×slot
    不归环管的模型（TE/VAE/任何独立 loader）：staged 口径 model_size，
    已驻留记 0。一律不用 model_memory_required() —— 那是未量化全量字节

    ★ 环只需要这么多：环开时该模型自己的 vbar 驻留
    任何按全模型算的需求都是环被绕过的故障读数，不得进预算。
    """
    import comfy.model_prefetch as _mpf
    need = 0
    for x in models_to_load:
        m = x.model
        try:
            name = m.model.__class__.__name__
        except Exception:
            name = type(m).__name__
        try:
            loaded = int(m.loaded_size() or 0)
        except Exception:
            loaded = 0
        try:
            msize = int(m.model_size() or 0)
        except Exception:
            msize = 0
        if msize <= 0:
            msize = _slotring_param_bytes(m.model)
        try:
            acc = _mpf.ring_accounting(m)
        except Exception:
            acc = {"managed": False, "source": "", "ring_bytes": 0,
                   "vbar_bytes": 0, "vbar_peak": 0}
        if acc["managed"]:
            ring_b = int(acc["ring_bytes"])
            vbar_b = _slotring_vbar_estimate(msize, acc["vbar_bytes"])
            if loaded > 0:
                incoming = 0
            elif msize > 0:
                incoming = min(msize, ring_b + vbar_b)
            else:
                incoming = ring_b + vbar_b
        else:
            incoming = 0 if loaded > 0 else msize
        logging.info("[ring-load] name=%s managed=%s(%s) loaded=%.2fGB "
                     "model_size=%.2fGB ring=%.2fGB vbar=%.2fGB incoming=%.2fGB",
                     name, int(acc["managed"]), acc["source"], loaded / (1 << 30),
                     msize / (1 << 30), int(acc["ring_bytes"]) / (1 << 30),
                     (_slotring_vbar_estimate(msize, acc["vbar_bytes"])) / (1 << 30),
                     incoming / (1 << 30))
        need += incoming
    return need


def _slotring_need_evict(free, floor, incoming, keep=0):
    """当前阶段第一优先级的驱逐判定：
    其他阶段想留下 ⇒ 它们的驻留(keep) + 门槛 + 本次装载新增 ≤ free，
    否则让位。keep 用 loaded_size 实测，不用自报 model_size。"""
    return free < floor + incoming + keep


# Ring diagnostics: the SlotRing model_prefetch overlay reads this counter dict
# (file/copy bytes read into ring slots). The current upstream model_management
# does not carry it; keep the keys so the ring accounting path cannot
# AttributeError during pin.
_CG = {"file_b": 0, "file_n": 0, "copy_b": 0, "copy_n": 0}
# ---------------------------------------------------------------------------
#
# custom_nodes/ComfyUI_SlotRing/overlay/comfy/model_prefetch.py:2608 在每个
# 非环队列的 prefetch_queue_pop() 里无条件调用
#     comfy.model_management.pressure_evict(device, active_vbar=..., active_addr=...)
# 即「队列权重装得进环预算」的那些模型（MOSS 的 DiT 只有 0.42GB ⇒ 不开环）。
# 这个函数是我们自己的补丁、不是上游的，升级到上游 8f04fd6e 时丢了 ⇒ 该调用
# 抛 AttributeError，所有非环模型在第一次 pop 就失败。
#
# 语义（与原实现一致，见 overlay/comfy/model_management.py）：
#   * 空闲 >= COMFY_PRESSURE_FLOOR_GB（默认 2GB）⇒ 立即返回；正常跑不会走慢路。
#   * 压力下 ⇒ 只解 pin【当前 vbar】中位于 active_addr 之前的页（已算完的块），
#     在飞窗口的 pin 原样保留。unpin 不拆 VA 映射，捕获图仍可正确 replay，
#     之后 fault 会把页重新落实。
#   * unpin_all=True 用于解码段（无 UNET 内核在飞）。
# 热路径，绝不抛异常。
_PRESSURE_EVICT_FLOOR = int(float(slotring_config.env("COMFY_PRESSURE_FLOOR_GB", "2")) * (1 << 30))
_PRESSURE_EVICT_STATS = {"checks": 0, "acts": 0, "bytes": 0, "logged": False}


def pressure_evict(device, unpin_all=False, active_vbar=None, active_addr=0):
    import comfy.model_management as _mm
    # 取不到可用显存口径时不驱逐，只报一次 ERROR；本函数不向外抛异常。
    try:
        import comfy.slotring_vram as _vram
    except Exception as _e:
        if not _PRESSURE_EVICT_STATS.get("no_vram_logged"):
            _PRESSURE_EVICT_STATS["no_vram_logged"] = True
            logging.error("[pressure-evict] 无 comfy.slotring_vram（%r）⇒ 不驱逐", _e)
        return 0
    stats = _PRESSURE_EVICT_STATS
    free_b = _vram.available(device)
    stats["checks"] += 1
    if free_b >= _PRESSURE_EVICT_FLOOR:
        return 0

    def _same(v):
        try:
            pv = int(getattr(v, "_ptr", 0) or 0)
            pa = int(getattr(active_vbar, "_ptr", 0) or 0)
            return pv != 0 and pv == pa
        except Exception:
            return False

    targets = []
    registry = getattr(_mm, "_PRESSURE_VBARS", None)
    if registry:
        for entry in list(registry):
            try:
                v = entry[0]() if isinstance(entry, (list, tuple)) and entry else None
            except Exception:
                v = None
            if v is not None:
                targets.append(v)
    if active_vbar is not None and not any(_same(v) for v in targets):
        targets.append(active_vbar)

    freed = 0
    for v in targets:
        try:
            if unpin_all:
                v.unpin(v.base_addr, 1 << 40)
                freed += int(getattr(v, "max_size", 0) or 0)
            elif active_vbar is not None and active_addr and _same(v):
                below = int(active_addr) - int(getattr(v, "base_addr", 0) or 0)
                if below > 0:
                    v.unpin(v.base_addr, below)
                    freed += below
        except Exception:
            continue
    if freed:
        stats["acts"] += 1
        stats["bytes"] += freed
        if not stats["logged"]:
            stats["logged"] = True
            logging.info("[pressure-evict] active: free=%.2fGB (< floor %.2fGB) unpinned=%.2fGB "
                         "below_addr=%.2fGB total_unpinned=%.2fGB",
                         free_b / (1 << 30), _PRESSURE_EVICT_FLOOR / (1 << 30),
                         freed / (1 << 30), int(active_addr) / (1 << 30),
                         stats["bytes"] / (1 << 30))
    return freed
