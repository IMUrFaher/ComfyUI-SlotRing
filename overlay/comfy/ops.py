"""
    This file is part of ComfyUI.

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""


import torch


import logging


import contextlib


import ctypes


import dataclasses


import inspect


import os


import threading


import weakref


import comfy.model_management


import comfy.instr_log


from comfy.cli_args import args, PerformanceFeature


import comfy.float


import json


import comfy.memory_management


import comfy.pinned_memory


import comfy.rmsnorm


import comfy.utils


import comfy_aimdo.model_vbar


import comfy_aimdo.torch


import comfy.slotring_guard as slotring_guard
import comfy.slotring_config as slotring_config


def run_every_op():
    if torch.compiler.is_compiling():
        return

    comfy.model_management.throw_exception_if_processing_interrupted()


def gqa_repeat_factor(query_heads, key_heads, value_heads):
    if key_heads != value_heads:
        raise ValueError(f"Key/value head count mismatch for GQA: {key_heads} != {value_heads}")
    if query_heads == key_heads:
        return 1
    if query_heads % key_heads != 0:
        raise ValueError(f"Query heads must be divisible by key/value heads for GQA: {query_heads} vs {key_heads}")
    return query_heads // key_heads


def repeat_kv_for_gqa(k, v, query_heads, head_dim):
    n_rep = gqa_repeat_factor(query_heads, k.shape[head_dim], v.shape[head_dim])
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=head_dim)
        v = v.repeat_interleave(n_rep, dim=head_dim)
    return k, v


def scaled_dot_product_attention(q, k, v, *args, **kwargs):
    attn_mask = args[0] if len(args) > 0 else kwargs.get("attn_mask")
    if kwargs.get("enable_gqa", False) and attn_mask is not None:
        k, v = repeat_kv_for_gqa(k, v, q.shape[-3], -3)
        kwargs["enable_gqa"] = False
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)


try:
    if torch.cuda.is_available():
        from torch.nn.attention import SDPBackend, sdpa_kernel
        if "set_priority" in inspect.signature(sdpa_kernel).parameters:
            SDPA_BACKEND_PRIORITY = [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]

            SDPA_CONTIGUOUS_KV_L2_SIZE = 0
            if comfy.model_management.is_amd():
                props = torch.cuda.get_device_properties(comfy.model_management.get_torch_device())
                if props.gcnArchName.split(':')[0] == "gfx1151":  # aotriton gets a lot slower once one head of the strided k/v doesn't fit in L2
                    SDPA_CONTIGUOUS_KV_L2_SIZE = props.L2_cache_size

            def scaled_dot_product_attention(q, k, v, *args, **kwargs):
                if q.nelement() < 1024 * 128:  # arbitrary number, for small inputs cudnn attention seems slower
                    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)
                attn_mask = args[0] if len(args) > 0 else kwargs.get("attn_mask")
                if kwargs.get("enable_gqa", False) and attn_mask is not None and not comfy.model_management.is_nvidia():
                    k, v = repeat_kv_for_gqa(k, v, q.shape[-3], -3)
                    kwargs["enable_gqa"] = False
                if SDPA_CONTIGUOUS_KV_L2_SIZE and sum(t.shape[-2] * t.shape[-1] for t in (k, v) if not t.is_contiguous()) * k.element_size() > SDPA_CONTIGUOUS_KV_L2_SIZE:
                    k, v = k.contiguous(), v.contiguous()
                with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True):
                    if kwargs.get("enable_gqa", False) and attn_mask is not None and q.shape[-3] != k.shape[-3]:
                        dropout_p = args[1] if len(args) > 1 else kwargs.get("dropout_p", 0.0)
                        is_causal = args[2] if len(args) > 2 else kwargs.get("is_causal", False)
                        params = torch.backends.cuda.SDPAParams(q, k, v, attn_mask, dropout_p, is_causal, True)
                        supports_native_gqa = (
                            torch.backends.cuda.can_use_flash_attention(params)
                            or torch.backends.cuda.can_use_cudnn_attention(params)
                            or torch.backends.cuda.can_use_efficient_attention(params)
                        )
                        if not supports_native_gqa:
                            k, v = repeat_kv_for_gqa(k, v, q.shape[-3], -3)
                            kwargs["enable_gqa"] = False
                    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)
        else:
            logging.warning("Torch version too old to set sdpa backend priority.")
except (ModuleNotFoundError, TypeError):
    logging.warning("Could not set sdpa backend priority.")


NVIDIA_MEMORY_CONV_BUG_WORKAROUND = False


try:
    if comfy.model_management.is_nvidia():
        cudnn_version = torch.backends.cudnn.version()
        if (cudnn_version >= 91002 and cudnn_version < 91500) and comfy.model_management.torch_version_numeric >= (2, 9) and comfy.model_management.torch_version_numeric <= (2, 10):
            #TODO: change upper bound version once it's fixed'
            NVIDIA_MEMORY_CONV_BUG_WORKAROUND = True
            logging.info("working around nvidia conv3d memory bug.")
except:
    pass


cast_to = comfy.model_management.cast_to #TODO: remove once no more references


def cast_to_input(weight, input, non_blocking=False, copy=True):
    return comfy.model_management.cast_to(weight, input.dtype, input.device, non_blocking=non_blocking, copy=copy)


def materialize_meta_param(s, param_keys):
    for param_key in param_keys:
        param = getattr(s, param_key, None)
        if param is not None and getattr(param, "is_meta", False) and not hasattr(param.untyped_storage(), "_comfy_tensor_file_slice"):
            setattr(s, param_key, torch.nn.Parameter(torch.zeros(param.shape, dtype=param.dtype), requires_grad=param.requires_grad))


def vbar_above_watermark(s):
    # prefetch ring manages residency itself, hands off
    if getattr(s, "_prefetch", None) is not None:
        return False
    vbar, alloc, size = s._v
    return alloc - vbar.base_addr + size > vbar.get_watermark() * (32 << 20)  # watermark is in VBAR pages


# FIXME: add n=1 cache hit fast path
_BATCH_FAULT = slotring_config.env("COMFY_BATCH_FAULT", "1") == "1"


_CAST_DIAG = slotring_config.env("COMFY_CAST_DIAG", "0") == "1"


# 默认按 VBAR 页签名（serial）判驻留；仅在显式开启 COMFY_RESIDENT_TRUTH=1 时
# 改用页表映射位判定（注意：复用的物理页可能含旧内容，需谨慎启用）。
_RESIDENT_TRUTH = slotring_config.env("COMFY_RESIDENT_TRUTH", "0") == "1"


# 预搬路径 fault 成功后把签名记到模块上（否则下一块判决永远 miss）。COMFY_PIN_STORE_SIG=0 关。
_PIN_STORE_SIG = slotring_config.env("COMFY_PIN_STORE_SIG", "1") == "1"


_VBAR_PAGE = 32 * 1024 * 1024


_BF_DBG = {"n": 0}


# ===== 槽环（COMFY_RING_GB>0）：cast 目的缓冲改指向环槽切片 =====
# 环 = 一整块常驻显存缓冲（model_prefetch 分配），槽 = 它的切片。本线程在
# pin 某一块之前 set_ring_slot(该块的槽)，get_cast_buffer 就把 H2D 的目的地
# 落在槽里，而不是 aimdo 的 vbar 页 / 临时 cast buffer。
# 线程局部：工人线程与消费者兜底路径各设各的，不互相污染。
import threading as _threading


_RING_TLS = _threading.local()


def set_ring_slot(buf):
    try:
        globals()['_RING_CB_IDX'] = 0
    except Exception:
        pass
    """buf = 本块专用的槽张量（uint8，>= 本块全部模块的 cast 尺寸之和）；None 复位。"""
    _RING_TLS.buf = buf
    if buf is not None:
        _RING_TLS.gen = getattr(_RING_TLS, "gen", 0) + 1


def _ring_slot():
    return getattr(_RING_TLS, "buf", None)


def _ring_slot_gen():
    return getattr(_RING_TLS, "gen", 0)


def ring_fit_bytes(mods):
    """槽分区用的字节数 = ring_cast_bytes × RING_FIT。

    ⇒ 150 次溢出（退回独立缓冲，正确但多占显存）。所以留一个可调余量，
    且**分区与槽尺寸必须用同一个公式**，否则末片要么越界要么浪费。"""
    return int(ring_cast_bytes(mods) * RING_FIT)


RING_FIT = float(slotring_config.env("COMFY_RING_FIT", "1.15"))


# ★ 环的「槽位 WAR 前置等待」：工人把「该槽上一任块的计算完成事件」挂在这里，
# cast_modules_with_vbar 会把它加到【搬运流】上。这样 WAR 由 GPU 自己排队，
# **工人的 CPU 不必阻塞在 cudaEventSynchronize 上** —— 这是让工人跑得比消费者
_RING_PREWAIT = [None]


def set_ring_prewait(ev):
    _RING_PREWAIT[0] = ev


def ring_prewait():
    return _RING_PREWAIT[0]


def ring_cast_bytes(mods):
    """估算一组模块写入环槽所需的总字节数（含 lowvram patch）。

    优先复用首次真实搬运后缓存在 `s._ring_need` 的字节数（按 lowvram patch 字节
    `_ring_need_lv` 校验有效性），避免切换 LoRA/patch 组合后沿用过期的容量估算导致分片溢出。"""
    n = 0
    for s in mods:
        _lv_now = 0
        for param_key in ("weight", "bias"):
            _fn = getattr(s, param_key + "_lowvram_function", None)
            if _fn is not None:
                try:
                    _lv_now += int(_fn.memory_required())
                except Exception:
                    pass
        _need = getattr(s, "_ring_need", None)
        if _need is not None and getattr(s, "_ring_need_lv", None) == _lv_now:
            n += int(_need)
            continue
        try:
            n += int(comfy.memory_management.vram_aligned_size([s.weight, s.bias]))
        except Exception:
            try:
                n += int(getattr(s, "_v", (0, 0, 0))[2] or 0)
            except Exception:
                pass
        n += _lv_now
    # 不做倍数放大：分区边界与槽尺寸必须用同一个数（都是 ring_fit_bytes），
    # 放大分区会让末片越界。首块用预测值可能溢出几次（有 fallback，正确性不受影响），
    # 指纹不变时第 2 块起 `_ring_need` 直接可用 ⇒ 精确。
    return n


def _batch_fault_signatures(comfy_modules):
    """把一次 cast_modules_with_vbar 里所有模块的 vbar_fault 按地址聚类合并。

    VBAR 内同一模型的权重按 pin 子集存了多份副本（model_size()*10 的地址空间），
    整块 min→max 一次 fault 会跨 10+GiB 直接 OOM；必须聚类成小连续段。
    意味着不会产生"纯间隙页"（每页都含模块数据，unpin 严格覆盖）；同页共享的
    模块各自切片签名正确，pin 计数终态与逐模块路径一致（cleanup 同轮完成，
    中间无 fault 插入，无驱逐窗口）。
    返回 {id(s): signature}，未批量的模块走原来的逐个 fault。
    """
    entries = []
    for s in comfy_modules:
        v = getattr(s, "_v", None)
        if v is not None:
            entries.append((s, v[0], v[1], v[2]))
    if len(entries) < 2 or any(e[1] is not entries[0][1] for e in entries):
        if _BF_DBG["n"] < 5:
            _BF_DBG["n"] += 1
            logging.info("[bf-diag] skip: entries=%d same_vbar=%s", len(entries),
                         all(e[1] is entries[0][1] for e in entries) if entries else "-")
        return None
    vbar = entries[0][1]
    entries.sort(key=lambda e: e[2])

    GAP_MAX = 4 * 1024 * 1024
    CLUSTER_MAX = 768 * 1024 * 1024
    out = {}
    n = len(entries)
    i = 0
    while i < n:
        j = i
        base = entries[i][2]
        end = base + entries[i][3]
        while j + 1 < n:
            nxt = entries[j + 1]
            if nxt[2] - end <= GAP_MAX and (nxt[2] + nxt[3] - base) <= CLUSTER_MAX:
                end = max(end, nxt[2] + nxt[3])
                j += 1
            else:
                break
        if j > i:
            try:
                sig = vbar.fault(base, end - base)
                if sig is None and getattr(comfy_aimdo.model_vbar, "_OOM_HOOKS", None):
                    comfy_aimdo.model_vbar._oom_bump(
                        comfy_aimdo.model_vbar.oom_class(vbar, base, end - base))
                    for _cb in comfy_aimdo.model_vbar._OOM_HOOKS:
                        try:
                            _cb()
                        except Exception:
                            pass
                    sig = vbar.fault(base, end - base)
            except Exception:
                sig = None
            if sig is not None:
                for k in range(i, j + 1):
                    s, _, addr, size = entries[k]
                    idx = (addr - base) // _VBAR_PAGE
                    cnt = size // _VBAR_PAGE + 2
                    vals = list(sig[idx:idx + cnt])
                    if len(vals) == cnt:
                        out[id(s)] = (ctypes.c_uint32 * cnt)(*vals)
        i = j + 1
    if _BF_DBG["n"] < 4:
        _BF_DBG["n"] += 1
        layout = ", ".join(f"{e[2] >> 20:+d}MB+{e[3] >> 20}MB" for e in entries[:8])
        gaps = [f"{(entries[k+1][2] - (entries[k][2] + entries[k][3])) >> 20}MB" for k in range(len(entries) - 1)]
        logging.info("[bf-diag] layout: %s  gaps=[%s]", layout, ", ".join(gaps))
    return out or None


# 此处保留 re-export，兼容既有调用方（本文件留居代码 / model_management /
# model_prefetch / 节点状态路由）。
from comfy.slotring_cache import (  # noqa: F401
    _CACHE_CHK,
    _CACHE_EV,
    _CACHE_FLOOR_GB,
    _CACHE_LOCK,
    _CACHE_MODS,
    _CACHE_TARGET_GB,
    _MEM_FIX,
    _RING_DIAG,
    _RING_REQ_D2H,
    _RING_REQ_ST,
    _cache_drop_module,
    _cache_make_room,
    _cache_touch,
    _ring_requant_cache_store,
    _ring_requant_key,
    _ring_requant_stat,
    _ring_requant_wait_d2h,
    release_all as _cache_release_all,
)


_RING_PIN_ST = {"hit": 0, "miss": 0, "fail": 0, "slot_cache": 0}


_RING_RES = {"hit": 0, "miss": 0, "t": 0.0, "key_none": 0}


# needs_cast 分支每块都在算流上把整模块从 xfer_dest 拷进 cast_dest。
# 这是环相对全驻留多出来的 GPU 工作，量一下到底多大。
_RING_CAST_ST = {"n": 0, "t": 0.0}


_RING_CAST_PEND = []


_RING_REQ_MATCH = slotring_config.env("COMFY_RING_REQUANT_MATCH", "1") == "1"


def _ring_cast_trace_begin(prefetch):
    try:
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        return (e0, e1)
    except Exception:
        return None


def _ring_cast_trace_end(pair):
    if pair is None:
        return
    try:
        pair[1].record()
        _RING_CAST_PEND.append(pair)
        if len(_RING_CAST_PEND) < 50:
            return
        done = [p for p in _RING_CAST_PEND if p[0].query() and p[1].query()]
        if len(done) < 50:
            return
        for p in done:
            _RING_CAST_PEND.remove(p)
        _RING_CAST_ST["n"] += len(done)
        _RING_CAST_ST["t"] += sum(p[0].elapsed_time(p[1]) for p in done)
        logging.info("[ring-cast] n=%d 累计=%.2fs（%.1fms/次）",
                     _RING_CAST_ST["n"], _RING_CAST_ST["t"],
                     _RING_CAST_ST["t"] * 1000.0 / _RING_CAST_ST["n"])
    except Exception:
        pass


def _ring_pin_note():
    s = _RING_PIN_ST
    n = s["hit"] + s["miss"] + s["fail"]
    if n and n % 50 == 0:
        logging.warning("RING-PIN: hit=%d miss=%d fail=%d slot_cache=%d 缓存接管不钉=%d",
                        s["hit"], s["miss"], s["fail"], s.get("slot_cache", 0),
                        s.get("cache_takeover", 0))


def cast_modules_with_vbar(comfy_modules, dtype, device, bias_dtype, non_blocking, return_faulted=False, cast_slot=0, offload_stream=None, prewait=None):
    # 未串联槽环节点的模型（或不在环上下文里）走上游实现，逐字还原
    if not (comfy.instr_log.tagged_active() or comfy.instr_log.ring_active() or _ring_slot() is not None):
        return _slotring_up_cast_modules_with_vbar(comfy_modules, dtype, device, bias_dtype, non_blocking, return_faulted=return_faulted)
    import time as _t
    _cast_t0 = _t.perf_counter()
    _hb_stats = getattr(comfy_aimdo.host_buffer, "_STATS", None)
    _hb0 = tuple(_hb_stats.get("hostbuf_file_reader_read", [0, 0, 0.0])) if _hb_stats else (0, 0, 0.0)
    # 池在 acquire 时刻 wait_stream(计算流) 是跨块锁步的实际落点；槽流的 WAR 由
    # 发单侧的 wait_event(槽上一位块的计算完成事件) 精确保护。
    cast_buffer = None
    cast_buffer_offset = 0
    # 槽环模式（本线程已 set_ring_slot）：目的缓冲 = 环槽切片。此时【绝不碰 vbar】——
    # vbar_fault 会把页映射成显存（正是环要避免的驻留），所以 signature 强制 None，
    # 一路走「cast 缓冲」分支，而 get_cast_buffer 把缓冲换成槽切片。
    _ring_mode = _ring_slot() is not None
    # 每块节流检查一次内存压力。
    if _MEM_FIX and _ring_mode and _RING_REQ_MATCH:
        try:
            _now = _t.monotonic()
            if _now - _CACHE_CHK["t"] > 0.5:
                _CACHE_CHK["t"] = _now
                _cache_make_room()
        except Exception:
            pass
    if return_faulted:
        fully_faulted = all(not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias"))
    batched_signatures = None if _ring_mode else (
        _batch_fault_signatures(comfy_modules) if (_BATCH_FAULT and len(comfy_modules) > 1) else None)

    def ensure_offload_stream(module, required_size, check_largest):
        nonlocal offload_stream
        nonlocal cast_buffer

        if offload_stream is None:
            offload_stream = comfy.model_management.get_offload_stream(device)
        if offload_stream is None or not check_largest or len(comfy_modules) != 1:
            return

        current_size = 0 if cast_buffer is None else cast_buffer.size()
        if current_size < required_size and module is comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT[0]:
            offload_stream = comfy.model_management.get_offload_stream(device)
            cast_buffer = None
            # 换 buffer 必须同时把 offset 归零：offset 是相对上一个 buffer 累加的，
            # 沿用会让 get_cast_buffer 在**新** buffer 上用**旧** offset 取切片
            # （越界时 vrambuf_grow 撞 max_size 抛 RuntimeError；不越界时白占显存）。
            cast_buffer_offset = 0
        if required_size > comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT[1]:
            comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT = (module, required_size)

    def get_cast_buffer(buffer_size):
        nonlocal offload_stream
        nonlocal cast_buffer
        nonlocal cast_buffer_offset

        if buffer_size == 0:
            return None

        _rb = _ring_slot()
        if _rb is not None:
            # 槽环：目的缓冲 = 环槽切片（常驻显存；不 fault、不 unpin、不 unmap）
            if cast_buffer_offset + buffer_size > _rb.numel():
                # 槽不够（估算偏小）：退回独立张量而不是抛错。正确性不受影响——
                # signature=None 时 resolve 每次都从 prefetch["xfer_dest"] 重新取视图，
                # 而 prefetch 挂在模块上 ⇒ 这个临时张量活到本块用完。只是这一块
                # 不走环（多占一份显存），并计数供调参。
                try:
                    _st = globals().setdefault("_RING_USE", {"max": 0, "cap": 0, "ovf": 0})
                    _st["ovf"] = _st.get("ovf", 0) + 1
                    # 记【真实需要】而不是只记成功的最大偏移——调槽尺寸就看这个数
                    _st["need"] = max(_st.get("need", 0), cast_buffer_offset + buffer_size)
                except Exception:
                    pass
                logging.warning("[ring] 槽溢出: offset=%d + %d > slot=%d ⇒ 本模块退回独立缓冲",
                                cast_buffer_offset, buffer_size, _rb.numel())
                cast_buffer_offset += buffer_size
                return torch.empty((buffer_size,), dtype=torch.uint8, device=device)
            _cb_off = cast_buffer_offset
            buf = _rb[cast_buffer_offset: cast_buffer_offset + buffer_size]
            cast_buffer_offset += buffer_size
            if slotring_config.env('COMFY_RING_COPYBACK', '0') == '1':
                try:
                    _pool = globals().setdefault('_RING_CB_POOL', {})
                    _key = (_rb.data_ptr(), _cb_off, buffer_size)
                    _dst = _pool.get(_key)
                    if _dst is None:
                        _dst = torch.empty(buffer_size, dtype=torch.uint8, device=buf.device)
                        _pool[_key] = _dst
                    _dst.copy_(buf)
                    buf = _dst
                except Exception:
                    pass
            try:
                _st = globals().setdefault("_RING_USE", {"max": 0, "cap": 0, "ovf": 0})
                _st["max"] = max(_st["max"], cast_buffer_offset)
                _st["cap"] = _rb.numel()
            except Exception:
                pass
            return buf

        if offload_stream is None:
            return torch.empty((buffer_size,), dtype=torch.uint8, device=device)

        # 奇偶槽：双缓冲相邻两次 pin 用不同缓冲区，消除「issue(k+1) 覆写
        # forward(k) 待读区域」的竞态（core=None 流水线下发单先于 forward）。
        cast_buffer = comfy.model_management.get_aimdo_cast_buffer((offload_stream, cast_slot), device)
        buffer = comfy_aimdo.torch.aimdo_to_tensor(cast_buffer.get(buffer_size, cast_buffer_offset), device)
        cast_buffer_offset += buffer_size
        return buffer

    # 每次 cast 调用起始：允许块内第一次拷贝取 WAR 边（与上一块 offload 工作排好序）
    try:
        import comfy_aimdo.host_buffer as _hb
        _hb.request_stream_edge()
    except Exception:
        _hb = None

    _fault_t = 0.0
    _ph = {"meta": 0.0, "pin_lookup": 0.0, "pin_mem": 0.0, "getbuf": 0.0,
           "copy": 0.0, "fill": 0.0, "d2h": 0.0}
    group_faults = {}
    dropped_groups = []
    for s in comfy_modules:
        _t0f = __import__("time").perf_counter()
        # 环模式不做 combined-linear 编组：编组会 fault 组内模块的页（环不驻留）
        group = None if _ring_mode else getattr(s, "_combined_linear", None)
        if group is not None and group._v_weight is not None and len(comfy_modules) == 1:
            group._v_weight = None
            for m in group.linears:
                m._v_signature = None
        if group is None or group._v_weight is None:
            if _ring_mode:
                signature = None          # 环模式：不 fault vbar（页一 fault 就驻留了）
            elif batched_signatures is not None and id(s) in batched_signatures:
                signature = batched_signatures[id(s)]
            else:
                signature = comfy_aimdo.model_vbar.vbar_fault(s._v)
            resident = comfy_aimdo.model_vbar.vbar_signature_compare(signature, s._v_signature)
        else:
            # A combined group's members hold each other's bytes, so one member's miss
            # is a miss for all of them. Fault the peers now; each keeps that fault's
            # pin as its own, so every member must be in comfy_modules. An uncombined
            # group's members fault individually above, which also keeps the
            # single-module cast path from pinning peers it never releases.
            if s not in group_faults:
                for m in group.linears:
                    signature = comfy_aimdo.model_vbar.vbar_fault(m._v)
                    group_faults[m] = (signature, comfy_aimdo.model_vbar.vbar_signature_compare(signature, m._v_signature))
                if not all(group_faults[m][1] for m in group.linears):
                    # Dropped after the loop: a member that already holds its group fault
                    # must not fall into the uncombined branch and take a second pin.
                    dropped_groups.append(group)
                    for m in group.linears:
                        group_faults[m] = (group_faults[m][0], False)
            signature, resident = group_faults.pop(s)
        _fault_t += __import__("time").perf_counter() - _t0f
        if _CAST_DIAG:
            try:
                _cn = globals().setdefault("_CAST_DIAG_N", [0])
                _cn[0] += 1
                if _cn[0] <= 3 or _cn[0] % 25 == 0:
                    _cad = globals().get("_CAST_DIAG_ST") or {}
                    import logging as _lgd
                    _lgd.info("[cast-diag] call#%d mods=%d batched=%d unbatched=%d none=%d miss=%d "
                              "none_names=%s miss_names=%s",
                              _cn[0], len(comfy_modules), _cad.get("batched", 0), _cad.get("unbatched", 0),
                              len(_cad.get("none", [])), len(_cad.get("miss", [])),
                              ",".join(_cad.get("none", [])[:12]), ",".join(_cad.get("miss", [])[:12]))
            except Exception:
                pass
        # 全驻留模式（COMFY_RESIDENT_TRUTH=1）的地面真值判据：
        # 签名的用途是间接推断"页还在不在"（serial 只在真正重 map 时才 ++），
        # resident 命中率 0%、重读 18.57GB、重搬 19.89GB）。
        # 直接问 C 层要答案：vbar_page_state 的 bit0 就是"这一页在不在显存里"，
        # 纯读、无同步。整段每一页都驻留 ⇒ 用驻留的那份，不重搬。
        # 前置条件 hasattr(s, "_v_weight")：resolved 分支要用 s._v_weight/_v_bias，
        # 而它们只在**真正 cast 过一次**之后才存在。首次 cast（刚 fault 进来、页当然
        # AttributeError: 'Embedding' object has no attribute '_v_weight'）。
        if (not resident) and _RESIDENT_TRUTH and signature is not None and hasattr(s, "_v_weight"):
            try:
                if comfy_aimdo.model_vbar.vbar_all_resident(s._v):
                    resident = True
                    globals()["_RES_TRUTH"] = globals().get("_RES_TRUTH", 0) + 1
            except Exception:
                pass
        try:
            _rs = globals().setdefault("_RES_ST", {"hit": 0, "miss": 0, "miss_nx": 0,
                                                   "miss_sig_none": 0, "miss_sig_diff": 0})
            if resident:
                _rs["hit"] += 1
            else:
                _rs["miss"] += 1
                if signature is None:
                    _rs["miss_nx"] += 1
                # 关键区分：是「从来没存过签名」（模块根本没被预搬过 / 被清了），
                # 还是「存过但对不上」（页在两次 fault 之间被重映射，serial 变了）。
                # 前者查预搬路径，后者查谁把页拆了。
                elif getattr(s, "_v_signature", None) is None:
                    _rs["miss_sig_none"] += 1
                else:
                    _rs["miss_sig_diff"] += 1
        except Exception:
            pass
        if _CAST_DIAG and (signature is None or not resident):
            try:
                _cad = globals().setdefault("_CAST_DIAG_ST", {"n": 0, "none": [], "miss": [],
                                                              "batched": 0, "unbatched": 0})
                _cad["batched" if (batched_signatures is not None and id(s) in batched_signatures) else "unbatched"] += 1
                _key = "none" if signature is None else "miss"
                if len(_cad[_key]) < 300:
                    _cad[_key].append(type(s).__name__)
            except Exception:
                pass
        if return_faulted and (signature is None or not resident):
            fully_faulted = False
        # 存签名的地方原来只有消费者路径 resolve_cast_module_with_vbar，而做驻留
        # 判决的是【预搬路径】cast_modules_with_vbar —— 它 fault 完页就往下走，从不
        # 记录签名。于是下一次判决时 s._v_signature 还是 None ⇒ 永远 miss ⇒ 每块都
        # fault 成功后这些页就是驻留的，签名（= 各页 serial）此刻就是有效凭据，
        # 直接记在模块上，让下一块的判决能命中。
        if signature is not None and _PIN_STORE_SIG:
            try:
                s._v_signature = signature
                globals()["_SIG_STORE"] = globals().get("_SIG_STORE", 0) + 1
            except Exception:
                pass
        prefetch = {
            "signature": signature,
            "resident": resident,
        }

        # resident 才敢跳过搬运 —— 但消费者路径拿到 resident=True 时会直接用
        # s._v_weight / s._v_bias，而这两个张量只有【真正 cast 过一次】之后才存在。
        # 模块第一次用时它们必然是空的（pin 路径只 fault+pin，不做 resolve）⇒ 必须
        # 走一次正常 cast 把张量解析出来，否则消费者报
        # 第二次起 _v_weight 已在 ⇒ 直接命中，零搬运（这才是要的全驻留）。
        if resident and not hasattr(s, "_v_weight"):
            resident = False
            prefetch["resident"] = False
        if resident and slotring_config.env("COMFY_NO_RESIDENT", "0") != "1":
            s._prefetch = prefetch
            continue

        _t1 = _t.perf_counter()
        materialize_meta_param(s, ["weight", "bias"])
        xfer_dest = comfy_aimdo.torch.aimdo_to_tensor(s._v, device) if signature is not None else None
        cast_geometry = comfy.memory_management.tensors_to_geometries([ s.weight, s.bias ])
        _ph["meta"] += _t.perf_counter() - _t1
        cast_dest = None
        needs_cast = False

        # 环模块若已命中一次性 requant 缓存，H2D 源直接取缓存的 pinned 宿主张量。
        _match_host = None
        _match_entry = None
        if _RING_REQ_MATCH:
            _mc = getattr(s, "_ring_match_cache", None)
            if _mc:
                try:
                    with _CACHE_LOCK:
                        for _e in _mc.values():
                            if (isinstance(_e, dict) and _e.get("param_key") == "weight"
                                    and _e.get("host") is not None):
                                _match_host = _e["host"]
                                _match_entry = _e
                                # 已交出去：拷贝进槽之前驱逐器不许释放这块 pinned
                                _e["ev"] = None
                                _cache_touch(_e)
                                break
                except Exception:
                    _match_host = None
        xfer_source = [ _match_host if _match_host is not None else s.weight, s.bias ]
        fast_disk = s._pin_state["fast_disk"]
        subset = "weights-fast" if fast_disk else "weights"
        _t1 = _t.perf_counter()
        pin = comfy.pinned_memory.get_pin(s, subset=subset)
        if pin is None and not fast_disk:
            loaded_pin = comfy.pinned_memory.get_pin(s, subset="weights-loaded")
            if loaded_pin is not None or signature is not None:
                subset = "weights-loaded"
                pin = loaded_pin
        _ph["pin_lookup"] += _t.perf_counter() - _t1
        # 环模式：源固定用【文件切片张量】s.weight/s.bias，不换成 pin ——
        # pin 的内容只在 read_file_slice 里被填过，而环模式已关掉那条路径；
        if pin is not None and not _ring_mode:
            xfer_source = [ pin ]

        for data, geometry in zip([ s.weight, s.bias ], cast_geometry):
            if data is None:
                continue
            if data.dtype != geometry.dtype:
                needs_cast = True
                cast_dest = xfer_dest
                xfer_dest = None
                break

        dest_size = comfy.memory_management.vram_aligned_size(xfer_source)
        ensure_offload_stream(s, dest_size if xfer_dest is None else 0, True)
        # 环：把「槽上一任块算完」这条 GPU 侧依赖挂在搬运流上（WAR 保护）。
        # 放在 get_cast_buffer 之前 —— 拷贝一入队就必须带上这条边。
        if _ring_mode:
            try:
                # 异步（non_blocking=True）后，工人 pin 一返回就去准备下一块，
                # 而分片线程可能还在读这个模块级全局 ⇒ 会把下一块的 WAR 事件
                # 挂到上一块的拷贝上（错边）。显式传参 = 无共享、无竞态。
                _pw = prewait if prewait is not None else ring_prewait()
                if _pw is not None and offload_stream is not None:
                    offload_stream.wait_event(_pw)
            except Exception:
                pass
        if xfer_dest is None:
            _t1 = _t.perf_counter()
            xfer_dest = get_cast_buffer(dest_size)
            _ph["getbuf"] += _t.perf_counter() - _t1
        if _ring_mode:
            # 缓存【本模块真实占用】供 ring_cast_bytes 做分片分区（见其文档串）。
            # 必须在 get_cast_buffer 之后算：dest_size 已定，lowvram 也已知。
            # 连 lowvram 字节一起存：换 LoRA 组合时字节变了，缓存必须跟着失效。
            try:
                _lv = 0
                for _pk in ("weight", "bias"):
                    _fn = getattr(s, _pk + "_lowvram_function", None)
                    if _fn is not None:
                        _lv += int(_fn.memory_required())
                s._ring_need = int(dest_size) + _lv
                s._ring_need_lv = int(_lv)
            except Exception:
                pass

        def cast_maybe_lowvram_patch(xfer_source, xfer_dest, stream, xfer_dest2=None):
            _rd = False
            if (_ring_mode and isinstance(xfer_source, (list, tuple))
                    and slotring_config.env("COMFY_RING_DIRECT_H2D", "0") == "1"):
                try:
                    comfy.memory_management.set_ring_direct_h2d(True)
                    _rd = True
                except Exception:
                    _rd = False
            try:
                if xfer_source is not None:
                    if getattr(xfer_source, "is_lowvram_patch", False):
                        if xfer_dest is not None:
                            xfer_source.prepare(xfer_dest, stream, copy=True, commit=False)
                            try:
                                import comfy_aimdo.host_buffer as _hb2
                                _hb2.request_stream_edge()  # pin 刚被 offload 流写，H2D 必须等
                            except Exception:
                                pass
                            xfer_source = [ xfer_dest ]
                            xfer_dest = xfer_dest2
                            xfer_dest2 = None
                        elif xfer_dest2 is not None:
                            xfer_source.prepare(xfer_dest2, stream, copy=True, commit=False)
                            return
                        else:
                            return
                    comfy.model_management.cast_to_gathered(xfer_source, xfer_dest, non_blocking=non_blocking, stream=stream, r2=xfer_dest2)
            finally:
                if _rd:
                    try:
                        comfy.memory_management.set_ring_direct_h2d(False)
                    except Exception:
                        pass

        def handle_pin(m, pin, source, dest, subset="weights", size=None):
            # ★ 环模式·权重路径：优先用【已注册的 pin】当源。
            # 现在第一次把文件读进 pin（hostbuf）并拷到显存，之后每一步都用
            # pin 可能被 pinned_memory 的预算驱逐/换对象，所以用对象身份校验；
            # 任何异常/分配失败都退回原来的文件切片直连。
            if _ring_mode and isinstance(source, (list, tuple)):
                _t1 = _t.perf_counter()
                # _ring_pin_sources 换过 storage）⇒ 直接 pinned→VRAM，不要再经
                # comfy.pinned_memory 拷第二份（那一步在 ROCm 上还是 pageable）。
                if getattr(m, "_ring_source_pinned", False):
                    _ok = True
                    try:
                        _ok = all((t is None) or bool(t.is_pinned()) for t in source)
                    except Exception:
                        _ok = False
                    if _ok:
                        # Chunked forwards (sparse qkv producer, MLP chunks) call the
                        # same module several times per block.  If the slot already
                        # holds this module's weights for this dest, the later calls
                        # must not copy again: this is the slot_cache hit path.
                        _sk = None
                        try:
                            _rb = _ring_slot()
                            if _rb is not None and dest is not None:
                                _sk = (_ring_slot_gen(), id(_rb),
                                       dest.data_ptr(), dest.numel())
                        except Exception:
                            _sk = None
                        if _sk is not None and getattr(m, "_ring_slot_key", None) == _sk:
                            _RING_PIN_ST["slot_cache"] += 1
                            _RING_PIN_ST["hit"] += 1
                            _ring_pin_note()
                            _ph["copy"] += _t.perf_counter() - _t1
                            return
                        cast_maybe_lowvram_patch(source, dest, offload_stream)
                        if _sk is not None:
                            try:
                                object.__setattr__(m, "_ring_slot_key", _sk)
                            except Exception:
                                pass
                        _ph["copy"] += _t.perf_counter() - _t1
                        _RING_PIN_ST["hit"] += 1
                        _ring_pin_note()
                        return
                if slotring_config.env("COMFY_RING_PIN", "1") == "1":
                    try:
                        _cur = pin
                        _same = (_cur is not None
                                 and getattr(m, "_ring_pin_obj", None) is _cur
                                 and getattr(m, "_ring_pin_filled", False))
                        if _same:
                            # 同一块内同一模块会被 forward 多次：sparse producer
                            # 的 qkv_proj 按 4K chunk 调 8 次，每次都会走到这里。
                            # 槽里已经是这个模块的同一份权重时不要再拷一遍——
                            # 115MB/次的同步 H2D ×8 会把稀疏省下的时间吃光。
                            # 槽代号(gen)区分块/步；槽 id + dest 区分块内切片。
                            _sk = None
                            try:
                                _rb = _ring_slot()
                                if _rb is not None and dest is not None:
                                    _sk = (_ring_slot_gen(), id(_rb),
                                           dest.data_ptr(), dest.numel())
                            except Exception:
                                _sk = None
                            if _sk is not None and getattr(m, "_ring_slot_key", None) == _sk:
                                _RING_PIN_ST["slot_cache"] += 1
                                _RING_PIN_ST["hit"] += 1
                                _ring_pin_note()
                                _ph["copy"] += _t.perf_counter() - _t1
                                return
                            cast_maybe_lowvram_patch([_cur], dest, offload_stream)
                            if _sk is not None:
                                try:
                                    object.__setattr__(m, "_ring_slot_key", _sk)
                                except Exception:
                                    pass
                            _RING_PIN_ST["hit"] += 1
                            _ring_pin_note()
                            _ph["copy"] += _t.perf_counter() - _t1
                            return
                        if _cur is None and _RING_REQ_MATCH \
                                and isinstance(getattr(m, "weight", None), QuantizedTensor) \
                                and (getattr(m, "_ring_cache_owner", False)
                                     or getattr(m, "weight_lowvram_function", None) is not None):
                            # 只有 requant 缓存真正接管的模块（带 lowvram patch 或
                            # 已有缓存条目）才跳过钉权重；其余量化模块照常走 pin 路径，
                            # 否则它们每次 fill 都重走文件切片且失去槽内快路径。
                            _sk = None
                            try:
                                _rb = _ring_slot()
                                if _rb is not None and dest is not None:
                                    _sk = (_ring_slot_gen(), id(_rb),
                                           dest.data_ptr(), dest.numel())
                            except Exception:
                                _sk = None
                            if _sk is not None and getattr(m, "_ring_slot_key", None) == _sk:
                                _RING_PIN_ST["slot_cache"] += 1
                                _RING_PIN_ST["hit"] += 1
                                _ring_pin_note()
                                _ph["copy"] += _t.perf_counter() - _t1
                                return
                            comfy.model_management.cast_to_gathered(
                                source, dest, non_blocking=True, stream=offload_stream)
                            if _sk is not None:
                                try:
                                    object.__setattr__(m, "_ring_slot_key", _sk)
                                except Exception:
                                    pass
                            _RING_PIN_ST["cache_takeover"] = _RING_PIN_ST.get("cache_takeover", 0) + 1
                            _RING_PIN_ST["miss"] += 1
                            _ring_pin_note()
                            _ph["copy"] += _t.perf_counter() - _t1
                            return
                        if _cur is None:
                            _tp = _t.perf_counter()
                            comfy.pinned_memory.pin_memory(m, subset=subset, size=size)
                            _cur = comfy.pinned_memory.get_pin(m, subset=subset)
                            _ph["pin_mem"] += _t.perf_counter() - _tp
                        if _cur is not None:
                            _tf = _t.perf_counter()
                            comfy.model_management.cast_to_gathered(
                                source, dest, non_blocking=True,
                                stream=offload_stream)
                            _td = _t.perf_counter()
                            _n = _cur.numel() * _cur.element_size()
                            _dst = dest.view(torch.uint8)[:_n]
                            if offload_stream is not None:
                                with torch.cuda.stream(offload_stream):
                                    _cur.view(torch.uint8).copy_(_dst, non_blocking=True)
                            else:
                                _cur.view(torch.uint8).copy_(_dst, non_blocking=True)
                            _ph["fill"] += _td - _tf
                            _ph["d2h"] += _t.perf_counter() - _td
                            try:
                                object.__setattr__(m, "_ring_pin_obj", _cur)
                                object.__setattr__(m, "_ring_pin_filled", True)
                            except Exception:
                                pass
                            _RING_PIN_ST["miss"] += 1
                            _ring_pin_note()
                            _ph["copy"] += _t.perf_counter() - _t1
                            return
                        _RING_PIN_ST["fail"] += 1
                        _ring_pin_note()
                    except Exception as _e:
                        logging.warning("[ring-pin-fail] %s: %r", getattr(m, "__class__", m), _e)
                        _RING_PIN_ST["fail"] += 1
                        _ring_pin_note()
                cast_maybe_lowvram_patch(source, dest, offload_stream)
                _ph["copy"] += _t.perf_counter() - _t1
                return
            if pin is not None:
                _t1 = _t.perf_counter()
                _rd = False
                if _ring_mode:
                    try:
                        comfy.memory_management.set_ring_direct_h2d(True)
                        _rd = True
                    except Exception:
                        _rd = False
                try:
                    cast_maybe_lowvram_patch([pin], dest, offload_stream)
                finally:
                    if _rd:
                        try:
                            comfy.memory_management.set_ring_direct_h2d(False)
                        except Exception:
                            pass
                _ph["copy"] += _t.perf_counter() - _t1
                return
            if signature is None or not fast_disk or args.high_ram:
                _t1 = _t.perf_counter()
                comfy.pinned_memory.pin_memory(m, subset=subset, size=size)
                pin = comfy.pinned_memory.get_pin(m, subset=subset)
                _ph["pin_mem"] += _t.perf_counter() - _t1
            _t1 = _t.perf_counter()
            cast_maybe_lowvram_patch(source, pin, offload_stream, xfer_dest2=dest)
            _ph["copy"] += _t.perf_counter() - _t1

        if not isinstance(s, WritableWeight) or s.read_before_write:
            # 1) pin 尺寸必须精确等于本模块 weight+bias 的 vram 尺寸——不符 = pin 属于别的模块
            # 2) dest 若为 vbar 张量，地址必须精确等于本模块 s._v 的 alloc
            _weight_need = comfy.memory_management.vram_aligned_size([s.weight, s.bias])
            if pin is not None:
                _pin_bytes = pin.numel() * pin.element_size()
                if _pin_bytes != _weight_need:
                    raise RuntimeError(
                        f"[own-guard] pin size mismatch: s={id(s)} shape={tuple(getattr(s.weight, 'shape', ()))} "
                        f"need={_weight_need} pin={_pin_bytes} subset={subset} fast_disk={fast_disk}")
            if signature is not None and not needs_cast and xfer_dest is not None:
                _alloc = s._v[1]
                if xfer_dest.data_ptr() != _alloc:
                    raise RuntimeError(
                        f"[own-guard] dest addr != s._v alloc: s={id(s)} dest={xfer_dest.data_ptr():#x} alloc={_alloc:#x}")
            elif xfer_dest is not None:
                # cast buffer 路径：dest 尺寸必须精确等于本模块的 dest_size
                _dest_bytes = xfer_dest.numel() * xfer_dest.element_size()
                if _dest_bytes != dest_size:
                    raise RuntimeError(
                        f"[own-guard] castbuf dest size mismatch: s={id(s)} shape={tuple(getattr(s.weight, 'shape', ()))} "
                        f"dest_size={dest_size} dest_bytes={_dest_bytes}")

            if _match_host is not None:
                # 用缓存的 pinned 宿主张量直接 DMA 进槽；写 _ring_match_filled 供
                # post_cast 判定「本块槽内容确实来自缓存」后才允许命中。
                try:
                    cast_maybe_lowvram_patch(xfer_source, xfer_dest, offload_stream)
                    object.__setattr__(s, "_ring_match_filled", id(prefetch))
                    _RING_REQ_ST["fill_hits"] = _RING_REQ_ST.get("fill_hits", 0) + 1
                except Exception as _me:
                    logging.warning("[ring-requant-cache] fill 用缓存源失败 ⇒ 回退原始 pin: %r", _me)
                    try:
                        object.__setattr__(s, "_ring_match_filled", None)
                    except Exception:
                        pass
                    handle_pin(s, pin, [s.weight, s.bias], xfer_dest, subset=subset, size=dest_size)
                finally:
                    # 记下这次 H2D 的完成事件，驱逐前要等它。
                    if _match_entry is not None:
                        try:
                            _evc = torch.cuda.Event()
                            _evc.record(offload_stream if offload_stream is not None
                                        else torch.cuda.current_stream(device))
                            _match_entry["ev"] = _evc
                        except Exception:
                            _match_entry["ev"] = "never"
            else:
                handle_pin(s, pin, xfer_source, xfer_dest, subset=subset, size=dest_size)

        for param_key in ("weight", "bias"):
            lowvram_source = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_source is not None:
                ensure_offload_stream(s, cast_buffer_offset, False)
                lowvram_size = lowvram_source.memory_required()
                lowvram_dest = get_cast_buffer(lowvram_size)
                lowvram_source.prepare(lowvram_dest, None, copy=False, commit=True)

                subset = "patches-fast" if fast_disk else "patches"
                pin = comfy.pinned_memory.get_pin(lowvram_source, subset=subset)
                if pin is None and not fast_disk:
                    loaded_pin = comfy.pinned_memory.get_pin(lowvram_source, subset="patches-loaded")
                    if loaded_pin is not None:
                        subset = "patches-loaded"
                        pin = loaded_pin
                    elif signature is not None:
                        subset = "patches-loaded"
                handle_pin(lowvram_source, pin, lowvram_source, lowvram_dest, subset=subset, size=lowvram_size)


        prefetch["xfer_dest"] = xfer_dest
        prefetch["cast_dest"] = cast_dest
        prefetch["cast_geometry"] = cast_geometry
        prefetch["needs_cast"] = needs_cast
        if _ring_mode:
            prefetch["ring"] = True
        s._prefetch = prefetch

    for group in dropped_groups:
        group._v_weight = None

    if len(comfy_modules) > 1:
        try:
            _dt = _t.perf_counter() - _cast_t0
            _hb1 = tuple(getattr(comfy_aimdo.host_buffer, "_STATS", {}).get("hostbuf_file_reader_read", [0, 0, 0.0]))
            _reads_t = _hb1[2] - _hb0[2]
            _reads_n = _hb1[0] - _hb0[0]
            logging.info("[cast-brk] mods=%d total=%.3fs fault=%.3fs reads=%.3fs n=%d other=%.3fs",
                         len(comfy_modules), _dt, _fault_t, _reads_t, _reads_n,
                         _dt - _fault_t - _reads_t)
            # 方案 III：把 other 拆开。注意 reads 是**后台读线程的累计时间**（不是本线程墙上时间），
            # 从墙上时间里减去它会让余项变负，所以余项只减本线程可归属的两项 + 段内计时。
            logging.info("[cast-ph] mods=%d meta=%.3f pin_lookup=%.3f pin_mem=%.3f getbuf=%.3f copy=%.3f "
                         "(fill=%.3f d2h=%.3f) | 段内和=%.3fs 余项(总-fault-段内和)=%.3fs（reads=%.3fs 属后台线程）",
                         len(comfy_modules), _ph["meta"], _ph["pin_lookup"], _ph["pin_mem"],
                         _ph["getbuf"], _ph["copy"], _ph["fill"], _ph["d2h"], sum(_ph.values()),
                         _dt - _fault_t - sum(_ph.values()), _reads_t)
        except Exception:
            pass
    try:
        globals().setdefault("_PD", {"n": 0, "fault": 0.0, "rt": 0.0, "rn": 0})
        _pd = globals()["_PD"]
        _hb = getattr(comfy_aimdo.host_buffer, "_STATS", {}).get("hostbuf_file_reader_read", [0, 0, 0.0])
        _pd["n"] += 1
        _pd["fault"] += _fault_t
        drt = _hb[2] - _pd["rt"]
        drn = _hb[0] - _pd["rn"]
        if _pd["n"] % 25 == 0:
            logging.info("[pin-detail] calls=%d fault_dt=%.2fs reads_dt=%.2fs/%d calls",
                         _pd["n"], _pd["fault"], drt, drn)
            _pd["fault"] = 0.0
            _pd["rt"] = _hb[2]
            _pd["rn"] = _hb[0]
    except Exception:
        pass

    if return_faulted:
        return offload_stream, fully_faulted
    return offload_stream


def resolve_cast_module_with_vbar(s, dtype, device, bias_dtype, compute_dtype, want_requant, return_weights=True):
    # 未串联槽环节点的模型走上游实现（不写 _v_signature、不做 trace/wait_copy_stream）
    # ring_active()/tagged_active() 都是 False、_ring_slot() 也是 None，
    # 只看这三项会让消费者的每次 resolve 都落到 _slotring_up_… 上游实现：
    # prefetch.signature=None ⇒ resident 永远 False ⇒ 每块重新
    _pfm = getattr(s, "_prefetch", None)
    _ring_mod = isinstance(_pfm, dict) and _pfm.get("ring") is True
    if not (_ring_mod or comfy.instr_log.tagged_active() or comfy.instr_log.ring_active() or _ring_slot() is not None):
        return _slotring_up_resolve_cast_module_with_vbar(s, dtype, device, bias_dtype, compute_dtype, want_requant, return_weights=return_weights)

    try:
        comfy_aimdo.host_buffer.wait_copy_stream(device)
    except Exception:
        pass

    # ===== 内容级 tracer（COMFY_TRACE=1）：pin（host 侧）内容哈希 =====
    # 无副作用直读：不经 get_pin（会触发重注册、拖慢且掩盖竞态），直接读模块的
    # pin 字典。跨运行按 #n 比对 CRC：不同 -> 损坏在 host 侧（文件读/覆写）。
    if slotring_config.env("COMFY_TRACE", "0") == "1":
        _tr = globals().setdefault("_TRACE_N", [0])
        _tr[0] += 1
        if _tr[0] % 7 == 1:
            try:
                _pf = getattr(s, "_prefetch", None) or {}
                _pins = getattr(s, "_pins", None)
                _pin = None
                if _pins:
                    for _sub in ("weights-fast", "weights", "weights-loaded"):
                        _mp = _pins.get(_sub)
                        if _mp and _mp.get("pin") is not None:
                            _pin = _mp["pin"]
                            break
                if _pin is not None and not _pf.get("needs_cast"):
                    _n = min(65536, _pin.numel() * _pin.element_size())
                    _bytes = _pin[: _n // _pin.element_size()].view(torch.uint8).numpy().tobytes()
                    import zlib as _zl
                    _pin_crc = _zl.crc32(_bytes) & 0xFFFFFFFF
                    # device 侧：vbar 首 64KB 的哈希（消费时刻，同步后读）——与 pin 比对
                    _vbar_crc = 0
                    _v = getattr(s, "_v", None)
                    if _v is not None:
                        try:
                            torch.cuda.synchronize()
                            _vt = comfy_aimdo.torch.aimdo_to_tensor(_v, device)
                            _nn = min(_n, _vt.numel() * _vt.element_size())
                            _dv = _vt[: _nn // _vt.element_size()].view(torch.uint8).cpu().numpy().tobytes()
                            _vbar_crc = _zl.crc32(_dv) & 0xFFFFFFFF
                        except Exception as _e2:
                            logging.info("[tracer] vbar probe error: %r", _e2)
                    logging.info("[tracer] #%d s=%s n=%d pin_crc=%08x vbar_crc=%08x %s",
                                 _tr[0], tuple(getattr(s.weight, "shape", ())), _n,
                                 _pin_crc, _vbar_crc,
                                 "" if _vbar_crc in (0, _pin_crc) else "<== DEVICE-DIFF")
            except Exception as _e:
                logging.info("[tracer] probe error: %r", _e)

    prefetch = getattr(s, "_prefetch", None)

    if _RING_DIAG and not getattr(s, "_ring_cast_logged", False):
        try:
            _lvf = getattr(s, "weight_lowvram_function", None)
            _RING_LOGGED = globals().setdefault("_RING_LOGGED_IDS", set())
            if id(s) not in _RING_LOGGED:
                _RING_LOGGED.add(id(s))
                _sa = "ok"
                try:
                    object.__setattr__(s, "_ring_cast_logged", True)
                except Exception as _se:
                    _sa = repr(_se)[:60]
                logging.info("[ring-mod] type=%s setattr=%s dict=%s", type(s).__name__, _sa,
                             hasattr(s, "__dict__"))
            logging.info("[ring-lowvram] mod=%s lv=%s resident=%s sig=%s want_requant=%s fns=%d",
                         tuple(getattr(s.weight, "shape", ())),
                         type(_lvf).__name__ if _lvf is not None else None,
                         prefetch.get("resident"), prefetch.get("signature") is not None,
                         want_requant, len(getattr(s, "weight_function", None) or []))
        except Exception:
            pass
        try:
            object.__setattr__(s, "_ring_cast_logged", True)
            logging.info("[ring-cast] mod=%s needs_cast=%s resident=%s compute_dtype=%s wdtype=%s fns=%s",
                         tuple(getattr(s.weight, "shape", ())), prefetch.get("needs_cast"),
                         prefetch.get("resident"), compute_dtype,
                         repr(getattr(s.weight, "dtype", None)),
                         [getattr(f, "__name__", repr(f))[:40] for f in (getattr(s, "weight_function", None) or [])])
        except Exception:
            pass

    if prefetch["resident"]:
        weight = s._v_weight
        bias = s._v_bias
    else:
        xfer_dest = prefetch["xfer_dest"]
        if prefetch["needs_cast"]:
            cast_dest = prefetch["cast_dest"] if prefetch["cast_dest"] is not None else torch.empty((comfy.memory_management.vram_aligned_size(prefetch["cast_geometry"]),), dtype=torch.uint8, device=device)
            _ct = _ring_cast_trace_begin(prefetch)
            for pre_cast, post_cast in zip(comfy.memory_management.interpret_gathered_like([s.weight, s.bias ], xfer_dest),
                                           comfy.memory_management.interpret_gathered_like(prefetch["cast_geometry"], cast_dest)):
                if post_cast is not None:
                    post_cast.copy_(pre_cast)
            _ring_cast_trace_end(_ct)
            xfer_dest = cast_dest

        params = comfy.memory_management.interpret_gathered_like(prefetch["cast_geometry"], xfer_dest)
        weight = params[0]
        bias = params[1]
        if prefetch["signature"] is not None:
            s._v_weight = weight
            s._v_bias = bias
            s._v_relayout = False
        s._v_signature = prefetch["signature"]

    def post_cast(s, param_key, x, dtype, resident, update_weight):
        lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
        fns = getattr(s, param_key + "_function", [])

        if x is None:
            return None

        orig = x

        def to_dequant(tensor, dtype):
            tensor = tensor.to(dtype=dtype)
            if isinstance(tensor, QuantizedTensor):
                tensor = tensor.dequantize()
            return tensor

        if (return_weights and orig.dtype != dtype) or len(fns) > 0:
            x = to_dequant(x, dtype)
        # COMFY_RING_REQUANT_MATCH=1 时启用一次性 requant 缓存：
        #   首次 cast 执行 dequant → lowvram/LoRA → requant，结果异步 D2H 到 pinned
        #   宿主缓冲并作为后续 H2D 源；后续 cast 直接复用槽内已重量化数据。
        #   含 weight_function、update_weight 或非 QuantizedTensor 时跳过缓存并按块重算。
        _ring_mod = (not resident and lowvram_fn is not None
                     and isinstance(prefetch, dict) and prefetch.get("ring") is True)
        _cacheable = (_ring_mod and _RING_REQ_MATCH and len(fns) == 0
                      and not update_weight and want_requant
                      and isinstance(orig, QuantizedTensor))
        _ckey = None
        _store_ok = _cacheable
        if _cacheable:
            _ckey = _ring_requant_key(s, param_key, orig, dtype, device, compute_dtype,
                                      want_requant, update_weight, lowvram_fn, fns)
            _cache = getattr(s, "_ring_match_cache", None)
            # 命中必须同时满足：缓存键存在 + 本块的 fill 确实用了缓存
            # （cast_modules_with_vbar 在把缓存的宿主张量作为 H2D 源时写 _ring_match_filled）。
            # 冷轮首次/缓存刚建立时槽里仍是原始权重 ⇒ 不能命中，按 stock 重算。
            _filled = getattr(s, "_ring_match_filled", None) == id(prefetch)
            if _cache is not None and _ckey in _cache and _filled:
                _ring_requant_stat(s, hit=True)
                return orig
            if _cache is not None and _ckey in _cache and not _filled:
                _store_ok = False
            elif _cache and _ckey not in _cache:
                _store_ok = False
                if not getattr(s, "_ring_match_miss_logged", False):
                    # 诊断：已有缓存但键不匹配（若出现，说明权重/LoRA 状态变了）
                    try:
                        object.__setattr__(s, "_ring_match_miss_logged", True)
                    except Exception:
                        pass
                    logging.warning("[ring-requant-cache] residual-miss mod=%s key=%r existing=%r",
                                    tuple(getattr(orig, "shape", ())), _ckey,
                                    list(_cache.keys())[:1])
        elif _ring_mod and _RING_REQ_MATCH:
            if len(fns) > 0:
                _RING_REQ_ST["skip_fns"] += 1
            else:
                _RING_REQ_ST["skip_other"] += 1
        _skip_lv = _ring_mod and not _RING_REQ_MATCH
        if _skip_lv:
            pass
        elif not resident and lowvram_fn is not None:
            x = to_dequant(x, dtype if compute_dtype is None else compute_dtype)
            x = lowvram_fn(x)
            _y_ok = False
            if (want_requant and len(fns) == 0 or update_weight):
                seed = comfy.utils.string_to_seed(s.seed_key)
                if isinstance(orig, QuantizedTensor):
                    y = orig.requantize_from_float(x, scale="recalculate", stochastic_rounding=seed)
                else:
                    y = comfy.float.stochastic_rounding(x, orig.dtype, seed=seed)
                _y_ok = True
            if want_requant and len(fns) == 0:
                x = y
            if update_weight:
                orig.copy_(y)
            if _cacheable and _store_ok and _y_ok:
                try:
                    _ring_requant_cache_store(s, param_key, _ckey, y,
                                              getattr(orig, "shape", None))
                    _RING_REQ_ST["miss"] += 1
                    _ring_requant_stat(s)
                except Exception as _ce:
                    _RING_REQ_ST["fail"] += 1
                    logging.debug("[ring-requant-cache] 缓存失败 ⇒ 回退每块 requant: %r", _ce)
                    try:
                        object.__setattr__(s, "_ring_match_cache", {})
                    except Exception:
                        pass
        for f in fns:
            x = f(x)
        return x

    update_weight = prefetch["signature"] is not None
    weight = post_cast(s, "weight", weight, dtype, prefetch["resident"], update_weight)
    if bias is not None:
        bias = post_cast(s, "bias", bias, bias_dtype, prefetch["resident"], update_weight)

    if prefetch["signature"] is not None:
        prefetch["resident"] = True

    # 逐样本 synchronize 会把运行钉到带内吸引子（掩盖 D 态竞态）。改为异步 D2H
    # 到 pinned 缓冲（non_blocking，流序保证读到 resolve 后的数据），循环尾
    # trace_drain() 一次同步+落盘——零逐样本同步，不改变竞态时序。
    if slotring_config.env("COMFY_TRACE", "0") == "1":
        _tr = globals().setdefault("_TRACE_N", [0])
        _tr[0] += 1
        _every = int(slotring_config.env("COMFY_TRACE_EVERY", "7"))
        if _every > 0 and _tr[0] % _every == 1:
            try:
                _w = weight
                if _w is not None and getattr(_w, "device", None) is not None and _w.device.type == "cuda":
                    _n = min(65536, _w.numel() * _w.element_size())
                    if _n > 0:
                        _stg = torch.empty(_n, dtype=torch.uint8, pin_memory=True)
                        _stg.copy_(_w.detach().reshape(-1).view(torch.uint8)[:_n], non_blocking=True)
                        _stg._wtrace_tag = (_tr[0], type(s).__name__, tuple(_w.shape), _n)
                        globals().setdefault("_TRACE_STG", []).append(_stg)
            except Exception:
                pass

    return (weight, bias) if return_weights else None


def trace_drain():
    """wtrace v4：循环尾一次性同步 + CRC 落盘（[wtrace] 行与 v3 同格式）。"""
    stg = globals().get("_TRACE_STG")
    if not stg:
        return
    import zlib as _zl
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    for _buf in stg:
        try:
            tag = getattr(_buf, "_wtrace_tag", None)
            if tag is None:
                continue
            n, nm, shp, nn = tag
            crc = _zl.crc32(_buf.numpy().tobytes()) & 0xFFFFFFFF
            logging.info("[wtrace] #%d %s shape=%s n=%d w_crc=%08x", n, nm, shp, nn, crc)
        except Exception:
            pass
    globals()["_TRACE_STG"] = []


def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None, offloadable=False, compute_dtype=None, want_requant=False):
    # NOTE: offloadable=False is a legacy mode and if you are a custom node author reading this please pass
    # offloadable=True and call uncast_bias_weight() after your last usage of the weight/bias. This
    # will add async-offload support to your cast and improve performance.
    if input is not None:
        if dtype is None:
            if isinstance(input, QuantizedTensor):
                dtype = input.params.orig_dtype
            else:
                dtype = input.dtype
        if bias_dtype is None:
            bias_dtype = dtype
        if device is None:
            device = input.device

    def format_return(result, offloadable):
        weight, bias, offload_stream = result
        return (weight, bias, offload_stream) if offloadable else (weight, bias)

    non_blocking = comfy.model_management.device_supports_non_blocking(device)

    if hasattr(s, "_v") and comfy.model_management.is_device_cpu(device):

        #vbar doesn't support CPU weights, but some custom nodes have weird paths
        #that might switch the layer to the CPU and expect it to work. We have to take
        #a clone conservatively as we are mmapped and some SFT files are packed misaligned
        #If you are a custom node author reading this, please move your layer to the GPU
        #or declare your ModelPatcher as CPU in the first place.
        materialize_meta_param(s, ["weight", "bias"])
        weight = s.weight.to(dtype=dtype, copy=True)
        if isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        bias = s.bias.to(dtype=bias_dtype, copy=True) if s.bias is not None else None
        return format_return((weight, bias, (None, None, None)), offloadable)

    elif hasattr(s, "_v") and s.weight.device != device:
        prefetched = hasattr(s, "_prefetch")
        offload_stream = None
        offload_device = None
        try:
            if not prefetched:
                offload_stream = cast_modules_with_vbar([s], dtype, device, bias_dtype, non_blocking)
                comfy.model_management.sync_stream(device, offload_stream)

            # 环模式下按目标切片指针缓存模块解析结果（COMFY_RING_RESOLVE_CACHE=1 时启用），
            # 避免重复解析固定槽位视图。
            _ring_key = None
            try:
                _pf = getattr(s, "_prefetch", None)
                if isinstance(_pf, dict):
                    _xd = _pf.get("cast_dest") if _pf.get("needs_cast") else _pf.get("xfer_dest")
                    if _xd is not None:
                        _ring_key = (_xd.data_ptr(), _xd.numel(), bool(_pf.get("needs_cast")))
            except Exception:
                _ring_key = None
            _rcache = None
            if _ring_key is not None and slotring_config.env("COMFY_RING_RESOLVE_CACHE", "0") == "1":
                _rcache = getattr(s, "_ring_resolved_cache", None)
                if _rcache is None:
                    _rcache = {}
                    try:
                        object.__setattr__(s, "_ring_resolved_cache", _rcache)
                    except Exception:
                        _rcache = None
            _hit = False
            if _rcache is not None:
                _ent = _rcache.get(_ring_key)
                if _ent is not None:
                    weight, bias = _ent
                    _hit = True
                    _RING_RES["hit"] += 1
            if not _hit:
                _tr0 = __import__("time").perf_counter()
                weight, bias = resolve_cast_module_with_vbar(s, dtype, device, bias_dtype, compute_dtype, want_requant)
                _RING_RES["t"] += __import__("time").perf_counter() - _tr0
                _RING_RES["miss"] += 1
                _RING_RES["key_none"] += 1 if _ring_key is None else 0
                if _RING_DIAG and _ring_key is None and slotring_config.env("COMFY_RING_KEYLOG", "0") == "1":
                    try:
                        _seen = globals().setdefault("_RING_NOKEY_SEEN", set())
                        _tag = (type(s).__name__, tuple(getattr(s.weight, "shape", ())), hasattr(s, "_prefetch"))
                        if _tag not in _seen and len(_seen) < 25:
                            _seen.add(_tag)
                            logging.info("[ring-nokey] %s shape=%s has_prefetch=%s pf=%s",
                                         _tag[0], _tag[1], _tag[2],
                                         (list(getattr(s, "_prefetch", {}).keys()) if isinstance(getattr(s, "_prefetch", None), dict) else None))
                    except Exception:
                        pass
                if _RING_DIAG and slotring_config.env("COMFY_RING_KEYLOG", "0") == "1":
                    try:
                        _kl = getattr(s, "_ring_key_log", None)
                        if _kl is None:
                            _kl = []
                            object.__setattr__(s, "_ring_key_log", _kl)
                        if len(_kl) < 12:
                            _kl.append(_ring_key)
                            if len(_kl) == 12:
                                logging.info("[ring-key] mod=%s keys=%s", tuple(getattr(s.weight, "shape", ())), _kl)
                    except Exception:
                        pass
                if _rcache is not None:
                    _rcache[_ring_key] = (weight, bias)
                    # 每模块最多留 2 个槽的结果（环 3 槽轮转，一个模块只会落在少数
                    # 固定地址上）。上限必须小：缓存的是 dequant 后的整模块权重。
                    if len(_rcache) > 2:
                        _rcache.pop(next(iter(_rcache)))
                _n = _RING_RES["hit"] + _RING_RES["miss"]
                if _RING_DIAG and _n % 100 == 0:
                    logging.info("[ring-resolve] n=%d hit=%d miss=%d(ring_key=None %d) 累计=%.2fs（%.1fms/次）",
                                 _n, _RING_RES["hit"], _RING_RES["miss"], _RING_RES["key_none"],
                                 _RING_RES["t"], _RING_RES["t"] * 1000.0 / max(1, _RING_RES["miss"]))
        except BaseException:
            if not prefetched:
                comfy.model_management.cleanup_cast_module(s)
            raise

        offload_state = (offload_stream, None, None)
        if not prefetched:
            prefetch = s._prefetch
            for param_key in ("weight", "bias"):
                lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
                if lowvram_fn is not None:
                    lowvram_fn.clear_prepared()
            delattr(s, "_prefetch")
            if prefetch["signature"] is not None:
                offload_state = (offload_stream, device, object())
                comfy.model_management.PENDING_VBAR_CASTS[offload_state[2]] = (s._v, offload_state)
        return format_return((weight, bias, offload_state), offloadable)


    if offloadable and (device != s.weight.device or
                        (s.bias is not None and device != s.bias.device)):
        offload_stream = comfy.model_management.get_offload_stream(device)
    else:
        offload_stream = None

    bias = None
    weight = None

    if offload_stream is not None and not args.cuda_malloc:
        cast_buffer_size = comfy.memory_management.vram_aligned_size([ s.weight, s.bias ])
        cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, s)
        #The streams can be uneven in buffer capability and reject us. Retry to get the other stream
        if cast_buffer is None:
            offload_stream = comfy.model_management.get_offload_stream(device)
            cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, s)
        params = comfy.memory_management.interpret_gathered_like([ s.weight, s.bias ], cast_buffer)
        weight = params[0]
        bias = params[1]

    weight_has_function = len(s.weight_function) > 0
    bias_has_function = len(s.bias_function) > 0

    weight = comfy.model_management.cast_to(s.weight, None, device, non_blocking=non_blocking, copy=weight_has_function, stream=offload_stream, r=weight)

    if s.bias is not None:
        bias = comfy.model_management.cast_to(s.bias, None, device, non_blocking=non_blocking, copy=bias_has_function, stream=offload_stream, r=bias)

    comfy.model_management.sync_stream(device, offload_stream)

    bias_a = bias
    weight_a = weight

    if s.bias is not None:
        bias = bias.to(dtype=bias_dtype)
        for f in s.bias_function:
            bias = f(bias)

    if weight_has_function or weight.dtype != dtype:
        weight = weight.to(dtype=dtype)
        if isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        for f in s.weight_function:
            weight = f(weight)

    return format_return((weight, bias, (offload_stream, weight_a, bias_a)), offloadable)


def uncast_bias_weight(s, weight, bias, offload_stream):
    # 未串联槽环节点的模型走上游：立刻 vbar_unpin（不做延迟解 pin）
    if not (comfy.instr_log.tagged_active() or comfy.instr_log.ring_active() or _ring_slot() is not None):
        return _slotring_up_uncast_bias_weight(s, weight, bias, offload_stream)
    if offload_stream is None:
        return
    os, weight_a, bias_a = offload_stream
    device=None
    #FIXME: This is really bad RTTI
    if weight_a is not None and not isinstance(weight_a, torch.Tensor):
        if isinstance(weight_a, torch.device):
            comfy.model_management.PENDING_VBAR_CASTS.pop(bias_a, None)
        # 但此刻本模块的 kernel 只是入队、GPU 还没读这些页；并发 fault 触发的 C 层
        # 驱逐只看 pin_count ⇒ 会把仍在被读的页拆掉。改为绑「当前计算流事件」的延迟
        # unpin（见 comfy.model_prefetch.defer_module_unpin）；KEEP_PINNED=1 时整个
        # 采样窗口不解 pin（常驻）。COMFY_DEFER_UNCAST_UNPIN=0 可退回旧行为做对照。
        try:
            import comfy.model_prefetch as _mpf
            _mpf.defer_module_unpin(s._v, weight_a)
        except Exception:
            comfy.slotring_guard.vbar_unpin_safe(s._v)
        device = weight_a
    if os is None:
        return
    if device is None:
        if weight_a is not None:
            device = weight_a.device
        else:
            if bias_a is None:
                return
            device = bias_a.device
    os.wait_stream(comfy.model_management.current_stream(device))


class CastBiasWeightContext:
    # When initialized with no arguments or the first is None, the context
    # will return the tuple (None, None).
    def __init__(self, *args, **kwargs):
        self.slf = args[0] if len(args) else None
        self.state = (None, None) if self.slf is None else cast_bias_weight(*args, **kwargs)

    def __enter__(self):
        result = self.state
        if len(result) < 3 or result[2] is None:
            # Not offloaded, immediately drop references.
            self.state = self.slf = None
        return result[:2]

    def __exit__(self, *_args) -> None:
        if self.slf is None:
            return
        slf, state = self.slf, self.state
        self.state = self.slf = None
        uncast_bias_weight(slf, *state)


class CastWeightBiasOp:
    comfy_cast_weights = False
    comfy_force_forward = False
    weight_function = []
    bias_function = []
    _combined_linear = None


class WritableWeight(torch.nn.Module, CastWeightBiasOp):
    """One runtime tensor, either realized or cast from writable file backing."""
    # False only when the next use overwrites the complete tensor before reading it.
    read_before_write = True

    def __init__(self, shape, dtype, device="meta"):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)
        self.bias = None
        self._pins = {}
        self._pin_subset = None

    @contextlib.contextmanager
    def access(self, device, write=True):
        if not self.comfy_cast_weights:
            yield self.weight, None
            return
        assert hasattr(self, "_prefetch"), "Writable weights require prefetch"
        with CastBiasWeightContext(self, dtype=self.weight.dtype, device=device, offloadable=True) as values:
            try:
                yield values
            finally:
                if write and self._v_signature is None:
                    self.writeback(values[0])

    def writeback(self, value):
        subset = self._pin_subset
        pin = comfy.pinned_memory.get_pin(self, subset) if subset is not None else None
        if pin is None:
            subset = "weights-fast" if self._pin_state["fast_disk"] else "weights-loaded" if self._v_signature is not None else "weights"
            comfy.pinned_memory.pin_memory(self, subset=subset)
            pin = comfy.pinned_memory.get_pin(self, subset)
        if pin is not None:
            dest = comfy.memory_management.interpret_gathered_like([self.weight], pin)[0]
            dest.copy_(value, non_blocking=True)
            #FIXME use offload streams
            torch.cuda.current_stream(value.device).synchronize()
            self._pins[subset]["dirty"] = True
        else:
            comfy.memory_management.write_tensor_file_slice(self.weight, value)


class disable_weight_init:
    @staticmethod
    def _zero_init_parameter(module, name):
        param = getattr(module, name)
        device = None if getattr(param, "is_meta", False) else param.device
        setattr(module, name, torch.nn.Parameter(torch.zeros(param.shape, device=device, dtype=param.dtype), requires_grad=False))

    @staticmethod
    def _lazy_load_from_state_dict(module, state_dict, prefix, local_metadata,
                                   missing_keys, unexpected_keys, weight_shape,
                                   bias_shape=None):
        assign_to_params_buffers = local_metadata.get("assign_to_params_buffers", False)
        prefix_len = len(prefix)
        for k, v in state_dict.items():
            key = k[prefix_len:]
            if key == "weight":
                if not assign_to_params_buffers:
                    v = v.clone()
                module.weight = torch.nn.Parameter(v, requires_grad=False)
            elif bias_shape is not None and key == "bias" and v is not None:
                if not assign_to_params_buffers:
                    v = v.clone()
                module.bias = torch.nn.Parameter(v, requires_grad=False)
            else:
                unexpected_keys.append(k)

        if module.weight is None:
            module.weight = torch.nn.Parameter(torch.zeros(weight_shape), requires_grad=False)
            missing_keys.append(prefix + "weight")

        if bias_shape is not None and module.bias is None and getattr(module, "comfy_need_lazy_init_bias", False):
            module.bias = torch.nn.Parameter(torch.zeros(bias_shape), requires_grad=False)
            missing_keys.append(prefix + "bias")

    class Linear(torch.nn.Linear, CastWeightBiasOp):

        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            # don't trust subclasses that BYO state dict loader to call us.
            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Linear._load_from_state_dict):
                super().__init__(in_features, out_features, bias, device, dtype)
                return

            # Issue is with `torch.empty` still reserving the full memory for the layer.
            # Windows doesn't over-commit memory so without this, We are momentarily commit
            # charged for the weight even though we might zero-copy it when we load the
            # state dict. If the commit charge exceeds the ceiling we can destabilize the
            # system.
            torch.nn.Module.__init__(self)
            self.in_features = in_features
            self.out_features = out_features
            self.weight = None
            self.bias = None
            self.comfy_need_lazy_init_bias=bias
            self.weight_comfy_model_dtype = dtype
            self.bias_comfy_model_dtype = dtype

        def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                                strict, missing_keys, unexpected_keys, error_msgs):

            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Linear._load_from_state_dict):
                return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                                     missing_keys, unexpected_keys, error_msgs)
            disable_weight_init._lazy_load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                missing_keys,
                unexpected_keys,
                weight_shape=(self.in_features, self.out_features),
                bias_shape=(self.out_features,),
            )


        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.linear(input, weight, bias)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Conv1d(torch.nn.Conv1d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return self._conv_forward(input, weight, bias)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Conv2d(torch.nn.Conv2d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return self._conv_forward(input, weight, bias)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Conv3d(torch.nn.Conv3d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def _conv_forward(self, input, weight, bias, autopad=None, *args, **kwargs):
            if autopad == "causal_zero":
                weight = weight[:, :, -input.shape[2]:, :, :]
            if NVIDIA_MEMORY_CONV_BUG_WORKAROUND and weight.dtype in (torch.float16, torch.bfloat16):
                out = torch.cudnn_convolution(input, weight, self.padding, self.stride, self.dilation, self.groups, benchmark=False, deterministic=False, allow_tf32=True)
                if bias is not None:
                    out += bias.reshape((1, -1) + (1,) * (out.ndim - 2))
                return out
            else:
                return super()._conv_forward(input, weight, bias, *args, **kwargs)

        def forward_comfy_cast_weights(self, input, autopad=None):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return self._conv_forward(input, weight, bias, autopad=autopad)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0 or "autopad" in kwargs:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class GroupNorm(torch.nn.GroupNorm, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.group_norm(input, self.num_groups, weight, bias, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class BatchNorm2d(torch.nn.BatchNorm2d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                running_mean = self.running_mean.to(device=input.device, dtype=weight.dtype) if self.running_mean is not None else None
                running_var = self.running_var.to(device=input.device, dtype=weight.dtype) if self.running_var is not None else None
                return torch.nn.functional.batch_norm(input, running_mean, running_var, weight, bias, self.training, self.momentum, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class LayerNorm(torch.nn.LayerNorm, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self if self.weight is not None else None, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.layer_norm(input, self.normalized_shape, weight, bias, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class RMSNorm(torch.nn.RMSNorm, CastWeightBiasOp):
        def reset_parameters(self):
            self.bias = None
            return None

        def cast_weight(self, input):
            return CastBiasWeightContext(self if self.weight is not None else None, input, offloadable=True)

        def forward_comfy_cast_weights(self, input):
            with self.cast_weight(input) as (weight, bias):
                return torch.nn.functional.rms_norm(input, self.normalized_shape, weight, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class ConvTranspose2d(torch.nn.ConvTranspose2d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input, output_size=None):
            num_spatial_dims = 2
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size,
                num_spatial_dims, self.dilation)

            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.conv_transpose2d(
                       input, weight, bias, self.stride, self.padding,
                       output_padding, self.groups, self.dilation)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class ConvTranspose1d(torch.nn.ConvTranspose1d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input, output_size=None):
            num_spatial_dims = 1
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size,
                num_spatial_dims, self.dilation)

            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.conv_transpose1d(
                       input, weight, bias, self.stride, self.padding,
                       output_padding, self.groups, self.dilation)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Embedding(torch.nn.Embedding, CastWeightBiasOp):
        def __init__(self, num_embeddings, embedding_dim, padding_idx=None, max_norm=None,
                     norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None,
                     _freeze=False, device=None, dtype=None):
            # don't trust subclasses that BYO state dict loader to call us.
            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Embedding._load_from_state_dict):
                super().__init__(num_embeddings, embedding_dim, padding_idx, max_norm,
                                 norm_type, scale_grad_by_freq, sparse, _weight,
                                 _freeze, device, dtype)
                return

            torch.nn.Module.__init__(self)
            self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self.padding_idx = padding_idx
            self.max_norm = max_norm
            self.norm_type = norm_type
            self.scale_grad_by_freq = scale_grad_by_freq
            self.sparse = sparse
            # Keep shape/dtype visible for module introspection without reserving storage.
            embedding_dtype = dtype if dtype is not None else torch.get_default_dtype()
            self.weight = torch.nn.Parameter(
                torch.empty((num_embeddings, embedding_dim), device="meta", dtype=embedding_dtype),
                requires_grad=False,
            )
            self.bias = None
            self.weight_comfy_model_dtype = dtype

        def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                                strict, missing_keys, unexpected_keys, error_msgs):

            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Embedding._load_from_state_dict):
                return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                                     missing_keys, unexpected_keys, error_msgs)
            disable_weight_init._lazy_load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                missing_keys,
                unexpected_keys,
                weight_shape=(self.num_embeddings, self.embedding_dim),
            )

        def reset_parameters(self):
            self.bias = None
            return None

        def forward_comfy_cast_weights(self, input, out_dtype=None):
            output_dtype = out_dtype
            if self.weight.dtype == torch.float16 or self.weight.dtype == torch.bfloat16:
                out_dtype = None
            with CastBiasWeightContext(self, device=input.device, dtype=out_dtype, offloadable=True) as (weight, bias):
                return torch.nn.functional.embedding(input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse).to(dtype=output_dtype)

        def host_rows(self, input, out_dtype=None):
            # table not resident: gather the rows from the host copy instead of streaming the table
            x = self.weight[input.reshape(-1).cpu()].to(input.device)
            x = x.view(*input.shape, x.shape[-1])
            return x if out_dtype is None else x.to(dtype=out_dtype)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                if "out_dtype" in kwargs:
                    kwargs.pop("out_dtype")
                return super().forward(*args, **kwargs)

    @classmethod
    def conv_nd(s, dims, *args, **kwargs):
        if dims == 2:
            return s.Conv2d(*args, **kwargs)
        elif dims == 3:
            return s.Conv3d(*args, **kwargs)
        else:
            raise ValueError(f"unsupported dimensions: {dims}")


class manual_cast(disable_weight_init):
    class Linear(disable_weight_init.Linear):
        comfy_cast_weights = True

    class Conv1d(disable_weight_init.Conv1d):
        comfy_cast_weights = True

    class Conv2d(disable_weight_init.Conv2d):
        comfy_cast_weights = True

    class Conv3d(disable_weight_init.Conv3d):
        comfy_cast_weights = True

    class BatchNorm2d(disable_weight_init.BatchNorm2d):
        comfy_cast_weights = True

    class GroupNorm(disable_weight_init.GroupNorm):
        comfy_cast_weights = True

    class LayerNorm(disable_weight_init.LayerNorm):
        comfy_cast_weights = True

    class ConvTranspose2d(disable_weight_init.ConvTranspose2d):
        comfy_cast_weights = True

    class ConvTranspose1d(disable_weight_init.ConvTranspose1d):
        comfy_cast_weights = True

    class RMSNorm(disable_weight_init.RMSNorm):
        comfy_cast_weights = True

    class Embedding(disable_weight_init.Embedding):
        comfy_cast_weights = True


def fp8_linear(self, input):
    """
    Legacy FP8 linear function for backward compatibility.
    Uses QuantizedTensor subclass for dispatch.
    """
    # With dynamic VRAM the weight is still in its file dtype here, use the dtype it gets cast to.
    dtype = comfy.memory_management.tensors_to_geometries([self.weight])[0].dtype
    if dtype not in [torch.float8_e4m3fn]:
        return None

    input_dtype = input.dtype
    input_shape = input.shape
    tensor_3d = input.ndim == 3

    if tensor_3d:
        input = input.reshape(-1, input_shape[2])

    if input.ndim != 2:
        return None
    lora_compute_dtype=comfy.model_management.lora_compute_dtype(input.device)
    scale_weight = torch.ones((), device=input.device, dtype=torch.float32)

    scale_input = torch.ones((), device=input.device, dtype=torch.float32)
    input = torch.clamp(input, min=-448, max=448, out=input)
    input_fp8 = input.to(dtype).contiguous()
    layout_params_input = TensorCoreFP8Layout.Params(scale=scale_input, orig_dtype=input_dtype, orig_shape=tuple(input_fp8.shape))
    quantized_input = QuantizedTensor(input_fp8, "TensorCoreFP8Layout", layout_params_input)

    with CastBiasWeightContext(self, input, dtype=dtype, bias_dtype=input_dtype, offloadable=True, compute_dtype=lora_compute_dtype, want_requant=True) as (w, bias):
        # Wrap weight in QuantizedTensor - this enables unified dispatch
        # Call F.linear - __torch_dispatch__ routes to fp8_linear handler in quant_ops.py!
        w_shape = tuple(w.shape)
        layout_params_weight = TensorCoreFP8Layout.Params(scale=scale_weight, orig_dtype=input_dtype, orig_shape=w_shape)
        quantized_weight = QuantizedTensor(w, "TensorCoreFP8Layout", layout_params_weight)
        o = torch.nn.functional.linear(quantized_input, quantized_weight, bias)

    if tensor_3d:
        o = o.reshape((input_shape[0], input_shape[1], w_shape[0]))

    return o


class fp8_ops(manual_cast):
    class Linear(manual_cast.Linear):
        def reset_parameters(self):
            self.scale_weight = None
            self.scale_input = None
            return None

        def forward_comfy_cast_weights(self, input):
            if len(self.weight_function) == 0 and len(self.bias_function) == 0:
                try:
                    out = fp8_linear(self, input)
                    if out is not None:
                        return out
                except Exception as e:
                    logging.info("Exception during fp8 op: {}".format(e))

            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.linear(input, weight, bias)


CUBLAS_IS_AVAILABLE = False


try:
    from cublas_ops import CublasLinear, cublas_half_matmul
    CUBLAS_IS_AVAILABLE = True
except ImportError:
    pass


if CUBLAS_IS_AVAILABLE:
    class cublas_ops(manual_cast):
        class Linear(CublasLinear, manual_cast.Linear):
            def reset_parameters(self):
                return None

            def forward_comfy_cast_weights(self, input):
                with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                    return cublas_half_matmul(input, weight, bias, self._epilogue_str, self.has_bias)

            def forward(self, *args, **kwargs):
                run_every_op()
                if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                    return self.forward_comfy_cast_weights(*args, **kwargs)
                else:
                    return super().forward(*args, **kwargs)


# ==============================================================================
# Mixed Precision Operations
# ==============================================================================
from . import quant_ops


from .quant_ops import (
    QuantizedTensor,
    QUANT_ALGOS,
    TensorCoreFP8Layout,
    TensorWiseINT8Layout,
    get_layout_class,
)


def _swiglu_eager(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate).mul_(up)


def _situ_eager(x):
    # out of place: the training path runs through here
    hidden, gate = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


INPUT_ACT_EAGER = {
    "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
    "swiglu": _swiglu_eager,
    "situ": _situ_eager,
}


@contextlib.contextmanager
def _input_act_weight(x, input_act, act_weight, act_eps):
    if input_act == "rms_norm" and isinstance(act_weight, torch.nn.Module):
        with act_weight.cast_weight(x) as (weight, _):
            eps = act_weight.eps
            if eps is None:
                eps = torch.finfo(torch.float64 if x.dtype == torch.float64 else torch.float32).eps
            yield weight, eps
    else:
        yield act_weight, act_eps


def _eager_input_act(x, input_act, act_weight=None, act_eps=0.0):
    if input_act is None:
        return x
    if input_act == "rms_norm":
        with _input_act_weight(x, input_act, act_weight, act_eps) as (weight, eps):
            return comfy.rmsnorm.rms_norm(x, weight, eps)
    return INPUT_ACT_EAGER[input_act](x)


def _linear_residual(out, residual, residual_scale):
    return out if residual is None else torch.addcmul(residual, out, residual_scale)


def _fp16_linear_wanted(x):
    """kitchen's fp16-accumulate GEMM replaces a plain linear when the user opted into
        fp16 accumulation and the activation is fp16 on CUDA; weights come through cast_bias_weight."""
    return (getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            and x.dtype == torch.float16 and x.is_cuda)


def _try_quantized_linear_input_act(x, weight, bias, input_act, act_weight, act_eps,
                                   residual, residual_scale):
    if comfy.model_management.in_training or not isinstance(weight, QuantizedTensor):
        return NotImplemented
    with _input_act_weight(x, input_act, act_weight, act_eps) as (act_weight, act_eps):
        return weight.linear_input_act(
            x, bias, input_act=input_act, input_act_weight=act_weight, input_act_eps=act_eps,
            residual=residual, residual_scale=residual_scale,
        )


class CombinedLinear:
    """A residency-scoped combination of consecutive VBAR linears, not a parameter-owning module.

    All members must belong to one prefetch unit, so they fault, resolve and miss together.
    Once combined, the members' weights are gone and the model is committed to the
    combined weight until a miss reloads them. The model owns the split path.
    """
    # The model opts the combined weight into small-M layout, as it does per MixedPrecisionOp.
    comfy_gemv_optimized = False

    @property
    def _full_precision_mm(self):
        # The members' flag is live: a text encoder lifts it for generate (use_quantized_matmul)
        # and restores it for encode, and the combined weight must follow the same contract.
        return self.linears[0]._full_precision_mm

    def __init__(self, linears):
        self.linears = linears
        self._v = None
        self._v_weight = None
        for linear in self.linears:
            linear._combined_linear = self

    def prepare(self, device):
        """Concatenate the members' resident weights in place; they are gone afterwards."""
        weights = []
        for s in self.linears:
            # FIXME: add bias support if ever needed
            if (not isinstance(s, MixedPrecisionOp) or not isinstance(s._v_weight, QuantizedTensor)
                    or s._full_precision_mm or s.comfy_force_forward or s.bias is not None):
                return
            # Other formats may concatenate but cannot run the combined linear_input_act path.
            if s.quant_format not in ("int8_tensorwise", "asym_w4a8_int8", "w6a8_int8"):
                return
            weights.append(s._v_weight)
        # Members are loaded back to back, so their VBAR allocations are consecutive in member order.
        v = (self.linears[0]._v[0], min(s._v[1] for s in self.linears), sum(s._v[2] for s in self.linears))
        weight = comfy.memory_management.cat_gathered(weights, comfy_aimdo.torch.aimdo_to_tensor(v, device))
        if weight is None:
            return
        self._v = v
        self._v_weight = weight
        for s in self.linears:
            s._v_weight = None

    def forward(self, x):
        return self.linear_input_act(x, None)

    def linear_input_act(self, x, input_act, act_weight=None, act_eps=0.0,
                         residual=None, residual_scale=None):
        run_every_op()
        if self._v_weight is None or (self._v is not None and not hasattr(self.linears[0], "_prefetch")):
            return NotImplemented
        if self._full_precision_mm:
            x = _eager_input_act(x, input_act, act_weight, act_eps)
            out = torch.nn.functional.linear(x, self._v_weight.to(dtype=x.dtype).dequantize())
            return _linear_residual(out, residual, residual_scale)
        return _try_quantized_linear_input_act(x, self._v_weight, None, input_act, act_weight, act_eps,
                                               residual, residual_scale)



def linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                     residual=None, residual_scale=None):
    if isinstance(linear, CombinedLinear):
        return linear.linear_input_act(x, input_act, act_weight, act_eps, residual, residual_scale)
    run_every_op()
    weight = linear.weight
    quantized = isinstance(weight, QuantizedTensor)
    if (comfy.model_management.in_training or getattr(linear, "comfy_force_forward", False) or getattr(linear, "_full_precision_mm", False)
            or not ((quantized and weight._layout_cls == "TensorWiseINT8Layout"
                     and not getattr(weight._params, "transposed", False))
                    or (not quantized and _fp16_linear_wanted(x)))):
        out = linear(_eager_input_act(x, input_act, act_weight, act_eps))
        return _linear_residual(out, residual, residual_scale)

    with CastBiasWeightContext(linear, x, offloadable=True,
                               compute_dtype=x.dtype if quantized else None,
                               want_requant=quantized) as (weight, bias):
        return linear_input_act_(x, weight, bias, input_act, act_weight, act_eps,
                                 residual, residual_scale, fp16_accumulation=not quantized)


def linear_input_act_(x, weight, bias, input_act=None, act_weight=None, act_eps=0.0,
                      residual=None, residual_scale=None, *, fp16_accumulation=True):
    """``linear(act(x))``, with ``act`` folded into an INT8 activation quantizer.

    An INT8 linear quantizes its input anyway, so an elementwise activation can
    ride along inside that kernel instead of writing a full-size intermediate to
    HBM and reading it straight back. Worth it for an MLP's down-projection,
    where the intermediate is several times the hidden size, and for a pre-norm
    block's ``linear(rms_norm(x))`` ("rms_norm", which reads the norm's weight
    and eps from act_weight/act_eps).

    With ``residual``/``residual_scale`` the result is the pre-norm block's
    addcmul, ``residual + residual_scale * linear(act(x))``, fused into the
    INT8 GEMM epilogue where supported.

    Linear weights are already prepared. An RMSNorm module in act_weight owns
    its norm-weight cast context; a tensor uses the supplied act_eps directly.
    """
    if input_act is None and residual is None:
        return torch.nn.functional.linear(x, weight, bias)

    if (comfy.model_management.in_training
            or not isinstance(weight, QuantizedTensor)
            or weight._layout_cls != "TensorWiseINT8Layout"
            or getattr(weight._params, "transposed", False)):
        x = _eager_input_act(x, input_act, act_weight, act_eps)
        if (not comfy.model_management.in_training
                and not isinstance(weight, QuantizedTensor)
                and fp16_accumulation and _fp16_linear_wanted(x)):
            return quant_ops.ck.fp16_linear(x, weight, bias, residual=residual, residual_scale=residual_scale)
        return _linear_residual(torch.nn.functional.linear(x, weight, bias), residual, residual_scale)

    qdata, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    with _input_act_weight(x, input_act, act_weight, act_eps) as (act_weight, act_eps):
        return quant_ops.ck.int8_linear(
            x, qdata, scale, bias, x.dtype,
            convrot=getattr(weight._params, "convrot", False),
            convrot_groupsize=getattr(weight._params, "convrot_groupsize", 256),
            input_act=input_act,
            input_act_weight=act_weight,
            input_act_eps=act_eps,
            residual=residual,
            residual_scale=residual_scale,
        )


# Grouped-scale integer weights that run through the shared INT8 GEMM (comfy_kitchen
# AsymW4A8Int8Layout): format -> code width, which also fixes the packed weight width K*bits/8.
_GROUPED_INT8_FORMATS = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}
_INT8_COMPUTE_FORMATS = ("int8_tensorwise", "convrot_w4a4", *_GROUPED_INT8_FORMATS)


class QuantLinearFunc(torch.autograd.Function):
    """Custom autograd function for quantized linear: quantized forward, optionally FP8 backward.

    When training_fp8_bwd is enabled:
      - Forward: quantize input per layout (FP8/NVFP4), use quantized matmul
      - Backward: all matmuls use FP8 tensor cores via torch.mm dispatch
      - Cached input is FP8 (half the memory of bf16)

    When training_fp8_bwd is disabled:
      - Forward: quantize input per layout, use quantized matmul
      - Backward: dequantize weight to compute_dtype, use standard matmul
    """

    @staticmethod
    def forward(ctx, input_float, weight, bias, layout_type, input_scale, compute_dtype):
        input_shape = input_float.shape
        inp = input_float.detach().flatten(0, -2)  # zero-cost view to 2D

        # Quantize input for forward (same layout as weight)
        if layout_type is not None:
            q_input = QuantizedTensor.from_float(inp, layout_type, scale=input_scale)
        else:
            q_input = inp

        w = weight.detach() if weight.requires_grad else weight
        b = bias.detach() if bias is not None and bias.requires_grad else bias

        output = torch.nn.functional.linear(q_input, w, b)

        # Unflatten output to match original input shape
        if len(input_shape) > 2:
            output = output.unflatten(0, input_shape[:-1])

        # Save for backward
        ctx.input_shape = input_shape
        ctx.has_bias = bias is not None
        ctx.compute_dtype = compute_dtype
        ctx.weight_requires_grad = weight.requires_grad
        ctx.fp8_bwd = comfy.model_management.training_fp8_bwd

        if ctx.fp8_bwd:
            # Cache FP8 quantized input — half the memory of bf16
            if isinstance(q_input, QuantizedTensor) and layout_type.startswith('TensorCoreFP8'):
                ctx.q_input = q_input  # already FP8, reuse
            else:
                # NVFP4 or other layout — quantize input to FP8 for backward
                ctx.q_input = QuantizedTensor.from_float(inp, "TensorCoreFP8E4M3Layout")
            ctx.save_for_backward(weight)
        else:
            ctx.q_input = None
            ctx.save_for_backward(input_float, weight)

        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        compute_dtype = ctx.compute_dtype
        grad_2d = grad_output.flatten(0, -2).to(compute_dtype)

        # Value casting — only difference between fp8 and non-fp8 paths
        if ctx.fp8_bwd:
            weight, = ctx.saved_tensors
            # Wrap as FP8 QuantizedTensors → torch.mm dispatches to _scaled_mm
            grad_mm = QuantizedTensor.from_float(grad_2d, "TensorCoreFP8E5M2Layout")
            if isinstance(weight, QuantizedTensor) and weight._layout_cls.startswith("TensorCoreFP8"):
                weight_mm = weight
            elif isinstance(weight, QuantizedTensor):
                weight_mm = QuantizedTensor.from_float(weight.dequantize().to(compute_dtype), "TensorCoreFP8E4M3Layout")
            else:
                weight_mm = QuantizedTensor.from_float(weight.to(compute_dtype), "TensorCoreFP8E4M3Layout")
            input_mm = ctx.q_input
        else:
            input_float, weight = ctx.saved_tensors
            # Standard tensors → torch.mm does regular matmul
            grad_mm = grad_2d
            if isinstance(weight, QuantizedTensor):
                weight_mm = weight.dequantize().to(compute_dtype)
            else:
                weight_mm = weight.to(compute_dtype)
            input_mm = input_float.flatten(0, -2).to(compute_dtype) if ctx.weight_requires_grad else None

        # Computation — same for both paths, dispatch handles the rest
        grad_input = torch.mm(grad_mm, weight_mm)
        if len(ctx.input_shape) > 2:
            grad_input = grad_input.unflatten(0, ctx.input_shape[:-1])

        grad_weight = None
        if ctx.weight_requires_grad:
            grad_weight = torch.mm(grad_mm.t(), input_mm)

        grad_bias = None
        if ctx.has_bias:
            grad_bias = grad_2d.sum(dim=0)

        return grad_input, grad_weight, grad_bias, None, None, None


# Quantized-weight module helpers

def _quantized_apply(module, fn, recurse=True):
    """Re-wrap Parameters after fn so .to()/.cuda() propagate through QuantizedTensor weights."""
    if recurse:
        for child in module.children():
            child._apply(fn)
    for key, param in module._parameters.items():
        if param is None:
            continue
        p = fn(param)
        if (not torch.is_inference_mode_enabled()) and p.is_inference():
            p = p.clone()
        module.register_parameter(key, torch.nn.Parameter(p, requires_grad=False))
    for key, buf in module._buffers.items():
        if buf is not None:
            module._buffers[key] = fn(buf)
    return module


def _load_quantized_module(module, super_load, state_dict, prefix, local_metadata, strict,
                            missing_keys, unexpected_keys, error_msgs, load_extra_params=False):
    """Shared _load_from_state_dict body for quantized-weight modules.

    Pops weight (+ scales, +/- extras), populates module.weight as a Parameter
    or Parameter-wrapped QuantizedTensor, then calls super_load and strips
    consumed keys from missing_keys. Reads compute_dtype from factory_kwargs
    and disabled formats from module._disabled_formats.
    """
    device = module.factory_kwargs["device"]
    compute_dtype = module.factory_kwargs["dtype"]
    disabled_formats = module._disabled_formats
    layer_name = prefix.rstrip('.')

    weight = state_dict.pop(f"{prefix}weight", None)
    if weight is None:
        logging.warning(f"Missing weight for layer {layer_name}")
        module.weight = None
        return
    manually_loaded_keys = [f"{prefix}weight"]

    def pop_scale(name, dtype=None):
        key = f"{prefix}{name}"
        v = state_dict.pop(key, None)
        if v is not None:
            v = v.to(device=device)
            if dtype is not None:
                v = v.view(dtype=dtype)
            manually_loaded_keys.append(key)
        return v

    layer_conf = state_dict.pop(f"{prefix}comfy_quant", None)
    if layer_conf is not None:
        layer_conf = json.loads(layer_conf.numpy().tobytes())

    if layer_conf is None:
        module.weight = torch.nn.Parameter(weight.to(device=device, dtype=compute_dtype), requires_grad=False)
    else:
        module.quant_format = layer_conf.get("format", None)
        module._full_precision_mm_config = layer_conf.get("full_precision_matrix_mult", False)
        if not module._full_precision_mm:
            module._full_precision_mm = module._full_precision_mm_config
        if module.quant_format in disabled_formats:
            module._full_precision_mm = True
        if module.quant_format is None:
            raise ValueError(f"Unknown quantization format for layer {layer_name}")

        qconfig = QUANT_ALGOS[module.quant_format]
        module.layout_type = qconfig["comfy_tensor_layout"]
        layout_cls = get_layout_class(module.layout_type)

        # Per-format scales; fp8 dtype views handle both legacy uint8-on-disk and native fp8.
        if module.quant_format in ("float8_e4m3fn", "float8_e5m2"):
            scales = {"scale": pop_scale("weight_scale")}
        elif module.quant_format == "mxfp8":
            bs = pop_scale("weight_scale", torch.float8_e8m0fnu)
            if bs is None:
                raise ValueError(f"Missing MXFP8 block scales for layer {layer_name}")
            scales = {"scale": bs}
        elif module.quant_format == "nvfp4":
            ts = pop_scale("weight_scale_2")
            bs = pop_scale("weight_scale", torch.float8_e4m3fn)
            if ts is None or bs is None:
                raise ValueError(f"Missing NVFP4 scales for layer {layer_name}")
            scales = {"scale": ts, "block_scale": bs}
        elif module.quant_format == "int8_tensorwise":
            scale = pop_scale("weight_scale")
            if scale is None:
                raise ValueError(f"Missing INT8 weight scale for layer {layer_name}")
            scales = {"scale": scale}
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            if layer_conf.get("convrot", params_conf.get("convrot", False)):
                scales["convrot"] = True
                scales["convrot_groupsize"] = int(
                    layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                )
        elif module.quant_format == "convrot_w4a4":
            scale = pop_scale("weight_scale")
            if scale is None:
                raise ValueError(f"Missing ConvRot W4A4 weight scale for layer {layer_name}")
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            scales = {
                "scale": scale,
                "convrot_groupsize": int(
                    layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                ),
                "quant_group_size": 64,
                "linear_dtype": layer_conf.get("linear_dtype", params_conf.get("linear_dtype", "int4")),
            }
        elif module.quant_format in _GROUPED_INT8_FORMATS:
            # asym_w4a8_int8: int4 weight (packed int8 [N,K/2]) + optional Lloyd-Max codebook;
            # w6a8_int8: uniform int6 weight (packed int8 [N,3K/4]). Both carry an fp8 per-group
            # scale (weight_s_rel) and an fp32 per-channel scale (weight_s_channel).
            bits = _GROUPED_INT8_FORMATS[module.quant_format]
            if weight.shape[1] * 8 != module._orig_shape[1] * bits:
                raise ValueError(
                    f"{module.quant_format} layer {layer_name}: packed weight width {weight.shape[1]} "
                    f"does not match K={module._orig_shape[1]} at {bits} bits"
                )
            scale = pop_scale("weight_s_rel")
            if scale is None:
                raise ValueError(f"Missing {module.quant_format} group scale (weight_s_rel) for layer {layer_name}")
            if scale.dtype == torch.uint8:
                scale = scale.view(torch.float8_e4m3fn)
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            scales = {
                "scale": scale,
                "s_channel": pop_scale("weight_s_channel"),
                "codebook": pop_scale("weight_codebook"),
                "group_size": int(layer_conf.get("group_size", params_conf.get("group_size", 16))),
                "convrot_groupsize": int(
                    layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                ),
            }
        else:
            raise ValueError(f"Unsupported quantization format: {module.quant_format}")

        params = layout_cls.Params(**scales, orig_dtype=compute_dtype, orig_shape=module._orig_shape)
        module.weight = torch.nn.Parameter(
            QuantizedTensor(weight.to(device=device, dtype=qconfig["storage_t"]), module.layout_type, params),
            requires_grad=False,
        )

        if load_extra_params:
            for param_name in qconfig["parameters"]:
                if param_name in {"weight_scale", "weight_scale_2"}:
                    continue
                param_key = f"{prefix}{param_name}"
                _v = state_dict.pop(param_key, None)
                if _v is None:
                    continue
                module.register_parameter(param_name, torch.nn.Parameter(_v.to(device=device), requires_grad=False))
                manually_loaded_keys.append(param_key)

    super_load(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
    for key in manually_loaded_keys:
        if key in missing_keys:
            missing_keys.remove(key)


def _quantized_weight_state_dict(module, sd, prefix, extra_quant_conf=None, extra_quant_params=()):
    """Shared state_dict body. extra_quant_conf merges into the comfy_quant JSON;
    extra_quant_params names attributes written as additional top-level keys."""
    if not hasattr(module, 'weight'):
        logging.warning(f"Warning: state dict on uninitialized op {prefix}")
        return sd
    bias = getattr(module, 'bias', None)
    if bias is not None:
        sd[f"{prefix}bias"] = bias
    if module.weight is None:
        return sd
    if isinstance(module.weight, QuantizedTensor):
        sd.update(module.weight.state_dict(f"{prefix}weight"))
        quant_conf = {"format": module.quant_format}
        if getattr(module, '_full_precision_mm_config', False):
            quant_conf["full_precision_matrix_mult"] = True
        params = getattr(module.weight, "_params", None)
        if module.quant_format == "int8_tensorwise" and getattr(params, "convrot", False):
            quant_conf["convrot"] = True
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
        elif module.quant_format == "convrot_w4a4":
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
            linear_dtype = getattr(params, "linear_dtype", "int4")
            if linear_dtype != "int4":
                quant_conf["linear_dtype"] = linear_dtype
        elif module.quant_format in _GROUPED_INT8_FORMATS:
            quant_conf["group_size"] = getattr(params, "group_size", 16)
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
        if extra_quant_conf:
            quant_conf.update(extra_quant_conf)
        sd[f"{prefix}comfy_quant"] = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)
        for name in extra_quant_params:
            value = getattr(module, name, None)
            if value is not None:
                sd[f"{prefix}{name}"] = value
    else:
        sd[f"{prefix}weight"] = module.weight
    return sd


class MixedPrecisionOp(CastWeightBiasOp):
    quant_format = None
    # Prefer small-M execution; Kitchen owns the layout and preserves GEMM support.
    # Keep opt-in until extensive testing allows unconditional relayout and a single
    # resident layout/kernel path instead of parallel canonical and packed paths.
    comfy_gemv_optimized = False

    def can_use_quantized_matmul(self, disabled_formats):
        return (self.quant_format in QUANT_ALGOS
                and not self._full_precision_mm_config
                and self.quant_format not in self._disabled_formats
                and self.quant_format not in disabled_formats)


def mixed_precision_ops(quant_config={}, compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[]):
    class MixedPrecisionOps(manual_cast):
        _quant_config = quant_config
        _compute_dtype = compute_dtype
        _full_precision_mm = full_precision_mm
        _disabled = disabled

        class Linear(torch.nn.Module, MixedPrecisionOp):
            _disabled_formats = disabled

            def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
                super().__init__()

                self.factory_kwargs = {"device": device, "dtype": MixedPrecisionOps._compute_dtype}

                self.in_features = in_features
                self.out_features = out_features
                self._orig_shape = (out_features, in_features)
                if bias:
                    self.bias = torch.nn.Parameter(torch.empty(out_features, **self.factory_kwargs))
                else:
                    self.register_parameter("bias", None)

                self.tensor_class = None
                self._full_precision_mm = MixedPrecisionOps._full_precision_mm
                self._full_precision_mm_config = False

            def reset_parameters(self):
                return None

            def _load_from_state_dict(self, *args):
                _load_quantized_module(self, super()._load_from_state_dict, *args, load_extra_params=True)

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix, extra_quant_params=("input_scale", "pre_quant_scale"))

            def _forward(self, input, weight, bias):
                return torch.nn.functional.linear(input, weight, bias)

            def forward_comfy_cast_weights(
                self,
                input,
                compute_dtype=None,
                want_requant=False,
                weight_only_quant=False,
            ):
                if not weight_only_quant:
                    with CastBiasWeightContext(
                        self,
                        input,
                        offloadable=True,
                        compute_dtype=compute_dtype,
                        want_requant=want_requant,
                    ) as (weight, bias):
                        if self._full_precision_mm and isinstance(weight, QuantizedTensor):
                            weight = weight.dequantize()
                        return self._forward(input, weight, bias)

                with CastBiasWeightContext(
                    self,
                    input=None,
                    dtype=self.weight.dtype,
                    device=input.device,
                    bias_dtype=input.dtype,
                    offloadable=True,
                    compute_dtype=compute_dtype,
                    want_requant=True,
                ) as (weight, bias):
                    weight = weight.to(dtype=input.dtype)
                    return self._forward(input, weight, bias)

            def forward(self, input, *args, **kwargs):
                run_every_op()

                # ModelOpt AWQ-style smoothing
                pre_quant_scale = getattr(self, 'pre_quant_scale', None)
                if pre_quant_scale is not None:
                    input = input * comfy.model_management.cast_to_device(pre_quant_scale, input.device, input.dtype)

                input_shape = input.shape
                reshaped_nd = False
                #If cast needs to apply lora, it should be done in the compute dtype
                compute_dtype = input.dtype

                _use_quantized = (
                    getattr(self, 'layout_type', None) is not None and
                    not isinstance(input, QuantizedTensor) and not self._full_precision_mm and
                    not getattr(self, 'comfy_force_cast_weights', False) and
                    len(self.weight_function) == 0 and len(self.bias_function) == 0
                )
                quantize_input = QUANT_ALGOS.get(getattr(self, 'quant_format', None), {}).get("quantize_input", True)

                # Training path: quantized forward with compute_dtype backward via autograd function
                if (input.requires_grad and _use_quantized and quantize_input):
                    with CastBiasWeightContext(
                        self,
                        input,
                        offloadable=True,
                        compute_dtype=compute_dtype,
                        want_requant=True
                    ) as (weight, bias):
                        scale = getattr(self, 'input_scale', None)
                        if scale is not None:
                            scale = comfy.model_management.cast_to_device(scale, input.device, None)

                        return QuantLinearFunc.apply(
                            input, weight, bias, self.layout_type, scale, compute_dtype
                        )

                # Inference path (unchanged)
                if _use_quantized and quantize_input:

                    # Reshape >=3D tensors to 2D for quantization (needed for NVFP4 and others)
                    input_reshaped = input.reshape(-1, input_shape[-1]) if input.ndim >= 3 else input

                    # Fall back to non-quantized for non-2D tensors
                    if input_reshaped.ndim == 2:
                        reshaped_nd = input.ndim >= 3
                        # dtype is now implicit in the layout class
                        scale = getattr(self, 'input_scale', None)
                        if scale is not None:
                            scale = comfy.model_management.cast_to_device(scale, input.device, None)
                        input = QuantizedTensor.from_float(input_reshaped, self.layout_type, scale=scale)

                weight_only_quant = _use_quantized and not quantize_input and isinstance(self.weight, QuantizedTensor)
                output = self.forward_comfy_cast_weights(
                    input,
                    compute_dtype,
                    want_requant=isinstance(input, QuantizedTensor),
                    weight_only_quant=weight_only_quant,
                )

                # Reshape output back to original rank if input was >2D
                if reshaped_nd:
                    output = output.reshape((*input_shape[:-1], self.weight.shape[0]))

                return output

            def convert_weight(self, weight, inplace=False, **kwargs):
                if isinstance(weight, QuantizedTensor):
                    return weight.dequantize()
                else:
                    return weight

            def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
                if getattr(self, 'layout_type', None) is not None:
                    weight = self.weight.requantize_from_float(weight, scale="recalculate", stochastic_rounding=seed, inplace_ops=True).to(self.weight.dtype)
                else:
                    weight = weight.to(self.weight.dtype)
                if return_weight:
                    return weight

                assert inplace_update is False  # TODO: eventually remove the inplace_update stuff
                self.weight = torch.nn.Parameter(weight, requires_grad=False)

            def _apply(self, fn, recurse=True):  # This is to get torch.compile + moving weights to another device working
                return _quantized_apply(self, fn, recurse)

        class MoEExperts(torch.nn.Module, MixedPrecisionOp):
            """Container for E quantized expert weights, indexed via expert_weight(i).

            The bank lives on self.weight as a single 3D tensor — either a
            compute_dtype Parameter or a Parameter wrapping a QuantizedTensor
            with leading expert dim.

            State-dict layout matches mixed_precision_ops.Linear with a leading
            expert dim:
                {prefix}.weight          quant data (storage_t), leading dim = E
                {prefix}.weight_scale    block / per-tensor scale
                {prefix}.weight_scale_2  [E] or scalar           NVFP4 only
                {prefix}.bias            [E, out_features]       optional, compute_dtype
                {prefix}.comfy_quant     json -> {{"format": "...", "num_experts": E}}

            Without comfy_quant the weight loads as a plain compute_dtype 3D Parameter [E, out, in].
            """

            _disabled_formats = disabled

            def __init__(self, num_experts: int, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
                super().__init__()
                self.num_experts = num_experts
                self.in_features = in_features
                self.out_features = out_features
                self._orig_shape = (num_experts, out_features, in_features)
                self.factory_kwargs = {"device": device, "dtype": MixedPrecisionOps._compute_dtype}
                if bias:
                    self.bias = torch.nn.Parameter(torch.empty(num_experts, out_features, **self.factory_kwargs))
                else:
                    self.register_parameter("bias", None)

                # Populated by _load_from_state_dict:
                self.weight = None
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm = MixedPrecisionOps._full_precision_mm
                self._full_precision_mm_config = False
                self._resident_bank = None

            def reset_parameters(self):
                return None

            def _apply(self, fn, recurse=True):
                return _quantized_apply(self, fn, recurse)

            def _load_from_state_dict(self, state_dict, prefix, *args):
                layer_conf = state_dict.get(f"{prefix}comfy_quant", None)
                quant_format = json.loads(layer_conf.numpy().tobytes()).get("format") if layer_conf is not None else None
                scale = state_dict.get(f"{prefix}weight_scale", None)
                if quant_format in _GROUPED_INT8_FORMATS or (quant_format == "int8_tensorwise" and scale is not None and scale.ndim == 3):
                    # per-row scaled layouts are 2-D only: keep the bank as [E * out, in] and slice rows per expert
                    for name in ("weight", "weight_scale", "weight_s_rel", "weight_s_channel"):
                        t = state_dict.get(f"{prefix}{name}", None)
                        if t is not None and t.ndim > 1 and t.shape[0] == self.num_experts:
                            state_dict[f"{prefix}{name}"] = t.reshape(self.num_experts * t.shape[1], *t.shape[2:])
                    self._orig_shape = (self.num_experts * self.out_features, self.in_features)
                _load_quantized_module(self, super()._load_from_state_dict, state_dict, prefix, *args, load_extra_params=False)

            def expert_weight(self, i: int):
                """Expert i's weight (Tensor or per-expert QuantizedTensor view)."""
                if isinstance(self.weight, QuantizedTensor):
                    return self._expert_qt_from(self.weight, i)
                return self.weight[i]

            def _cast_bank(self, input):
                # A quantized bank stays quantized: the layouts dequantize one [out, in] matrix at a time, per expert.
                if isinstance(self.weight, QuantizedTensor):
                    return CastBiasWeightContext(self, input=None, dtype=self.weight.dtype, device=input.device, bias_dtype=input.dtype, offloadable=True)
                return CastBiasWeightContext(self, input, offloadable=True)

            def _dequantize_bank(self, weight, dtype):
                # in expert chunks: the W4A8 dequantize kernel allocates over twice its output in temporaries
                flat = QuantizedTensor(weight._qdata, weight._layout_cls, dataclasses.replace(weight._params, orig_dtype=dtype))
                out = torch.empty((self.num_experts, self.out_features, self.in_features), dtype=dtype, device=weight.device)
                step = max(1, (256 << 20) // (self.out_features * self.in_features * out.element_size()))
                for first in range(0, self.num_experts, step):
                    last = min(first + step, self.num_experts)
                    out[first:last] = self._bank_rows(flat, first, last).dequantize().view(last - first, self.out_features, self.in_features)
                return out

            def _bank_rows(self, weight: QuantizedTensor, first: int, last: int) -> QuantizedTensor:
                """Experts [first, last) of a flat [E * out, in] bank as one QuantizedTensor."""
                params = weight._params
                rows = slice(first * self.out_features, last * self.out_features)
                per_row = {f.name: getattr(params, f.name)[rows] for f in dataclasses.fields(params) if torch.is_tensor(getattr(params, f.name)) and getattr(params, f.name).ndim >= 1 and getattr(params, f.name).shape[0] == weight._qdata.shape[0]}
                return QuantizedTensor(weight._qdata[rows], weight._layout_cls, dataclasses.replace(params, orig_shape=((last - first) * self.out_features, self.in_features), **per_row))

            @contextlib.contextmanager
            def bank_resident(self, input):
                """Cast the whole bank once; expert_linear inside reuses the cast.
                Not re-entrant — do not nest calls on the same instance.
                """
                with self._cast_bank(input) as (weight, bias):
                    if self._full_precision_mm and isinstance(weight, QuantizedTensor) and weight._qdata.ndim == 2:  # flat per-row banks; 3-D banks dequantize per expert
                        weight = self._dequantize_bank(weight, input.dtype)
                    self._resident_bank = (weight, bias)
                    try:
                        yield self
                    finally:
                        self._resident_bank = None

            def expert_linear(self, input: torch.Tensor, i: int) -> torch.Tensor:
                """Linear against expert i's weight (with optional bias)."""
                resident = getattr(self, "_resident_bank", None)
                if resident is not None:
                    weight, bias = resident
                    return self._expert_linear_impl(input, weight, bias, i)
                with self._cast_bank(input) as (weight, bias):
                    return self._expert_linear_impl(input, weight, bias, i)

            def _expert_linear_impl(self, input, weight, bias, i):
                if isinstance(weight, QuantizedTensor):
                    qw = self._expert_qt_from(weight, i)
                else:
                    qw = cast_to_input(weight[i], input, copy=False)
                b = cast_to_input(bias[i], input, copy=False) if bias is not None else None

                if isinstance(qw, QuantizedTensor):
                    use_fast = (
                        not self._full_precision_mm
                        and qw.layout_cls.supports_fast_matmul()
                        and input.dim() == 2
                    )
                    if use_fast:
                        qin = QuantizedTensor.from_float(input, self.layout_type) if QUANT_ALGOS[self.quant_format].get("quantize_input", True) else input
                        return torch.nn.functional.linear(qin, qw, b)
                    qw = cast_to_input(qw.dequantize(), input, copy=False)
                return torch.nn.functional.linear(input, qw, b)

            def _expert_qt_from(self, weight: QuantizedTensor, i: int) -> QuantizedTensor:
                """Build a per-expert QuantizedTensor by indexing into a resident bank."""
                if weight._qdata.ndim == 2:
                    return self._bank_rows(weight, i, i + 1)
                params = weight._params
                kwargs = {
                    "scale": params.scale[i] if params.scale.dim() else params.scale,
                    "orig_dtype": params.orig_dtype,
                    "orig_shape": (self.out_features, self.in_features),
                }
                if hasattr(params, "block_scale"): # NVFP4
                    kwargs["block_scale"] = params.block_scale[i]
                if hasattr(params, "quant_group_size"):
                    kwargs["quant_group_size"] = params.quant_group_size
                if hasattr(params, "convrot"):
                    kwargs["convrot"] = params.convrot
                if hasattr(params, "convrot_groupsize"):
                    kwargs["convrot_groupsize"] = params.convrot_groupsize
                if hasattr(params, "linear_dtype"):
                    kwargs["linear_dtype"] = params.linear_dtype
                return QuantizedTensor(weight._qdata[i], weight._layout_cls, type(params)(**kwargs))

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix, extra_quant_conf={"num_experts": self.num_experts})

        class Embedding(manual_cast.Embedding):
            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                weight_key = f"{prefix}weight"
                layer_conf = state_dict.pop(f"{prefix}comfy_quant", None)
                if layer_conf is not None:
                    layer_conf = json.loads(layer_conf.numpy().tobytes())

                # Only fp8 and int8_tensorwise support per-row dequant via index select.
                # Block-scaled formats (NVFP4, MXFP8) can't do per-row lookup efficiently.
                quant_format = layer_conf.get("format") if layer_conf is not None else None
                manually_loaded_keys = []

                if quant_format in ("float8_e4m3fn", "float8_e5m2", "int8_tensorwise") and weight_key in state_dict:
                    self.quant_format = quant_format
                    qconfig = QUANT_ALGOS[quant_format]
                    self.layout_type = qconfig["comfy_tensor_layout"]
                    layout_cls = get_layout_class(self.layout_type)
                    weight = state_dict.pop(weight_key)
                    manually_loaded_keys.append(weight_key)

                    scale_key = f"{prefix}weight_scale"
                    scale = state_dict.pop(scale_key, None)
                    if scale is not None:
                        scale = scale.float()
                        manually_loaded_keys.append(scale_key)

                    extra = {}
                    if quant_format == "int8_tensorwise" and layer_conf.get("convrot", False):
                        # rotated embedding table: record it so the forward un-rotates after lookup
                        extra["convrot"] = True
                        extra["convrot_groupsize"] = int(layer_conf.get("convrot_groupsize", 256))
                    params = layout_cls.Params(
                        scale=scale if scale is not None else torch.ones((), dtype=torch.float32),
                        orig_dtype=MixedPrecisionOps._compute_dtype,
                        orig_shape=(self.num_embeddings, self.embedding_dim),
                        **extra,
                    )
                    self.weight = torch.nn.Parameter(
                        QuantizedTensor(weight.to(dtype=qconfig["storage_t"]), qconfig["comfy_tensor_layout"], params),
                        requires_grad=False)
                elif layer_conf is not None:
                    # Unsupported format — restore the marker so it round-trips; fall through to default load.
                    state_dict[f"{prefix}comfy_quant"] = torch.tensor(
                        list(json.dumps(layer_conf).encode('utf-8')), dtype=torch.uint8)

                super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
                for k in manually_loaded_keys:
                    if k in missing_keys:
                        missing_keys.remove(k)

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix)

            def host_rows(self, input, out_dtype=None):
                weight = self.weight
                if not isinstance(weight, QuantizedTensor):
                    return super().host_rows(input, out_dtype=out_dtype)
                if self.quant_format != "int8_tensorwise":
                    # TODO: fp8 tables still stream through the cast buffer
                    return self.forward_comfy_cast_weights(input, out_dtype=out_dtype)
                idx = input.reshape(-1).cpu()
                params = weight._params
                scale = params.scale[idx] if params.scale.dim() >= 2 else params.scale  # per-row scale is [vocab, 1], as dequantize_embedding expects
                params = dataclasses.replace(params, scale=scale.to(input.device))
                rows = weight._qdata[idx].to(input.device)
                x = get_layout_class(self.layout_type).dequantize_embedding(rows, params, torch.arange(idx.numel(), device=input.device))
                x = x.view(*input.shape, x.shape[-1])
                return x if out_dtype is None else x.to(dtype=out_dtype)

            def forward_comfy_cast_weights(self, input, out_dtype=None):
                weight = self.weight

                # Optimized path: lookup in fp8/int8, dequantize only the selected rows.
                if isinstance(weight, QuantizedTensor) and len(self.weight_function) == 0:
                    with CastBiasWeightContext(self, device=input.device, dtype=weight.dtype, offloadable=True) as (qdata, _bias):
                        if isinstance(qdata, QuantizedTensor):
                            params = qdata._params
                            scale = params.scale
                            qdata = qdata._qdata
                        else:
                            params = weight._params
                            scale = None

                        # int8: per-row scale possible ConvRot, so let the layout do the gather
                        if self.quant_format == "int8_tensorwise":
                            x = get_layout_class(self.layout_type).dequantize_embedding(qdata, params, input)
                            return x if out_dtype is None else x.to(dtype=out_dtype)

                        x = torch.nn.functional.embedding(
                            input, qdata, self.padding_idx, self.max_norm,
                            self.norm_type, self.scale_grad_by_freq, self.sparse)
                    target_dtype = out_dtype if out_dtype is not None else weight._params.orig_dtype
                    x = x.to(dtype=target_dtype)
                    if scale is not None:
                        x = x * scale.to(dtype=target_dtype)
                    return x

                # Fallback for non-quantized or weight_function (LoRA) case
                return super().forward_comfy_cast_weights(input, out_dtype=out_dtype)

    return MixedPrecisionOps


def get_disabled_quant_formats(device=None):
    disabled = set()
    if not comfy.model_management.supports_nvfp4_compute(device):
        disabled.add("nvfp4")
    if not comfy.model_management.supports_mxfp8_compute(device):
        disabled.add("mxfp8")
    if not comfy.model_management.supports_fp8_compute(device):
        disabled.add("float8_e4m3fn")
        disabled.add("float8_e5m2")
    if not comfy.model_management.supports_int8_compute(device):
        disabled.update(_INT8_COMPUTE_FORMATS)
    return disabled


@contextlib.contextmanager
def use_quantized_matmul(model, device):
    disabled = get_disabled_quant_formats(device)
    previous = []
    try:
        for module in model.modules():
            if isinstance(module, MixedPrecisionOp) and module.can_use_quantized_matmul(disabled):
                previous.append((module, module._full_precision_mm))
                module._full_precision_mm = False
        yield
    finally:
        for module, full_precision_mm in previous:
            module._full_precision_mm = full_precision_mm


def pick_operations(weight_dtype, compute_dtype, load_device=None, disable_fast_fp8=False, fp8_optimizations=False, model_config=None):
    if model_config and hasattr(model_config, 'quant_config') and model_config.quant_config:
        logging.info("Using mixed precision operations")
        disabled = get_disabled_quant_formats(load_device)
        logging.info("Native ops: {} {}".format(", ".join(QUANT_ALGOS.keys() - disabled), ", emulated ops: {}".format(", ".join(disabled)) if len(disabled) > 0 else ""))
        return mixed_precision_ops(model_config.quant_config, compute_dtype, disabled=disabled)

    fp8_compute = comfy.model_management.supports_fp8_compute(load_device)
    if (
        fp8_compute and
        (fp8_optimizations or PerformanceFeature.Fp8MatrixMultiplication in args.fast) and
        not disable_fast_fp8
    ):
        return fp8_ops

    if (
        PerformanceFeature.CublasOps in args.fast and
        CUBLAS_IS_AVAILABLE and
        weight_dtype == torch.float16 and
        (compute_dtype == torch.float16 or compute_dtype is None)
    ):
        logging.info("Using cublas ops")
        return cublas_ops

    if compute_dtype is None or weight_dtype == compute_dtype:
        return disable_weight_init

    return manual_cast


# ===== 上游实现副本（未串联槽环节点的模型走这里，保证与上游逐字一致）=====
def _slotring_up_cast_modules_with_vbar(comfy_modules, dtype, device, bias_dtype, non_blocking, return_faulted=False):
    offload_stream = None
    cast_buffer = None
    cast_buffer_offset = 0
    if return_faulted:
        fully_faulted = all(not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias"))

    def ensure_offload_stream(module, required_size, check_largest):
        nonlocal offload_stream
        nonlocal cast_buffer

        if offload_stream is None:
            offload_stream = comfy.model_management.get_offload_stream(device)
        if offload_stream is None or not check_largest or len(comfy_modules) != 1:
            return

        current_size = 0 if cast_buffer is None else cast_buffer.size()
        if current_size < required_size and module is comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT[0]:
            offload_stream = comfy.model_management.get_offload_stream(device)
            cast_buffer = None
        if required_size > comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT[1]:
            comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT = (module, required_size)

    def get_cast_buffer(buffer_size):
        nonlocal offload_stream
        nonlocal cast_buffer
        nonlocal cast_buffer_offset

        if buffer_size == 0:
            return None

        if offload_stream is None:
            return torch.empty((buffer_size,), dtype=torch.uint8, device=device)

        cast_buffer = comfy.model_management.get_aimdo_cast_buffer(offload_stream, device)
        buffer = comfy_aimdo.torch.aimdo_to_tensor(cast_buffer.get(buffer_size, cast_buffer_offset), device)
        cast_buffer_offset += buffer_size
        return buffer

    group_faults = {}
    dropped_groups = []
    for s in comfy_modules:
        group = s._combined_linear
        if group is not None and group._v_weight is not None and len(comfy_modules) == 1:
            group._v_weight = None
            for m in group.linears:
                m._v_signature = None
        if group is None or group._v_weight is None:
            signature = comfy_aimdo.model_vbar.vbar_fault(s._v)
            resident = comfy_aimdo.model_vbar.vbar_signature_compare(signature, s._v_signature)
        else:
            # A combined group's members hold each other's bytes, so one member's miss
            # is a miss for all of them. Fault the peers now; each keeps that fault's
            # pin as its own, so every member must be in comfy_modules. An uncombined
            # group's members fault individually above, which also keeps the
            # single-module cast path from pinning peers it never releases.
            if s not in group_faults:
                for m in group.linears:
                    signature = comfy_aimdo.model_vbar.vbar_fault(m._v)
                    group_faults[m] = (signature, comfy_aimdo.model_vbar.vbar_signature_compare(signature, m._v_signature))
                if not all(group_faults[m][1] for m in group.linears):
                    # Dropped after the loop: a member that already holds its group fault
                    # must not fall into the uncombined branch and take a second pin.
                    dropped_groups.append(group)
                    for m in group.linears:
                        group_faults[m] = (group_faults[m][0], False)
            signature, resident = group_faults.pop(s)
        if return_faulted and (signature is None or not resident):
            fully_faulted = False
        prefetch = {
            "signature": signature,
            "resident": resident,
        }

        if resident:
            s._prefetch = prefetch
            continue

        materialize_meta_param(s, ["weight", "bias"])
        xfer_dest = comfy_aimdo.torch.aimdo_to_tensor(s._v, device) if signature is not None else None
        cast_geometry = comfy.memory_management.tensors_to_geometries([ s.weight, s.bias ])
        cast_dest = None
        needs_cast = False

        xfer_source = [ s.weight, s.bias ]
        fast_disk = s._pin_state["fast_disk"]
        subset = "weights-fast" if fast_disk else "weights"
        pin = comfy.pinned_memory.get_pin(s, subset=subset)
        if pin is None and not fast_disk:
            loaded_pin = comfy.pinned_memory.get_pin(s, subset="weights-loaded")
            if loaded_pin is not None or signature is not None:
                subset = "weights-loaded"
                pin = loaded_pin
        if pin is not None:
            xfer_source = [ pin ]

        for data, geometry in zip([ s.weight, s.bias ], cast_geometry):
            if data is None:
                continue
            if data.dtype != geometry.dtype:
                needs_cast = True
                cast_dest = xfer_dest
                xfer_dest = None
                break

        dest_size = comfy.memory_management.vram_aligned_size(xfer_source)
        ensure_offload_stream(s, dest_size if xfer_dest is None else 0, True)
        if xfer_dest is None:
            xfer_dest = get_cast_buffer(dest_size)

        def cast_maybe_lowvram_patch(xfer_source, xfer_dest, stream, xfer_dest2=None):
            if xfer_source is not None:
                if getattr(xfer_source, "is_lowvram_patch", False):
                    if xfer_dest is not None:
                        xfer_source.prepare(xfer_dest, stream, copy=True, commit=False)
                        xfer_source = [ xfer_dest ]
                        xfer_dest = xfer_dest2
                        xfer_dest2 = None
                    elif xfer_dest2 is not None:
                        xfer_source.prepare(xfer_dest2, stream, copy=True, commit=False)
                        return
                    else:
                        return
                comfy.model_management.cast_to_gathered(xfer_source, xfer_dest, non_blocking=non_blocking, stream=stream, r2=xfer_dest2)

        def handle_pin(m, pin, source, dest, subset="weights", size=None):
            if pin is not None:
                cast_maybe_lowvram_patch([pin], dest, offload_stream)
                return
            if signature is None or not fast_disk or args.high_ram:
                comfy.pinned_memory.pin_memory(m, subset=subset, size=size)
                pin = comfy.pinned_memory.get_pin(m, subset=subset)
            cast_maybe_lowvram_patch(source, pin, offload_stream, xfer_dest2=dest)

        if not isinstance(s, WritableWeight) or s.read_before_write:
            handle_pin(s, pin, xfer_source, xfer_dest, subset=subset, size=dest_size)

        for param_key in ("weight", "bias"):
            lowvram_source = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_source is not None:
                ensure_offload_stream(s, cast_buffer_offset, False)
                lowvram_size = lowvram_source.memory_required()
                lowvram_dest = get_cast_buffer(lowvram_size)
                lowvram_source.prepare(lowvram_dest, None, copy=False, commit=True)

                subset = "patches-fast" if fast_disk else "patches"
                pin = comfy.pinned_memory.get_pin(lowvram_source, subset=subset)
                if pin is None and not fast_disk:
                    loaded_pin = comfy.pinned_memory.get_pin(lowvram_source, subset="patches-loaded")
                    if loaded_pin is not None:
                        subset = "patches-loaded"
                        pin = loaded_pin
                    elif signature is not None:
                        subset = "patches-loaded"
                handle_pin(lowvram_source, pin, lowvram_source, lowvram_dest, subset=subset, size=lowvram_size)


        prefetch["xfer_dest"] = xfer_dest
        prefetch["cast_dest"] = cast_dest
        prefetch["cast_geometry"] = cast_geometry
        prefetch["needs_cast"] = needs_cast
        s._prefetch = prefetch

    for group in dropped_groups:
        group._v_weight = None
    if return_faulted:
        return offload_stream, fully_faulted
    return offload_stream


def _slotring_up_resolve_cast_module_with_vbar(s, dtype, device, bias_dtype, compute_dtype, want_requant, return_weights=True):

    prefetch = getattr(s, "_prefetch", None)

    if _RING_DIAG and not getattr(s, "_ring_cast_logged", False):
        try:
            object.__setattr__(s, "_ring_cast_logged", True)
            logging.info("[ring-cast] mod=%s needs_cast=%s resident=%s compute_dtype=%s wdtype=%s fns=%s",
                         tuple(getattr(s.weight, "shape", ())), prefetch.get("needs_cast"),
                         prefetch.get("resident"), compute_dtype,
                         repr(getattr(s.weight, "dtype", None)),
                         [getattr(f, "__name__", repr(f))[:40] for f in (getattr(s, "weight_function", None) or [])])
        except Exception:
            pass

    if prefetch["resident"]:
        weight = s._v_weight
        bias = s._v_bias
    else:
        xfer_dest = prefetch["xfer_dest"]
        if prefetch["needs_cast"]:
            cast_dest = prefetch["cast_dest"] if prefetch["cast_dest"] is not None else torch.empty((comfy.memory_management.vram_aligned_size(prefetch["cast_geometry"]),), dtype=torch.uint8, device=device)
            _ct = _ring_cast_trace_begin(prefetch)
            for pre_cast, post_cast in zip(comfy.memory_management.interpret_gathered_like([s.weight, s.bias ], xfer_dest),
                                           comfy.memory_management.interpret_gathered_like(prefetch["cast_geometry"], cast_dest)):
                if post_cast is not None:
                    post_cast.copy_(pre_cast)
            _ring_cast_trace_end(_ct)
            xfer_dest = cast_dest

        params = comfy.memory_management.interpret_gathered_like(prefetch["cast_geometry"], xfer_dest)
        weight = params[0]
        bias = params[1]
        if prefetch["signature"] is not None:
            s._v_weight = weight
            s._v_bias = bias
            s._v_relayout = False
        s._v_signature = prefetch["signature"]

    def post_cast(s, param_key, x, dtype, resident, update_weight):
        lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
        fns = getattr(s, param_key + "_function", [])

        if x is None:
            return None

        orig = x

        def to_dequant(tensor, dtype):
            tensor = tensor.to(dtype=dtype)
            if isinstance(tensor, QuantizedTensor):
                tensor = tensor.dequantize()
            return tensor

        if (return_weights and orig.dtype != dtype) or len(fns) > 0:
            x = to_dequant(x, dtype)
        if not resident and lowvram_fn is not None:
            x = to_dequant(x, dtype if compute_dtype is None else compute_dtype)
            x = lowvram_fn(x)
            if (want_requant and len(fns) == 0 or update_weight):
                seed = comfy.utils.string_to_seed(s.seed_key)
                if isinstance(orig, QuantizedTensor):
                    y = orig.requantize_from_float(x, scale="recalculate", stochastic_rounding=seed)
                else:
                    y = comfy.float.stochastic_rounding(x, orig.dtype, seed=seed)
            if want_requant and len(fns) == 0:
                x = y
            if update_weight:
                orig.copy_(y)
        for f in fns:
            x = f(x)
        return x

    update_weight = prefetch["signature"] is not None
    weight = post_cast(s, "weight", weight, dtype, prefetch["resident"], update_weight)
    if bias is not None:
        bias = post_cast(s, "bias", bias, bias_dtype, prefetch["resident"], update_weight)

    if prefetch["signature"] is not None:
        prefetch["resident"] = True

    return (weight, bias) if return_weights else None


def _slotring_up_uncast_bias_weight(s, weight, bias, offload_stream):
    if offload_stream is None:
        return
    os, weight_a, bias_a = offload_stream
    device=None
    #FIXME: This is really bad RTTI
    if weight_a is not None and not isinstance(weight_a, torch.Tensor):
        comfy.slotring_guard.vbar_unpin_safe(s._v)
        device = weight_a
    if os is None:
        return
    if device is None:
        if weight_a is not None:
            device = weight_a.device
        else:
            if bias_a is None:
                return
            device = bias_a.device
    os.wait_stream(comfy.model_management.current_stream(device))


# ---- stable-address cache for small cast weights (COMFY_CAST_CACHE) ----
if slotring_config.env("COMFY_CAST_CACHE", "0") == "1":
    _cc_orig = cast_bias_weight
    _cc_store = {}

    def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None,
                         offloadable=False, compute_dtype=None, want_requant=False):
        key = (id(s), str(dtype), str(device), str(bias_dtype), bool(want_requant))
        hit = _cc_store.get(key)
        if hit is not None:
            return hit
        out = _cc_orig(s, input=input, dtype=dtype, device=device, bias_dtype=bias_dtype,
                       offloadable=offloadable, compute_dtype=compute_dtype,
                       want_requant=want_requant)
        try:
            w = out[0]
            if hasattr(w, "numel") and w.numel() <= 4194304:
                _cc_store[key] = out
        except Exception:
            pass
        return out


# ---- weight pointer probe inside the overlay (survives re-exec) ----
if slotring_config.env("COMFY_WPTR_OVL", "0") == "1":
    _wpo_orig = cast_bias_weight
    _wpo_n = [0]

    def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None,
                         offloadable=False, compute_dtype=None, want_requant=False):
        out = _wpo_orig(s, input=input, dtype=dtype, device=device, bias_dtype=bias_dtype,
                        offloadable=offloadable, compute_dtype=compute_dtype,
                        want_requant=want_requant)
        try:
            w = out[0]
            if _wpo_n[0] < 6000:
                _wpo_n[0] += 1
                __import__("logging").warning(
                    "[wptr3] n=%d shape=%s align=%d ccache=%d",
                    _wpo_n[0], tuple(w.shape), int(w.data_ptr()) % 65536,
                    len(globals().get("_cc_store", {})))
        except Exception:
            pass
        return out
