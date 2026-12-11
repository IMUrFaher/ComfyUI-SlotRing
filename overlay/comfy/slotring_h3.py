# -*- coding: utf-8 -*-
"""slotring_h3 —— H3 流式机器的单一实现。

这里住的是：分块注意力/MLP（_h3_mlp_chunked、_H3_ATTN_* 的子分块调度）、
hoisting（_hoist_*）、sage 辅助、_XHost、blk-trace/blk-prof、late-refiner 的
执行侧、GC/空闲释放（_maybe_gc/_free_vbar_once/_H3_EMPTY_EVERY）等 69 个符号。

规矩（新调用点必须遵守）：
1. 上游符号（MiniMaxH3Model/DiTBlock/MLP/Attention/RefinerBlock、_mod_row、
   patchify/unpatchify…）留在 comfy.ldm.minimax.model——本模块引用它们一律
   走函数内 `import comfy.ldm.minimax.model as _h3m` 属性式访问（顶层互
   import 会成环：minimax 顶部 re-export 本模块）。
2. 留居旋钮（_H3_MLP_CHUNK/_H3_MLP_BUDGET/_H3_ATTN_STREAM）住在 minimax：
   /slotring/tune 运行期写 minimax 模块属性，本模块读取走 `_h3m.`；禁止
   from-import（会拿到旧值）。
3. set_late_refiner/_LATE_REFINER_CTX 留在 minimax（重绑定名被类体读）。
4. 环境变量读取一律 comfy.slotring_config.env。
"""

import contextlib
import logging
import time
import threading
import torch
import comfy.ops
import comfy.model_management
import comfy.slotring_config as slotring_config
_LATE_REFINER_LOG = logging.getLogger("minimax_h3.late_refiner")


_H3_ATTN_CHUNK = max(0, int(slotring_config.env("COMFY_H3_ATTN_CHUNK", "8192") or "0"))
_H3_ATTN_QB = max(0, int(slotring_config.env("COMFY_H3_ATTN_QB", "16384") or "0"))
_H3_ATTN_SUB = max(1024, int(slotring_config.env("COMFY_H3_ATTN_SUB", "2048") or "0"))
_H3_ATTN_Q_HOST = int(slotring_config.env("COMFY_H3_ATTN_Q_HOST", "0") or "0")
_H3_X_HOST = int(slotring_config.env("COMFY_H3_X_HOST", "0") or "0")
_H3_ATTN_DEBUG = slotring_config.env("COMFY_H3_ATTN_DEBUG", "1") == "1"
_H3_V_HOLD = slotring_config.env("COMFY_H3_V_HOLD", "1") == "1"
# 稠密 kitchen INT8 链是否走分块产流（`Attention.forward_stream`）。
# 只影响“链到 kitchen int8 / sage”这一种后端；稀疏 Spark、sol_attn、pytorch
# 仍然走 stock。`COMFY_H3_ATTN_STREAM=0` 会连 MLP 分块一起关掉，本开关只关
# 注意力这一段。默认 0：不改输出（与改动前逐位一致）；显式设 1 才启用。
_H3_ATTN_STREAM_DENSE = slotring_config.env("COMFY_H3_ATTN_STREAM_DENSE", "0") == "1"

_SAGE_SIGNS = (0x1035997B, 0x8087F5EE, 0xEE2E4E1A, 0x71132418)
_SAGE_SIGN_T = None
_SAGE_ROT = 0.1767766952966369
_SAGE_CTA_K = 64
_SAGE_KEY_GROUP = 16
_SAGE_ST = {"q": 0, "k": 0, "v": 0, "attn": 0, "calls": 0}

_SAGE_K = {"mod": None, "tried": False}


def _sage_kernel():
    if not _SAGE_K["tried"]:
        _SAGE_K["tried"] = True
        try:
            import importlib.util as _ilu
            import os as _os
            _cands = []
            # 本文件在 <节点>/overlay/comfy/slotring_h3.py ⇒ 上跳 3 级到节点目录。
            # 注意 comfy 是 namespace package（comfy.__file__ 为 None），不能用它定位。
            _here = _os.path.abspath(__file__)
            _d = _here
            for _lvl in range(1, 6):
                _d = _os.path.dirname(_d)
                _cand = _os.path.join(_d, "sage_quant_kernel.py")
                if _cand not in _cands:
                    _cands.append(_cand)
            _m = None
            for _p in _cands:
                if not _os.path.isfile(_p):
                    continue
                try:
                    _spec = _ilu.spec_from_file_location("_sage_quant_kernel", _p)
                    _m = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_m)
                    logging.warning("[h3-sage] fused quantiser kernel loaded from %s", _p)
                    break
                except Exception as _ie:
                    logging.warning("[h3-sage] load failed at %s: %r", _p, _ie)
                    _m = None
            _SAGE_K["mod"] = _m
        except Exception as _e:
            logging.warning("[h3-sage] fused kernel unavailable (%r), using python quantiser", _e)
            _SAGE_K["mod"] = None
    return _SAGE_K["mod"]


def _sage_sign_table(device):
    global _SAGE_SIGN_T
    if _SAGE_SIGN_T is None:
        rows = []
        for lane in range(32):
            bits = _SAGE_SIGNS[lane // 8]
            rows.append([((bits >> (4 * (lane % 8) + c)) & 1) ^ 1 for c in range(4)])
        _SAGE_SIGN_T = torch.tensor(rows, dtype=torch.bool)
    return _SAGE_SIGN_T.to(device)


def _sage_convrot(x):
    """Signed H128 over the last dim; bit-identical to the HIP quantiser's convrot128."""
    v = x.view(*x.shape[:-1], 32, 4)
    v = torch.where(_sage_sign_table(v.device), -v, v)
    a0 = v[..., 0] + v[..., 1]
    a1 = v[..., 0] - v[..., 1]
    a2 = v[..., 2] + v[..., 3]
    a3 = v[..., 2] - v[..., 3]
    v = torch.stack([(a0 + a2) * 0.5, (a1 + a3) * 0.5,
                     (a0 - a2) * 0.5, (a1 - a3) * 0.5], dim=-1)
    shape = v.shape[:-2]
    for bit in (1, 2, 4, 8, 16):
        v = v.reshape(*shape, 32 // (2 * bit), 2, bit, 4)
        lo, hi = v[..., 0, :, :], v[..., 1, :, :]
        v = torch.stack([lo + hi, lo - hi], dim=-3).reshape(*shape, 32, 4)
    return v.reshape(*x.shape[:-1], 128) * _SAGE_ROT


def _sage_pack_q(qc, out8, outs, off, nb=False):
    """qc [n, H, 128] normed+roped -> q_int8 [s, H, 128] and per-row scale [s, H]."""
    n = int(qc.shape[0])
    _k = _sage_kernel()
    if _k is not None:
        try:
            _q8, _qs = _k.quant_q(qc)
            out8[off:off + n].copy_(_q8, non_blocking=nb)
            outs[off:off + n].copy_(_qs, non_blocking=nb)
            return
        except Exception as _e:
            logging.warning("[h3-sage] q kernel failed (%r), falling back", _e)
    r = _sage_convrot(qc.float())
    s = r.abs().amax(dim=-1) / 127.0 + 1e-7
    out8[off:off + n].copy_(torch.round(r / s[..., None]).clamp_(-128, 127).to(torch.int8),
                            non_blocking=nb)
    outs[off:off + n].copy_(s, non_blocking=nb)


def _sage_pack_k(kc, out8, outs, off):
    """kc [n, H, 128] normed+roped -> k_int8 [1, H, s, 128], scale [1, H, pad/16]."""
    n = int(kc.shape[0])
    H, D = int(kc.shape[1]), int(kc.shape[2])
    _k = _sage_kernel()
    if _k is not None and (off % _SAGE_KEY_GROUP) == 0:
        try:
            _k.pack_k(kc.contiguous(), out8, outs, off)
            return
        except Exception as _e:
            logging.warning("[h3-sage] k kernel failed (%r), falling back", _e)
    r = _sage_convrot(kc.float())
    g = n // _SAGE_KEY_GROUP
    g0 = off // _SAGE_KEY_GROUP
    if g:
        head = r[:g * _SAGE_KEY_GROUP].reshape(g, _SAGE_KEY_GROUP, H, D)
        s = head.abs().amax(dim=(1, 3)) / 127.0 + 1e-7
        k8 = torch.round(head / s[:, None, :, None]).clamp_(-128, 127).to(torch.int8)
        out8[0, :, off:off + g * _SAGE_KEY_GROUP].copy_(
            k8.reshape(g * _SAGE_KEY_GROUP, H, D).permute(1, 0, 2))
        outs[0, :, g0:g0 + g].copy_(s.t())
    tail = n - g * _SAGE_KEY_GROUP
    if tail:
        t = r[g * _SAGE_KEY_GROUP:]
        s = t.abs().amax(dim=(0, 2)) / 127.0 + 1e-7
        t8 = torch.round(t / s[None, :, None]).clamp_(-128, 127).to(torch.int8)
        out8[0, :, off + g * _SAGE_KEY_GROUP:off + n].copy_(t8.permute(1, 0, 2))
        outs[0, :, g0 + g].copy_(s)


def _sage_pack_v(vc, out_v, off, vscale):
    """vc [n, H, 128] -> packed V^T [H*D, padded_N] at columns [off, off+n)."""
    n = int(vc.shape[0])
    vt = torch.round(vc.float() / vscale[None]).clamp_(-128, 127).to(torch.int8)
    out_v[:, :, off:off + n].copy_(vt.permute(1, 2, 0))


def _mod_row_slice(row, a, lo, hi):
    """按 chunk 与段 [a, b) 的交集裁剪每 token 调制行索引。

    标量行（整段同一调制行）原样返回；`row` 是张量时返回与 `seg` 等长的切片。
    mask 让视频/音频段使用逐 token 的调制行，不切片就会与分块长度广播失败。
    """
    if torch.is_tensor(row) and row.dim() > 0:
        return row[lo - a:hi - a]
    return row


def _mod_scale_shift_range(h, off, shift, scale, segments):
    import comfy.ldm.minimax.model as _h3m
    n = int(h.shape[0])
    for a, b, row in segments:
        lo, hi = max(a, off), min(b, off + n)
        if lo >= hi:
            continue
        row = _mod_row_slice(row, a, lo, hi)
        seg = h[lo - off:hi - off]
        seg.mul_(1.0 + _h3m._mod_row(scale, row, h.dtype)).add_(_h3m._mod_row(shift, row, h.dtype))
    return h


def _mod_gate_local(xc, off, gate, other, segments):
    """Like _mod_gate_range but `xc` holds only the chunk starting at `off`."""
    import comfy.ldm.minimax.model as _h3m
    n = int(other.shape[0])
    for a, b, row in segments:
        lo, hi = max(a, off), min(b, off + n)
        if lo >= hi:
            continue
        row = _mod_row_slice(row, a, lo, hi)
        xc[lo - off:hi - off].addcmul_(other[lo - off:hi - off], _h3m._mod_row(gate, row, xc.dtype))


class _XHost:
    """Residual stream parked in pinned host memory, streamed back per chunk."""

    def __init__(self, x):
        self.dev = x.device
        self.dtype = x.dtype
        self.s = int(x.shape[0])
        self.width = int(x.shape[1])
        self.host = torch.empty((self.s, self.width), dtype=self.dtype, pin_memory=True)
        self.host.copy_(x, non_blocking=False)
        x.set_(torch.empty(0, dtype=self.dtype, device=self.dev))
        if _H3_ATTN_DEBUG:
            logging.info("[h3-xhost] parked s=%d width=%d %.2fGiB", self.s, self.width,
                         self.s * self.width * self.dtype.itemsize / (1 << 30))

    def get(self, i, n):
        xc = torch.empty((n, self.width), dtype=self.dtype, device=self.dev)
        xc.copy_(self.host[i:i + n], non_blocking=False)
        return xc

    def put(self, i, val):
        self.host[i:i + int(val.shape[0])].copy_(val, non_blocking=False)

    def to_device(self):
        out = torch.empty((self.s, self.width), dtype=self.dtype, device=self.dev)
        out.copy_(self.host, non_blocking=False)
        return out


def _mod_gate_range(x, off, gate, other, segments):
    import comfy.ldm.minimax.model as _h3m
    n = int(other.shape[0])
    for a, b, row in segments:
        lo, hi = max(a, off), min(b, off + n)
        if lo >= hi:
            continue
        row = _mod_row_slice(row, a, lo, hi)
        x[lo:hi].addcmul_(other[lo - off:hi - off], _h3m._mod_row(gate, row, x.dtype))


def _h3_dump_large_tensors(tag=""):
    """One-shot: unique CUDA storages alive right now, split by vbar residency."""
    import gc
    seen = {}
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, torch.Tensor) or not obj.is_cuda:
                continue
            st = obj.untyped_storage()
            ptr = st.data_ptr()
            if ptr in seen:
                continue
            seen[ptr] = (tuple(obj.shape), str(obj.dtype), st.nbytes(), obj)
        except Exception:
            continue
    vb = []
    try:
        import comfy.model_management as _mm
        for lm in _mm.current_loaded_models:
            v = getattr(lm.model, "_vbar_get", None)
            v = v() if v is not None else None
            if v is not None:
                vb.append((int(v.base_addr), int(v.base_addr) + int(v.max_size)))
    except Exception:
        pass

    def in_vbar(ptr):
        return any(lo <= ptr < hi for lo, hi in vb)

    tot = sum(v[2] for v in seen.values())
    vt = sum(v[2] for p, v in seen.items() if in_vbar(p))
    logging.info("[h3-mem] %s unique cuda storages=%d total=%.2fGiB vbar=%.2fGiB other=%.2fGiB "
                 "alloc=%.2fGiB reserved=%.2fGiB", tag, len(seen), tot / (1 << 30),
                 vt / (1 << 30), (tot - vt) / (1 << 30),
                 torch.cuda.memory_allocated() / (1 << 30),
                 torch.cuda.memory_reserved() / (1 << 30))
    for ptr, (shape, dt, b, obj) in sorted(seen.items(), key=lambda kv: -kv[1][2])[:14]:
        logging.info("[h3-mem]   %-40s %-12s %7.3fGiB %s", str(shape), dt, b / (1 << 30),
                     "vbar" if in_vbar(ptr) else "torch")
    try:
        import gc as _gc
        for ptr, (shape, dt, b, obj) in sorted(seen.items(), key=lambda kv: -kv[1][2])[:6]:
            if in_vbar(ptr):
                continue
            logging.info("[h3-mem]   owner %s %s", str(shape), dt)
            level = [obj]
            for depth in range(7):
                nxt = []
                desc = []
                for o in level[:4]:
                    for r in _gc.get_referrers(o)[:8]:
                        tn = type(r).__name__
                        extra = ""
                        if isinstance(r, dict):
                            extra = "keys=" + ",".join([str(k) for k in list(r.keys())[:6]])
                        elif isinstance(r, (list, tuple)):
                            extra = "len=%d types=%s" % (
                                len(r), ",".join(sorted({type(x).__name__ for x in r[:12]})))
                        else:
                            extra = " " + type(r).__name__
                            for attr in ("__name__", "model_type", "load_device", "clip", "clip_name"):
                                try:
                                    if hasattr(r, attr):
                                        extra += " %s=%s" % (attr, getattr(r, attr))
                                except Exception:
                                    pass
                        desc.append("%s(%s)" % (tn, extra))
                        nxt.append(r)
                logging.info("[h3-mem]     lvl%d %s", depth, desc[:8])
                level = nxt
                if not level:
                    break
    except Exception as _e:
        logging.info("[h3-mem] owner walk failed %r", _e)
    try:
        import comfy_aimdo.model_vbar as _mv
        logging.info("[h3-mem] aimdo resident=%.2fGiB",
                     _mv.vbars_analyze(0) / (1 << 30))
    except Exception as exc:
        logging.info("[h3-mem] aimdo analyze failed %r", exc)


_H3_MLP_HOST = slotring_config.env("COMFY_H3_MLP_HOST", "0") == "1"
_H3_MLP_PIN = slotring_config.env("COMFY_H3_MLP_PIN", "0") == "1"
_H3_MLP_DEBUG = slotring_config.env("COMFY_H3_MLP_DEBUG", "0") == "1"
_H3_QKV_CHUNK = max(0, int(slotring_config.env("COMFY_H3_QKV_CHUNK", "0") or "0"))
_H3_MLP_SLOTS = {}
_H3_MLP_SLOTS_LOCK = threading.Lock()
_H3_MLP_CALLS = 0

# 分块产流跟着环走：环开着（显存受限）就分块，没环就走密集快路。
_H3_STREAM_FOLLOW_RING = slotring_config.env("COMFY_H3_STREAM_FOLLOW_RING", "0") == "1"
_H3_EMPTY_EVERY = max(0, int(slotring_config.env("COMFY_H3_EMPTY_EVERY", "0") or "0"))
_H3_GC_FREE_GB = float(slotring_config.env("COMFY_H3_GC_FREE_GB", "6") or 0)
_H3_GC = {"hit": 0}


def _maybe_gc(device):
    """块内绝不触发整卡 empty_cache：大池上它是秒级 CPU 停顿，GPU 断粮。
    分配器段归还是启动侧 expandable_segments 的职责，不在采样热路径做。"""
    return


def _free_vbar_once():
    """Drop the aimdo vbar cast pages once sampling starts.

    The ring stages weights in its own buffer, so the vbar's pages are dead
    after the first free the resident count is 0 and the call is a no-op, but
    a model that is re-prepared mid-process gets its pages dropped again
    """
    if slotring_config.env("COMFY_RING_VBAR_FREE", "1") != "1":
        return
    try:
        import comfy.model_management as _mm
        import comfy_aimdo.model_vbar as _mv
        # 里的其他模型（AudioVAE/VideoVAE）是「保留给后续阶段」的（日志
        # 保留他阶段=1.69GB），它们的 vbar 页正是本 prompt 解码要用的；拆掉后
        # 第二任务的 AudioVAE 解码 hipErrorLaunchFailure / 原生 0xC0000005
        # 留下来的唯一作用面就是这些被保留的模型——纯误伤。
        try:
            import comfy.instr_log as _il
            if _il.ring_active():
                return
        except Exception:
            pass
        for _lm in _mm.current_loaded_models:
            # 环模型的 vbar 就是环槽本身：free_memory(∞) 会把槽页一起 unmap，
            # 环随后 fault/unmap 同一 VA ⇒ ROCclr RemoveMemObj 断言（0xC0000409）。
            if comfy.slotring_guard.ring_managed(_lm.model):
                continue
            _get = getattr(_lm.model, "_vbar_get", None)
            _v = _get() if _get is not None else None
            if _v is not None:
                _n = _v.free_memory(1 << 62)
                if _n > 0:
                    logging.info("[h3-mem] vbar free %.2fGiB, resident now %.2fGiB",
                                 _n / (1 << 30), _mv.vbars_analyze(0) / (1 << 30))
    except Exception as _exc:
        logging.warning("[h3-mem] vbar free failed %r", _exc)
_H3_BLK_N = [0]
_PH = {"qk": 0.0, "v": 0.0, "attn": 0.0, "atk": 0.0, "mlp": 0.0, "n": 0}
# 相位计时是【侵入式仪表】：_ph() 对整卡 synchronize，而它在每个分块的
# rope/attention 前后各调一次 ⇒ 把流式注意力切成一小段一小段串行执行，
# 环的搬运/计算重叠同时被毁。默认必须关；要量相位时再显式设 1。
_PH_ON = slotring_config.env("COMFY_H3_PHASE", "0") == "1"


def _ph():
    if not _PH_ON:
        return None
    try:
        torch.cuda.synchronize()
    except Exception:
        return None
    return time.perf_counter()


def _stream_enabled():
    import comfy.ldm.minimax.model as _h3m
    if _h3m._H3_ATTN_STREAM:
        return True
    if _H3_STREAM_FOLLOW_RING:
        try:
            try:
                import comfy.slotring_core as _core
                return bool(getattr(_core, "RING_ON", False))
            except Exception:
                import comfy.model_prefetch as _mp
                return bool(getattr(_mp, "RING_ON", False))
        except Exception:
            return False
    return False


def _attn_override_present(transformer_options):
    """True when an optimized_attention_override is installed (either a
    ModelAttentionBackend dense backend or a sparse wrapper such as Spark)."""
    try:
        return (transformer_options or {}).get("optimized_attention_override") is not None
    except Exception:
        return False


def _spark_patch_of(ov, _depth=0):
    """The SparkPatch carried by a Spark override closure, else None."""
    if ov is None or _depth > 3:
        return None
    try:
        for cell in getattr(ov, "__closure__", None) or ():
            try:
                v = cell.cell_contents
            except Exception:
                continue
            if all(hasattr(v, a) for a in ("sigma_start", "sigma_end", "min_tokens", "density")):
                return v
            if callable(v) and getattr(v, "sigma_start", None) is None:
                p = _spark_patch_of(v, _depth + 1)
                if p is not None:
                    return p
    except Exception:
        pass
    return None


def _attn_fn_kind(fn, _depth=0):
    """Which dense backend a chained override resolves to: 'sage'/'pytorch'/'other'.

    ModelAttentionBackend stores `def optimized_attention_override(_, *a, **k):
    return <backend>(*a, **k)` in transformer_options, so the backend identity
    lives in that closure's cell.
    """
    if fn is None or _depth > 3:
        return "other"
    name = (getattr(fn, "__name__", "") or getattr(fn, "__qualname__", "") or "").lower()
    if "kitchen" in name or "int8" in name:
        return "sage"
    if "pytorch" in name or name == "attention_basic":
        return "pytorch"
    if _depth == 0 or name == "optimized_attention_override":
        try:
            for cell in getattr(fn, "__closure__", None) or ():
                try:
                    v = cell.cell_contents
                except Exception:
                    continue
                if callable(v):
                    k = _attn_fn_kind(v, _depth + 1)
                    if k != "other":
                        return k
        except Exception:
            pass
    return "other"


def _stream_attention_plan(transformer_options, A, s=None):
    """Which attention route to use for the chained backend.

    `stream_sage` runs the chunked INT8 producer (`Attention.forward_stream`):
    per-chunk qkv GEMM, persistent INT8 K/V carriers, per-query-block
    `hip.sage_int8_attend`. It removes the full bf16 qkv, the full int8 copy
    and the full attention-output buffers.

    When a Spark override is active on a sparse step/block, returns `"stock"`
    so `_override_attention_bthd` drives Spark (using the fused chunked producer when
    enabled). On Spark's dense steps/blocks (warmup / `dense_blocks`), falls
    through to the underlying dense backend so dense steps can also use
    `stream_sage`.
    """
    to = transformer_options or {}
    blk0 = int(to.get("block_index", 0) or 0) == 0
    ov = to.get("optimized_attention_override")
    check_default_backend = False
    if ov is not None:
        spark = _spark_patch_of(ov) is not None
        if spark:
            if s is None or _spark_sparse_wanted(ov, to, int(s)):
                if _H3_ATTN_DEBUG and blk0:
                    logging.info("[h3-adapt] chained=spark(sparse) -> spark override path")
                return "stock"
            # Dense step/block under Spark: inspect the wrapped backend (`previous`)
            # or fall back to ComfyUI's default attention backend.
            kind = _attn_fn_kind(ov)
            if kind == "other":
                check_default_backend = True
            elif kind != "sage":
                if _H3_ATTN_DEBUG and blk0:
                    logging.info("[h3-adapt] chained=spark(dense:%s) -> stock call", kind)
                return "stock"
        else:
            kind = _attn_fn_kind(ov)
            if kind != "sage":
                if _H3_ATTN_DEBUG and blk0:
                    logging.info("[h3-adapt] chained=%s -> stock call", kind)
                return "stock"
    else:
        check_default_backend = True
    if check_default_backend:
        attn_mod = getattr(A, "comfy_attention", None)
        method = getattr(attn_mod, "method", None)
        fn = getattr(attn_mod, "function", None)
        if method != "comfy_kitchen_int8" and _attn_fn_kind(fn) != "sage":
            import comfy.ldm.modules.attention as _am
            if _attn_fn_kind(_am.optimized_attention) != "sage":
                if _H3_ATTN_DEBUG and blk0:
                    logging.info("[h3-adapt] preferred=%r -> stock call", method)
                return "stock"
    if not _H3_ATTN_STREAM_DENSE:
        return "stock"
    if _H3_ATTN_DEBUG and blk0:
        logging.info("[h3-adapt] dense int8 -> stream_sage (chunked QKV, INT8 K/V carriers)")
    return "stream_sage"


# ---------------------------------------------------------------------------
# 激活削减策略：唯一入口
# ---------------------------------------------------------------------------
# 能减少“激活驻留”的旋钮分散在 minimax 与 h3 两个模块（有些是 from-import 的
# 副本），并且有两条 MLP 分块路径、一条注意力产流路径。节点与 /slotring/tune
# 都只调这里，避免再出现“改了 minimax 的副本、h3 读的是旧值”这类分裂。
#
# 级别（峰值从高到低）：
#   env  : 不改任何模块全局（环境变量/导入默认值说了算）
#   off  : 纯上游：MLP 密集、注意力 stock
#   mlp  : 流式块分支 + MLP 分块 + 注意力 stock（逐位一致；当前默认等价物）
#   attn : + 稠密 int8 注意力走分块产流
#   max  : + V 不常驻 bf16、Q/X 走宿主（V_HOLD=0）
#
# _H3_QKV_CHUNK 也纳入管理（显式级别统一置 0，保证 off=纯上游），但它不是
# 激活削减：整宽 q/k/v + 分块临时，峰值不降，是大分配/碎片绕行。
# 不在这里管理的释放类：COMFY_H3_EMPTY_CACHE / _EMPTY_EVERY / _TRIM_STEP /
# _GC_FREE_GB（分配器/vbar 归还，不减少活跃张量）。
_ACT_LEVELS = {
    "off": dict(mlp_chunk=0, mlp_budget_gb=0.0, attn_stream=False, attn_stream_dense=False,
                attn_chunk=8192, attn_qb=16384, attn_sub=2048, qkv_chunk=0, follow_ring=False,
                v_hold=True, q_host=0, x_host=0),
    "mlp": dict(mlp_chunk=8192, mlp_budget_gb=1.5, attn_stream=True, attn_stream_dense=False,
                attn_chunk=8192, attn_qb=16384, attn_sub=2048, qkv_chunk=0, follow_ring=False,
                v_hold=True, q_host=0, x_host=0),
    "attn": dict(mlp_chunk=8192, mlp_budget_gb=1.5, attn_stream=True, attn_stream_dense=True,
                 attn_chunk=8192, attn_qb=16384, attn_sub=2048, qkv_chunk=0, follow_ring=False,
                 v_hold=True, q_host=0, x_host=0),
    "max": dict(mlp_chunk=8192, mlp_budget_gb=1.5, attn_stream=True, attn_stream_dense=True,
                attn_chunk=8192, attn_qb=16384, attn_sub=2048, qkv_chunk=0, follow_ring=False,
                v_hold=False, q_host=1, x_host=1),
}
_ACT_STATE = {"level": "env", "cfg": {}}
_ACT_NAMES = ("_H3_MLP_CHUNK", "_H3_MLP_BUDGET", "_H3_ATTN_STREAM", "_H3_ATTN_STREAM_DENSE",
              "_H3_ATTN_CHUNK", "_H3_ATTN_QB", "_H3_ATTN_SUB", "_H3_QKV_CHUNK", "_H3_STREAM_FOLLOW_RING",
              "_H3_ATTN_Q_HOST", "_H3_V_HOLD", "_H3_X_HOST")


def _act_env_cfg(model_mod):
    budget = float(getattr(model_mod, "_H3_MLP_BUDGET", 1.5 * (1 << 30)))
    return dict(
        mlp_chunk=int(getattr(model_mod, "_H3_MLP_CHUNK", 8192)),
        mlp_budget_gb=budget / (1 << 30),
        attn_stream=bool(getattr(model_mod, "_H3_ATTN_STREAM", True)),
        attn_stream_dense=bool(globals().get("_H3_ATTN_STREAM_DENSE", False)),
        attn_chunk=int(getattr(model_mod, "_H3_ATTN_CHUNK", 8192)),
        attn_qb=int(getattr(model_mod, "_H3_ATTN_QB", 16384)),
        attn_sub=int(getattr(model_mod, "_H3_ATTN_SUB", 2048)),
        qkv_chunk=int(getattr(model_mod, "_H3_QKV_CHUNK", 0)),
        follow_ring=bool(globals().get("_H3_STREAM_FOLLOW_RING", False)),
        v_hold=bool(getattr(model_mod, "_H3_V_HOLD", True)),
        q_host=int(getattr(model_mod, "_H3_ATTN_Q_HOST", 0)),
        x_host=int(getattr(model_mod, "_H3_X_HOST", 0)),
    )


def apply_activation_policy(level="env", **overrides):
    """Set every H3 activation-reduction knob from one place.

    level: "env" (leave module globals alone), "off", "mlp", "attn", "max".
    overrides: mlp_chunk, mlp_budget_gb, attn_stream, attn_stream_dense,
               attn_chunk, attn_qb, attn_sub, v_hold, q_host, x_host.
    Returns activation_snapshot().
    """
    import comfy.ldm.minimax.model as _m
    if level == "env" and not overrides:
        _ACT_STATE.update(level=level, cfg=_act_env_cfg(_m))
        return activation_snapshot()
    if level == "env":
        cfg = _act_env_cfg(_m)
    elif level in _ACT_LEVELS:
        cfg = dict(_ACT_LEVELS[level])
    else:
        raise ValueError("unknown activation level %r; choose from %s" %
                         (level, ",".join(("env",) + tuple(_ACT_LEVELS))))
    for k, v in overrides.items():
        if v is None:
            continue
        if k not in cfg:
            raise ValueError("unknown activation knob %r" % (k,))
        cfg[k] = v
    values = {
        "_H3_MLP_CHUNK": max(0, int(cfg["mlp_chunk"])),
        "_H3_MLP_BUDGET": float(cfg["mlp_budget_gb"]) * (1 << 30),
        "_H3_ATTN_STREAM": bool(cfg["attn_stream"]),
        "_H3_ATTN_STREAM_DENSE": bool(cfg["attn_stream_dense"]),
        "_H3_ATTN_CHUNK": max(0, int(cfg["attn_chunk"])),
        "_H3_ATTN_QB": max(0, int(cfg["attn_qb"])),
        "_H3_ATTN_SUB": max(1024, int(cfg["attn_sub"])),
        "_H3_QKV_CHUNK": max(0, int(cfg["qkv_chunk"])),
        "_H3_STREAM_FOLLOW_RING": bool(cfg["follow_ring"]),
        "_H3_ATTN_Q_HOST": max(0, int(cfg["q_host"])),
        "_H3_V_HOLD": bool(cfg["v_hold"]),
        "_H3_X_HOST": max(0, int(cfg["x_host"])),
    }
    # minimax 里的 from-import 副本（MLP / _forward_stream_inner 读）与 h3 自己
    # 的全局（_stream_attention_plan 读）必须同时写，否则两边看到不同值。
    for name, value in values.items():
        setattr(_m, name, value)
        globals()[name] = value
    _ACT_STATE.update(level=level, cfg=cfg)
    logging.info("[h3-act] level=%s mlp_chunk=%d mlp_budget=%.2fGB attn_stream=%s "
                 "attn_dense=%s v_hold=%s q_host=%d x_host=%d attn_chunk=%d qb=%d sub=%d",
                 level, values["_H3_MLP_CHUNK"], values["_H3_MLP_BUDGET"] / (1 << 30),
                 values["_H3_ATTN_STREAM"], values["_H3_ATTN_STREAM_DENSE"],
                 values["_H3_V_HOLD"], values["_H3_ATTN_Q_HOST"], values["_H3_X_HOST"],
                 values["_H3_ATTN_CHUNK"], values["_H3_ATTN_QB"], values["_H3_ATTN_SUB"])
    return activation_snapshot()


def activation_snapshot():
    """Effective values, read back from the modules that consume them."""
    import comfy.ldm.minimax.model as _m
    eff = {}
    for n in _ACT_NAMES:
        v = getattr(_m, n, globals().get(n))
        if n == "_H3_MLP_BUDGET" and v is not None:
            eff["_H3_MLP_BUDGET_GB"] = round(float(v) / (1 << 30), 3)
        else:
            eff[n] = v
    return {"level": _ACT_STATE["level"], "cfg": dict(_ACT_STATE["cfg"]), "effective": eff}


_SIGMA_CACHE = {"ref": None, "v": float("nan")}


def _sigma_float(sigmas):
    """当前步的 sigma（GPU 标量，samplers.py 每步换一个张量对象）。

    float(sigmas[0]) 是一次 D2H 同步；这个判断每个注意力分段都会跑 ⇒ 不缓存
    就等于每段把设备排空一次（与 COMFY_H3_PHASE 的 _ph 同病）。同一个张量
    对象在一步内不会变，按对象身份缓存 ⇒ 一步只做一次 D2H。
    读失败返回 None（调用方按原异常语义走 False 分支）。"""
    if _SIGMA_CACHE["ref"] is sigmas:
        return _SIGMA_CACHE["v"]
    try:
        v = float(sigmas[0])
    except Exception:
        return None
    _SIGMA_CACHE["ref"] = sigmas
    _SIGMA_CACHE["v"] = v
    return v


def _alloc_census(top=8, tag="h3-spark"):
    """按分配点聚合当前活跃块，点名"峰值时到底是谁在占"。只在块 0 调一次。"""
    try:
        agg = {}
        for seg in torch.cuda.memory_snapshot():
            for b in seg.get("blocks", []):
                if b.get("state") != "active_allocated":
                    continue
                sz = b.get("size") or 0
                if not sz:
                    continue
                fr = (b.get("frames") or [{}])[0]
                k = "%s:%s" % ((fr.get("filename") or "?").replace("\\", "/").rsplit("/", 1)[-1],
                               fr.get("line") or "?")
                e = agg.setdefault(k, [0, 0])
                e[0] += sz
                e[1] += 1
        rows = sorted(agg.items(), key=lambda kv: -kv[1][0])[:top]
        logging.info("[%s] 峰值分配点: %s", tag,
                     " | ".join("%s %.2fGB×%d" % (k, v[0] / (1 << 30), v[1]) for k, v in rows))
    except Exception as exc:
        logging.warning("[%s] 分配点普查失败: %r", tag, exc)


def _spark_sparse_wanted(ov, transformer_options, tokens):
    """Replicate SparkPatch.dense_reason from the override's own closure.

    Spark decides per call whether to run block-sparse or defer to the wrapped
    dense function. Only the sparse branch can take (1,s,H,D) directly (zero
    copies); the dense branch needs the stock BHSD layout. Unknown overrides
    return False so the caller stays on the stock path.
    """
    try:
        patch = None
        for cell in getattr(ov, "__closure__", None) or ():
            try:
                v = cell.cell_contents
            except Exception:
                continue
            if all(hasattr(v, a) for a in ("sigma_start", "sigma_end", "min_tokens", "density")):
                patch = v
                break
        if patch is None:
            return False
        sigmas = (transformer_options or {}).get("sigmas")
        if sigmas is not None:
            sigma = _sigma_float(sigmas)
            if sigma is None:
                return False
            _want = not (sigma > float(patch.sigma_start) + 1e-6
                         or sigma < float(patch.sigma_end) - 1e-6)
            if int((transformer_options or {}).get("block_index", 0) or 0) == 0:
                logging.info("[h3-spark] sigma=%.4f window=[%.4f,%.4f] tokens=%d sparse=%s",
                             sigma, float(patch.sigma_end), float(patch.sigma_start),
                             int(tokens), _want)
            if not _want:
                return False
        if int(tokens) < int(patch.min_tokens):
            return False
        bi = (transformer_options or {}).get("block_index")
        dense_blocks = getattr(patch, "dense_blocks", None)
        if dense_blocks and bi is not None and bi in dense_blocks:
            return False
        return True
    except Exception:
        return False


def _override_attention_bthd(A, s, prep, rope_freqs, transformer_options,
                             x=None, gate=None, segments=None):
    """Run Spark override without redundant layout copies or full out_proj output.

    When SparkPatch exposes a chunked producer (`int8_summary` or `prev_stats`),
    streams 64-aligned QKV chunks straight into Spark's HIP workspace so full
    bf16 Q/K/V are never allocated. Otherwise falls back to legacy BTHD Q/K/V
    and drops Q/K/V before `out_proj`.

    When `(x, gate, segments)` are supplied, runs `out_proj` in chunks and
    accumulates directly into `x` in place, returning `x`.
    """
    to = transformer_options or {}
    ov = to.get("optimized_attention_override")
    if ov is None:
        return None
    s = int(s)
    want = _spark_sparse_wanted(ov, to, s)
    spark_patch = _spark_patch_of(ov)
    chunk_mode = (spark_patch.effective_chunked_mode()
                  if (spark_patch is not None and hasattr(spark_patch, "effective_chunked_mode"))
                  else "off")
    if _H3_ATTN_DEBUG and int(to.get("block_index", 0) or 0) == 0:
        _sig = to.get("sigmas")
        try:
            _sv = float(_sig[0]) if _sig is not None else float("nan")
        except Exception:
            _sv = float("nan")
        logging.info("[h3-spark] block0 sigma=%.5f sparse=%s chunked=%s", _sv, want, chunk_mode)
    if not want:
        return None
    H, D = int(A.heads), int(A.head_dim)
    if D != 128:
        return None
    inner = H * D
    _h0 = prep(0, 1)
    dev, dt = _h0.device, _h0.dtype
    C = max(2048, ((_H3_ATTN_CHUNK or 8192) // 64) * 64)
    qw = comfy.model_management.cast_to(A.q_norm.weight, device=dev)
    kw = comfy.model_management.cast_to(A.k_norm.weight, device=dev)

    _a0 = torch.cuda.memory_allocated() if _H3_ATTN_DEBUG else None
    out = None
    if (chunk_mode != "off" and not comfy.model_management.in_training
            and rope_freqs is not None and hasattr(spark_patch, "run_chunked")):
        _tq0 = _ph()
        with _prepared(A.qkv_proj, _h0) as (wq, bq):
            def _qkv_chunks():
                for i in range(0, s, C):
                    n = min(C, s - i)
                    hin = prep(i, n)
                    if _HOIST_STATE["attn"] == 2:
                        qkv_c = A.qkv_proj(hin)
                    else:
                        qkv_c = _hoist_linear(A.qkv_proj, hin, wq, bq)
                        if _HOIST_STATE["attn"] == 0 and i == 0:
                            _hoist_check("attn", qkv_c, A.qkv_proj(hin))
                    yield qkv_c

            out = spark_patch.run_chunked(
                _qkv_chunks, s, H, rope_freqs, (qw, kw),
                float(A.q_norm.eps), None, to,
            )
        _tq1 = _ph()
        if _tq0 is not None and _tq1 is not None:
            _PH["v"] += _tq1 - _tq0
            _PH["n"] += 1
            logging.info("[h3-phase] call=%d spark_chunked(%s)=%.3fs",
                         _PH["n"], chunk_mode, _PH["v"])

    if out is None:
        qb = torch.empty((s, inner), dtype=dt, device=dev)
        kb = torch.empty((s, inner), dtype=dt, device=dev)
        vb = torch.empty((s, inner), dtype=dt, device=dev)
        _tq0 = _ph()
        with _prepared(A.qkv_proj, _h0) as (wq, bq):
            for i in range(0, s, C):
                n = min(C, s - i)
                hin = prep(i, n)
                if _HOIST_STATE["attn"] == 2:
                    qkv_c = A.qkv_proj(hin)
                else:
                    qkv_c = _hoist_linear(A.qkv_proj, hin, wq, bq)
                    if _HOIST_STATE["attn"] == 0 and i == 0:
                        _hoist_check("attn", qkv_c, A.qkv_proj(hin))
                qc, kc, vc = qkv_c.split(inner, dim=-1)
                qb[i:i + n].copy_(qc)
                kb[i:i + n].copy_(kc)
                vb[i:i + n].copy_(vc)
        _tq1 = _ph()
        qv = qb.view(1, s, H, D)
        kv = kb.view(1, s, H, D)
        vv = vb.view(1, s, H, D)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            qv, kv = comfy.quant_ops.ck.rms_rope_split_half(
                qv, kv, rope_freqs, qw, kw, epsilon=A.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(
                qv, kv, rope_freqs, qw, kw, epsilon=A.q_norm.eps, rot_dim=rot)
        _tv0 = _ph()
        out = ov(None, qv, kv, vv, H, mask=None, attn_precision=None,
                 skip_reshape=True, transformer_options=to)
        _tv1 = _ph()
        del qb, kb, vb, qv, kv, vv
        if _tq0 is not None and _tq1 is not None and _tv0 is not None and _tv1 is not None:
            _PH["qk"] += _tq1 - _tq0
            _PH["v"] += _tv1 - _tv0
            _PH["n"] += 1
            logging.info("[h3-phase] call=%d qk=%.3fs v=%.3fs", _PH["n"], _PH["qk"], _PH["v"])

    if _a0 is not None and int(to.get("block_index", -1) or 0) == 0:
        _a1 = torch.cuda.memory_allocated()
        logging.info("[h3-spark] ov alloc delta=%.2fGiB (now %.2fGiB, max %.2fGiB)",
                     (_a1 - _a0) / (1 << 30), _a1 / (1 << 30),
                     torch.cuda.max_memory_allocated() / (1 << 30))
        _alloc_census()

    out_flat = out.reshape(s, inner)
    if x is not None and gate is not None and segments is not None:
        with _prepared(A.out_proj, x) as (wo, bo):
            for i in range(0, s, C):
                n = min(C, s - i)
                oin = out_flat[i:i + n]
                y = (A.out_proj(oin) if _HOIST_STATE["attn"] == 2
                     else _hoist_linear(A.out_proj, oin, wo, bo))
                _mod_gate_range(x, i, gate, y, segments)
        return x
    return A.out_proj(out_flat)


# --- 权重提升：一块只算一次 patched weight -------------------------------
# 分块循环里每次 `self.fc1(...)` 都重新走 CastBiasWeightContext（comfy/ops.py:1461），
# 而这套权重挂着一批 LoRA 补丁（weight_lowvram_function）⇒ 每个分块重算一遍
# dequant + LoRA + requant。把上下文开在分块循环外面，循环内只做 matmul。
_HOIST_STATE = {"mlp": 0, "attn": 0}   # 0 未验证 / 1 通过 / 2 自检失败


def _quant_flags(mod):
    """复刻 comfy/ops.py Linear.forward 的三条判据。

    quantize_input=False ⇒ 模块自身走的是 **weight_only_quant** 分支：
    权重反量化成 bf16，输入不动，做 bf16 matmul。按「量化输入」去提升，
    qkv 自检就会报 rel=1.6% 并整轮回退。
    """
    q = isinstance(getattr(mod, "weight", None), comfy.ops.QuantizedTensor)
    lt = getattr(mod, "layout_type", None)
    qi = comfy.ops.QUANT_ALGOS.get(getattr(mod, "quant_format", None), {}).get("quantize_input", True)
    use_q = (lt is not None and not getattr(mod, "_full_precision_mm", False)
             and not getattr(mod, "comfy_force_cast_weights", False)
             and len(getattr(mod, "weight_function", [])) == 0
             and len(getattr(mod, "bias_function", [])) == 0)
    weight_only = bool(use_q and not qi and q)
    return q, weight_only


def _weight_ctx(mod, x):
    """CastBiasWeightContext，参数与模块自身 forward 的推理路径一致。"""
    q, weight_only = _quant_flags(mod)
    if weight_only:
        # 与 comfy/ops.py forward_comfy_cast_weights 的 else 分支逐参一致
        return comfy.ops.CastBiasWeightContext(
            mod, input=None, dtype=mod.weight.dtype, device=x.device,
            bias_dtype=x.dtype, offloadable=True, compute_dtype=x.dtype,
            want_requant=True)
    return comfy.ops.CastBiasWeightContext(
        mod, x, offloadable=True,
        compute_dtype=x.dtype if q else None, want_requant=bool(q))


@contextlib.contextmanager
def _prepared(mod, x):
    """打开一次权重上下文；weight_only 分支在这里一次性反量化成输入 dtype。"""
    with _weight_ctx(mod, x) as (w, b):
        q, weight_only = _quant_flags(mod)
        if weight_only and w is not None and w.dtype != x.dtype:
            w = w.to(dtype=x.dtype)
        yield w, b


def _hoist_linear(mod, x, w, b):
    """linear(x)，权重已备好；与模块自身 forward 的推理路径一致。"""
    if (getattr(mod, "_full_precision_mm", False)
            or getattr(mod, "comfy_force_forward", False)
            or "forward" in mod.__dict__):
        return mod(x)
    # AWQ 平滑：模块自身 forward 在量化之前乘这一项（comfy/ops.py:1486），
    # 漏掉它 qkv 自检就报 rel=1.6% 并整轮回退。
    q, weight_only = _quant_flags(mod)
    if weight_only:
        # _prepared 已经把权重反量化成输入 dtype，直接 bf16 matmul
        if w.dtype != x.dtype:
            w = w.to(dtype=x.dtype)
        return torch.nn.functional.linear(x, w, b)
    pqs = getattr(mod, "pre_quant_scale", None)
    if pqs is not None:
        x = x * comfy.model_management.cast_to_device(pqs, x.device, x.dtype)
    lt = getattr(mod, "layout_type", None)
    if lt is not None and not isinstance(x, comfy.ops.QuantizedTensor):
        scale = getattr(mod, "input_scale", None)
        if scale is not None:
            scale = comfy.model_management.cast_to_device(scale, x.device, None)
        x = comfy.ops.QuantizedTensor.from_float(x, lt, scale=scale)
    return torch.nn.functional.linear(x, w, b)


def _hoist_check(tag, got, ref):
    """一次性自检：提升路径与模块路径是否同值。失败 ⇒ 整轮回退。"""
    try:
        d = (got.float() - ref.float()).abs().max().item()
        r = ref.float().abs().max().item()
        rel = d / (r if r > 0 else 1.0)
    except Exception as exc:
        d, rel = float("inf"), float("inf")
    if not (rel <= 1e-2):
        _HOIST_STATE[tag] = 2
        logging.error("[h3-hoist] %s 自检失败 max|diff|=%.4g rel=%.3g ⇒ 回退到逐分块模块调用",
                      tag, d, rel)
    else:
        _HOIST_STATE[tag] = 1
        logging.info("[h3-hoist] %s 自检通过 max|diff|=%.4g rel=%.3g", tag, d, rel)


def _h3_mlp_host_slot(T, ffn, dtype, device):
    key = (int(T), int(ffn), str(dtype), str(device))
    with _H3_MLP_SLOTS_LOCK:
        slot = _H3_MLP_SLOTS.get(key)
        if slot is not None:
            return slot
        size_gib = T * ffn * dtype.itemsize / (1024.0 ** 3)
        try:
            slot = torch.empty((T, ffn), dtype=dtype, device="cpu", pin_memory=_H3_MLP_PIN)
            pinned = _H3_MLP_PIN
        except Exception as exc:
            logging.warning("[h3-mlp] pinned host slot failed (%s), using pageable", exc)
            slot = torch.empty((T, ffn), dtype=dtype, device="cpu")
            pinned = False
        _H3_MLP_SLOTS[key] = slot
        logging.info("[h3-mlp] host slot T=%d ffn=%d dtype=%s pinned=%s size=%.2fGiB",
                     T, ffn, dtype, pinned, size_gib)
        return slot


def _h3_mlp_chunked(mlp, x, chunk):
    """fc1 -> swiglu -> fc2 over token chunks, reusing one intermediate slot."""
    global _H3_MLP_CALLS
    T = int(x.shape[0])
    ffn = int(mlp.fc2.in_features)
    C = int(chunk)
    if _H3_MLP_HOST:
        slot = _h3_mlp_host_slot(T, ffn, x.dtype, x.device)
        where = "host"
    else:
        slot = torch.empty((T, ffn), dtype=x.dtype, device=x.device)
        where = "device"
    out = torch.empty_like(x)
    t0 = time.perf_counter() if _H3_MLP_DEBUG else 0.0
    for i in range(0, T, C):
        y = mlp.fc1(x[i:i + C])
        gate, up = y.chunk(2, dim=-1)
        g = torch.nn.functional.silu(gate).mul_(up)
        n = int(g.shape[0])
        slot[i:i + n].copy_(g)
    t1 = time.perf_counter() if _H3_MLP_DEBUG else 0.0
    for i in range(0, T, C):
        h = slot[i:i + C]
        if _H3_MLP_HOST:
            h = h.to(x.device, non_blocking=False)
        n = int(h.shape[0])
        out[i:i + n] = mlp.fc2(h)
    t2 = time.perf_counter() if _H3_MLP_DEBUG else 0.0
    _H3_MLP_CALLS += 1
    if _H3_MLP_DEBUG and (_H3_MLP_CALLS <= 3 or _H3_MLP_CALLS % 10 == 0):
        logging.info(
            "[h3-mlp] call=%d T=%d chunk=%d where=%s phase1=%.3fs phase2=%.3fs "
            "alloc=%.2fGiB reserved=%.2fGiB max=%.2fGiB",
            _H3_MLP_CALLS, T, C, where, t1 - t0, t2 - t1,
            torch.cuda.memory_allocated() / (1024.0 ** 3),
            torch.cuda.memory_reserved() / (1024.0 ** 3),
            torch.cuda.max_memory_allocated() / (1024.0 ** 3))
    return out


_BLK_TRACE_ON = slotring_config.env("COMFY_BLK_TRACE", "0") == "1"
_BLK_TRACE_EVERY = int(slotring_config.env("COMFY_BLK_TRACE_N", "10"))
_BLK_TRACE_ACC = {"n": 0, "att": 0.0, "mlp": 0.0}
_blk_trace_tls = __import__("threading").local()


def _blk_trace_start():
    if not _BLK_TRACE_ON:
        return None
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    evs[0].record()
    return evs


# ===== 单块 kernel 级 profile（COMFY_PROF_AT=<第几个块>，只测一块）=====
_PROF_AT = int(slotring_config.env("COMFY_PROF_AT", "-1"))
_PROF_N = [0]


def _blk_prof():
    if _PROF_AT < 0:
        return None
    _PROF_N[0] += 1
    if _PROF_N[0] != _PROF_AT:
        return None
    try:
        from torch.profiler import profile, ProfilerActivity
        return profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    except Exception:
        return None


def _blk_prof_dump(prof):
    try:
        prof.stop()
        evts = prof.key_averages()
        rows = sorted(evts, key=lambda e: getattr(e, "device_time_total", 0.0) or 0.0, reverse=True)[:14]
        logging.warning("[blk-prof] n=%d", _PROF_N[0])
        for e in rows:
            logging.warning("[blk-prof] %8.2fms  %5d  %s", (getattr(e, "device_time_total", 0.0) or 0.0) / 1000.0,
                            e.count, e.key[:110])
    except Exception as e:
        logging.warning("[blk-prof] dump failed: %r", e)


def _blk_trace_mark(evs, i):
    if evs is None:
        return
    evs[i].record()


def _blk_trace_flush(evs):
    """每 N 块解析一次。事件必须已完成（CPU 发单可能远领先 GPU），
    未完成的留到下一批，绝不调用 elapsed_time 造成同步/报错。

    attish = 入块到注意力输出（含 adaln/norm1/注意力），mlp = 之后到块尾。
    """
    if evs is None:
        return
    pend = getattr(_blk_trace_tls, "pend", None)
    if pend is None:
        pend = _blk_trace_tls.pend = []
    pend.append(evs)
    if len(pend) < _BLK_TRACE_EVERY:
        return
    done = []
    for p in pend:
        try:
            if p[0].query() and p[2].query():
                done.append(p)
        except Exception:
            pass
    if len(done) < _BLK_TRACE_EVERY:
        return
    for p in done:
        pend.remove(p)
    att = mlp = 0.0
    for e0, e1, e2 in done:
        att += e0.elapsed_time(e1)
        mlp += e1.elapsed_time(e2)
    _BLK_TRACE_ACC["n"] += len(done)
    _BLK_TRACE_ACC["att"] += att
    _BLK_TRACE_ACC["mlp"] += mlp
    n = _BLK_TRACE_ACC["n"]
    logging.info("[blk-trace] n=%d attish=%.0fms/blk mlp=%.0fms/blk",
                 n, _BLK_TRACE_ACC["att"] / n, _BLK_TRACE_ACC["mlp"] / n)

