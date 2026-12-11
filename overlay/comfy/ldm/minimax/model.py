"""MiniMax H3 audio-video DiT.

Single-stream packed-token transformer denoising video (24ch, patch 1x2x2) and
stereo audio (32ch, 40 Hz) latents jointly, conditioned on Qwen3-VL layer-50 hidden states.
The packed sequence is:
[text | cond rows | audio | video] for t2va/fl2va
[text | reference blocks | audio | video] for ref2va

MiniMaxH3ImageModel is the same stack without the audio stream: [text | reference images | target image].

Timestep domain: the model receives the *video* sigma from the sampler and
derives per-token timesteps t = 1 - sigma internally; the audio stream runs on
its own shifted schedule (sigma_shift video 12.0 / audio 3.0), mapped from the
video sigma in closed form. The sampler carries the audio latent scaled onto the
video schedule (ModelSamplingAV); forward() undoes that scale and converts the
velocity back, so _forward only ever sees the stream's own latent.
"""

import math
import contextlib
import os
import logging
import threading
import time

import torch
import torch.nn as nn

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.modules.attention import ComfyAttention, AttentionTensorContainer, optimized_attention
import comfy.slotring_config as slotring_config

# 分块注意力/MLP/hoisting/sage/_XHost/blk-trace 全部住在 comfy.slotring_h3.py；
# 这里 re-export 维持类体模块全局引用与节点 rebind/status 读路径
# （_BLK_TRACE_*/_PROF_*/_blk_prof*/_blk_trace_*）。
# 留居：3 个调参旋钮（/slotring/tune 运行期写 minimax 属性）+ set_late_refiner/
# _LATE_REFINER_CTX（重绑定名被类读）。
from comfy.slotring_h3 import (  # noqa: F401
    _BLK_TRACE_ACC,
    _BLK_TRACE_EVERY,
    _BLK_TRACE_ON,
    _H3_ATTN_CHUNK,
    _H3_ATTN_DEBUG,
    _H3_ATTN_QB,
    _H3_ATTN_Q_HOST,
    _H3_ATTN_SUB,
    _H3_BLK_N,
    _H3_EMPTY_EVERY,
    _H3_GC,
    _H3_GC_FREE_GB,
    _H3_MLP_CALLS,
    _H3_MLP_DEBUG,
    _H3_MLP_HOST,
    _H3_MLP_PIN,
    _H3_MLP_SLOTS,
    _H3_MLP_SLOTS_LOCK,
    _H3_QKV_CHUNK,
    _H3_STREAM_FOLLOW_RING,
    _H3_V_HOLD,
    _H3_X_HOST,
    _HOIST_STATE,
    _LATE_REFINER_LOG,
    _PH,
    _PH_ON,
    _PROF_AT,
    _PROF_N,
    _SAGE_CTA_K,
    _SAGE_K,
    _SAGE_KEY_GROUP,
    _SAGE_ROT,
    _SAGE_SIGNS,
    _SAGE_SIGN_T,
    _SAGE_ST,
    _XHost,
    _attn_fn_kind,
    _attn_override_present,
    _blk_prof,
    _blk_prof_dump,
    _blk_trace_flush,
    _blk_trace_mark,
    _blk_trace_start,
    _blk_trace_tls,
    _free_vbar_once,
    _h3_dump_large_tensors,
    _h3_mlp_chunked,
    _h3_mlp_host_slot,
    _hoist_check,
    _hoist_linear,
    _maybe_gc,
    _mod_gate_local,
    _mod_gate_range,
    _mod_scale_shift_range,
    _override_attention_bthd,
    _ph,
    _prepared,
    _quant_flags,
    _sage_convrot,
    _sage_kernel,
    _sage_pack_k,
    _sage_pack_q,
    _sage_pack_v,
    _sage_sign_table,
    _spark_patch_of,
    _spark_sparse_wanted,
    _stream_attention_plan,
    _stream_enabled,
    _weight_ctx,
)

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0

# Experimental late-block refiner (A3). The first forward after the control node
# runs all 50 blocks and captures the input hidden state of `start`; later
# forwards run only start..49 on a copy of that state. The captured state is
# from the first timestep, so this is an approximation, not the full model.
_LATE_REFINER_CTX = None
def set_late_refiner(start_block=None, end_block=49, refresh_every=0,
                     switch_step=0, switch_block=40, refresh_steps=""):
    global _LATE_REFINER_CTX
    _LATE_REFINER_CTX = (None if start_block is None else
                         {"start": int(start_block), "end": int(end_block),
                          "step": 0, "h": None,
                          "refresh_every": int(refresh_every or 0),
                          "switch_step": int(switch_step or 0),
                          "switch_block": int(switch_block or 0),
                          "refresh_steps": {int(x) for x in str(refresh_steps).split(",") if x.strip()},
                          "h2": None})


def time_shift_sigma(sigma, from_shift, to_shift):
    # invert sigma = s*b/(1+(s-1)*b) to the base grid, re-apply the other shift
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def pdd_grid(n, flow_shift):
    # the video PDD head banks are distilled on the uniform base grid under the stream's flow shift
    return [time_shift_sigma(k / n, 1.0, flow_shift) for k in range(n, -1, -1)]


def patchify_video(latent, patch_size=(1, 2, 2)):
    # [B, C, T, H, W] -> [B*t*h*w, C*pt*ph*pw]
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent):
    # [B, C=32, ch=2, T] -> [ch*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows, ch=2):
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _axis_from_sqrt_area(dim, patch, sqrt_area):
    # linspace((1 - ratio) / 2, (1 + ratio) / 2, dim // patch, endpoint=False) * 32
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def mask_row_values(mask, latent_t, lat_h, lat_w):
    # [T, H, W] denoise mask (1 = generate) -> per-2x2-patch-row float in [0, 1],
    # None when every row fully generates
    m = torch.nn.functional.pad(mask, (0, lat_w - mask.shape[-1], 0, lat_h - mask.shape[-2]), mode="replicate")
    m = m.reshape(latent_t, lat_h // 2, 2, lat_w // 2, 2).amax(dim=(2, 4))
    values = m.reshape(-1)
    if bool((values >= 1.0 - 1e-3).all()):
        return None
    return values


def _frame_grid(h, w):
    # area-normalized (h, w) coordinates of one latent frame's 2x2-patch rows
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n, origin):
    # origin + exclusive cumsum
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _ref_t_span(blk):
    # time-axis span a reference block occupies ahead of the target streams
    kind = blk["kind"]
    if kind == "image":
        return 1.0
    if kind == "audio":
        return float(blk["ref_audio_t"])
    if kind in ("video", "video_audio"):
        return max(float(blk["ref_audio_t"]), sum(_video_t_spans(blk["latent_t"])))
    return 0.0


def _audio_grid(cursor, t, w_low, w_high):
    # channel-major stereo rows: t advances per latent frame, w pinned to the grid extremes per stereo channel, h stays 0
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


class TimeEmbedder(nn.Module):
    def __init__(self, freq_dim, hidden, out, dtype=None, device=None, operations=None):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = operations.Linear(freq_dim, hidden, bias=True, dtype=dtype, device=device)
        self.proj_out = operations.Linear(hidden, out, bias=True, dtype=dtype, device=device)

    def forward(self, t):
        # t: [M] in [0, 1]; fp32 throughout, cos before sin
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(nn.functional.silu(self.proj_in(emb)))


def rope_rotation_table(angles, dtype):
    """[S, rot_dim] pair angles -> [1, S, 1, rot_dim/2, 2, 2] rotation matrices."""
    half = angles.shape[-1] // 2
    ang = angles[:, :half]  # duplicated halves: [:, :half] == [:, half:]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


# ---- H3 activation streaming -------------------------------------------------
# does not fit, and the dense attention kernel needs all of q/k/v at once.
#
# Instead the block never materialises q/k/v: qkv_proj runs over token chunks,
# q/k are rotated+quantised into the kernel's own int8 packed layout
# (comfy_kitchen HIP sage_attend), v is quantised in a second pass once its
# per-channel scale is known, and attention runs over query chunks, adding the
# gated result straight into the residual stream. Norm1/norm2 are folded into
# the chunk loops so `h` never exists as a full tensor either.
#
# The quantiser matches comfy_kitchen/backends/hip/sage_attention: a signed
# 128-point Hadamard (convrot) on q/k, scale = absmax/127 + 1e-7 (Q per row,
# K per 16 keys), rint saturation to [-128, 127]; V has no rotation and a
# per-(head, channel) scale over the whole sequence.
# 默认关：分块产流每次分块都要重新过一次 CastBiasWeightContext，而这套权重挂了
# 208 个 LoRA 补丁（lowvram_function 每次调用重算 dequant+patch+requant）⇒
_H3_ATTN_STREAM = slotring_config.env("COMFY_H3_ATTN_STREAM", "1") == "1"
# 每步的块 0 把 torch 池整块还给驱动（empty_cache）。还完这一步的分配就得重新
# 向驱动要，单块耗时里有一大段是重新映射；留下池则复用页、快，但驱动手里没有
# 可回收的空闲段，显存紧张时会把页挪到系统内存。两种都留成开关做对照。
_H3_TRIM_STEP = slotring_config.env("COMFY_H3_TRIM_STEP", "0") == "1"
class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps, gate_compress=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = operations.Linear(hidden, inner * 3, bias=False, dtype=dtype, device=device)
        self.q_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = operations.Linear(inner, hidden, bias=False, dtype=dtype, device=device)
        self.to_gate_compress = None
        if gate_compress:
            # VSA gate, unused by the dense forward; consumed by sparse attention patches
            self.to_gate_compress = operations.Linear(hidden, inner, bias=False, dtype=dtype, device=device)

    def forward(self, x, rope_freqs=None, transformer_options={}):
        s = x.shape[0]
        inner = self.heads * self.head_dim
        if _H3_QKV_CHUNK > 0 and x.is_cuda and x.dim() == 2 and s > _H3_QKV_CHUNK:
            q = torch.empty((s, inner), dtype=x.dtype, device=x.device)
            k = torch.empty((s, inner), dtype=x.dtype, device=x.device)
            v = torch.empty((s, inner), dtype=x.dtype, device=x.device)
            for i in range(0, s, _H3_QKV_CHUNK):
                xc = x[i:i + _H3_QKV_CHUNK]
                n = int(xc.shape[0])
                qc, kc, vc = self.qkv_proj(xc).split(inner, dim=-1)
                q[i:i + n].copy_(qc)
                k[i:i + n].copy_(kc)
                v[i:i + n].copy_(vc)
        else:
            q, k, v = self.qkv_proj(x).split(inner, dim=-1)
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            # fused per-head RMSNorm + partial split-half rope, in place on the qkv buffer
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if comfy.model_management.in_training:
                q, k = comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            else:
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        q = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        k = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        v = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        out = optimized_attention(q, k, v, self.heads, preferred_attention=self.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options)
        return self.out_proj(out.squeeze(0))

    def forward_stream(self, x, prep, rope_freqs, gate, segments, xacc=None):
        """Prepare qkv/out weights ONCE, then run the chunked body."""
        with _prepared(self.qkv_proj, x) as (wq, bq), _prepared(self.out_proj, x) as (wo, bo):
            return self._forward_stream_inner(x, prep, rope_freqs, gate, segments,
                                              xacc, wq, bq, wo, bo)

    def _forward_stream_inner(self, x, prep, rope_freqs, gate, segments, xacc,
                              wq, bq, wo, bo):
        """Chunked attention that never holds full q/k/v.

        `prep(i, n)` returns the normed+modulated input chunk [n, hidden]; the
        gated attention output is accumulated into `x` in place, so no full
        attention output tensor is allocated either.
        """
        from comfy_kitchen.backends import hip

        s = int(xacc.s) if xacc is not None else int(x.shape[0])
        if slotring_config.env("COMFY_H3_EMPTY_CACHE", "0") == "1":
            # hand back the previous block's cached segments so reserved tracks
            # allocated instead of creeping a few hundred MiB per block
            torch.cuda.empty_cache()
        H, D = int(self.heads), int(self.head_dim)
        inner = H * D
        dev, dt = x.device, x.dtype
        C = min(s, max(2048, _H3_ATTN_CHUNK))
        QB = min(s, max(1024, _H3_ATTN_QB))
        SUB = max(512, _H3_ATTN_SUB)
        pad = -(-s // _SAGE_CTA_K) * _SAGE_CTA_K

        k8 = torch.empty((1, H, s, D), dtype=torch.int8, device=dev)
        ks = torch.empty((1, H, pad // _SAGE_KEY_GROUP), dtype=torch.float32, device=dev)
        v8 = torch.empty((H * D, pad), dtype=torch.int8, device=dev)
        v8.zero_()
        q_host = _H3_ATTN_Q_HOST > 0
        pin = _H3_ATTN_Q_HOST == 1
        q8 = torch.empty((s, H, D), dtype=torch.int8, pin_memory=pin) if q_host \
            else torch.empty((s, H, D), dtype=torch.int8, device=dev)
        qs = torch.empty((s, H), dtype=torch.float32, pin_memory=pin) if q_host \
            else torch.empty((s, H), dtype=torch.float32, device=dev)
        v16 = torch.empty((s, inner), dtype=dt, device=dev) if _H3_V_HOLD else None
        vmax = torch.zeros((H, D), dtype=torch.float32, device=dev)

        qw = comfy.model_management.cast_to(self.q_norm.weight, device=dev)
        kw = comfy.model_management.cast_to(self.k_norm.weight, device=dev)
        rot = rope_freqs.shape[-3] * 2
        eps = self.q_norm.eps
        if _H3_ATTN_DEBUG:
            logging.info("[h3-attn] enter s=%d C=%d QB=%d alloc=%.2fGiB reserved=%.2fGiB max=%.2fGiB",
                         s, C, QB, torch.cuda.memory_allocated() / (1 << 30),
                         torch.cuda.memory_reserved() / (1 << 30),
                         torch.cuda.max_memory_allocated() / (1 << 30))
            if _SAGE_ST["calls"] == 0:
                _h3_dump_large_tensors("first-block")
                if slotring_config.env("COMFY_RING_VBAR_FREE", "1") == "1":
                    # The ring stages weights in its own buffer, so the vbar's
                    # cast pages are dead weight during sampling. Drop them once.
                    try:
                        import comfy.model_management as _mm
                        import comfy_aimdo.model_vbar as _mv
                        for _lm in _mm.current_loaded_models:
                            _get = getattr(_lm.model, "_vbar_get", None)
                            _v = _get() if _get is not None else None
                            if _v is not None:
                                _n = _v.free_memory(1 << 62)
                                logging.info("[h3-mem] vbar free %.2fGiB, resident now %.2fGiB",
                                             _n / (1 << 30), _mv.vbars_analyze(0) / (1 << 30))
                    except Exception as _exc:
                        logging.warning("[h3-mem] vbar free failed %r", _exc)

        def produce(pack_qk):
            for i in range(0, s, C):
                n = min(C, s - i)
                h = prep(i, n)
                if _HOIST_STATE["attn"] == 2:
                    qkv_c = self.qkv_proj(h)
                else:
                    qkv_c = _hoist_linear(self.qkv_proj, h, wq, bq)
                    if _HOIST_STATE["attn"] == 0 and i == 0:
                        _hoist_check("attn", qkv_c, self.qkv_proj(h))
                qc, kc, vc = qkv_c.split(inner, dim=-1)
                if v16 is not None:
                    v16[i:i + n].copy_(vc)
                vmax_ = vc.view(n, H, D).float().abs().amax(dim=0)
                torch.maximum(vmax, vmax_, out=vmax)
                if pack_qk:
                    qc = qc.view(1, n, H, D)
                    kc = kc.view(1, n, H, D)
                    comfy.quant_ops.ck.rms_rope_split_half_(
                        qc, kc, rope_freqs[:, i:i + n], qw, kw, epsilon=eps, rot_dim=rot)
                    qc = qc[0]
                    kc = kc[0]
                    for j in range(0, n, SUB):
                        m = min(SUB, n - j)
                        _sage_pack_q(qc[j:j + m], q8, qs, i + j, nb=q_host)
                        _sage_pack_k(kc[j:j + m], k8, ks, i + j)

        _t0 = _ph()
        produce(True)
        _t1 = _ph()
        if _t0 is not None and _t1 is not None:
            _PH["qk"] += _t1 - _t0
        vscale = (vmax / 127.0).clamp_min(1e-12)
        out_v = v8.view(H, D, pad)
        for i in range(0, s, C):
            n = min(C, s - i)
            if v16 is not None:
                vc = v16[i:i + n].view(n, H, D)
            else:
                _hin = prep(i, n)
                if _HOIST_STATE["attn"] == 2:
                    vc_flat = self.qkv_proj(_hin).split(inner, dim=-1)[2]
                else:
                    # 第二趟只要 v：切片权重 ⇒ 1/3 的 GEMM，而不是把 qkv 整段再算一遍
                    vc_flat = _hoist_linear(self.qkv_proj, _hin, wq[2 * inner:], None)
                vc = vc_flat.view(n, H, D)
            for j in range(0, n, SUB):
                m = min(SUB, n - j)
                _sage_pack_v(vc[j:j + m], out_v, i + j, vscale)

        _t2 = _ph()
        if _t1 is not None and _t2 is not None:
            _PH["v"] += _t2 - _t1
        v16 = None  # V 已全部打包进 v8，整宽缓冲立刻归还
        vscale_flat = vscale.reshape(-1).contiguous()
        scale = D ** -0.5
        if slotring_config.env("COMFY_H3_EMPTY_CACHE", "0") == "1":
            # the packing pass allocates/frees a few hundred MiB of convrot
            # scratch per chunk; hand the cached segments back before the
            # attention phase so reserved tracks what is actually live
            torch.cuda.empty_cache()
        if _H3_ATTN_DEBUG:
            _fr, _tt = torch.cuda.mem_get_info()
            logging.info("[h3-attn] packed s=%d alloc=%.2fGiB reserved=%.2fGiB max=%.2fGiB "
                         "gpu_used=%.2fGiB free=%.2fGiB",
                         s, torch.cuda.memory_allocated() / (1 << 30),
                         torch.cuda.memory_reserved() / (1 << 30),
                         torch.cuda.max_memory_allocated() / (1 << 30),
                         (_tt - _fr) / (1 << 30), _fr / (1 << 30))

        if q_host:
            # k+1: the copy stream fills the next Q chunk while the compute
            # stream attends the current one; a slot is only reused after the
            # compute that read it has finished (use_ev).
            pack_ev = torch.cuda.Event()
            pack_ev.record()
            copy_stream = torch.cuda.Stream(device=dev)
            copy_stream.wait_event(pack_ev)
            padq = -(-QB // 128) * 128
            qbuf = [torch.empty((1, H, QB, D), dtype=torch.int8, device=dev) for _ in range(2)]
            qsbuf = [torch.full((1, H, padq), 1.0, dtype=torch.float32, device=dev) for _ in range(2)]
            evs = [torch.cuda.Event() for _ in range(2)]
            use_ev = [torch.cuda.Event() for _ in range(2)]

            def prefetch(slot, i, n):
                with torch.cuda.stream(copy_stream):
                    qbuf[slot][0, :, :n].copy_(q8[i:i + n].permute(1, 0, 2), non_blocking=True)
                    qsbuf[slot][0, :, :n].copy_(qs[i:i + n].t(), non_blocking=True)
                    if n < QB:
                        qbuf[slot][0, :, n:].zero_()
                    evs[slot].record(copy_stream)

            cur = torch.cuda.current_stream()
            prefetch(0, 0, min(QB, s))
            for k, i in enumerate(range(0, s, QB)):
                n = min(QB, s - i)
                slot = k % 2
                if i + n < s:
                    nslot = (k + 1) % 2
                    if k >= 1:
                        copy_stream.wait_event(use_ev[nslot])
                    prefetch(nslot, i + n, min(QB, s - i - n))
                cur.wait_event(evs[slot])
                o = hip.sage_int8_attend(
                    qbuf[slot], k8, v8, qsbuf[slot], ks, vscale_flat,
                    attention_scale=scale, attn_mask=None, output_dtype=dt, cta_k=_SAGE_CTA_K)
                use_ev[slot].record(cur)
                _oin = o[0][:, :n].permute(1, 0, 2).reshape(n, inner)
                y = self.out_proj(_oin) if _HOIST_STATE["attn"] == 2 else _hoist_linear(self.out_proj, _oin, wo, bo)
                if xacc is None:
                    _mod_gate_range(x, i, gate, y, segments)
                else:
                    xc = xacc.get(i, n)
                    _mod_gate_local(xc, i, gate, y, segments)
                    xacc.put(i, xc)
        else:
            for i in range(0, s, QB):
                n = min(QB, s - i)
                qc8 = q8[i:i + n].permute(1, 0, 2).unsqueeze(0).contiguous()
                qsc = qs[i:i + n].t().unsqueeze(0).contiguous()
                padq = -(-n // 128) * 128
                if padq != n:
                    qp = torch.full((1, H, padq), 1.0, dtype=torch.float32, device=dev)
                    qp[:, :, :n] = qsc
                    qsc = qp
                _tk0 = _ph()
                o = hip.sage_int8_attend(
                    qc8, k8, v8, qsc, ks, vscale_flat,
                    attention_scale=scale, attn_mask=None, output_dtype=dt, cta_k=_SAGE_CTA_K)
                _tk1 = _ph()
                if _tk0 is not None and _tk1 is not None:
                    _PH["atk"] += _tk1 - _tk0
                _oin2 = o[0].permute(1, 0, 2).reshape(n, inner)
                y = self.out_proj(_oin2) if _HOIST_STATE["attn"] == 2 else _hoist_linear(self.out_proj, _oin2, wo, bo)
                if xacc is None:
                    _mod_gate_range(x, i, gate, y, segments)
                else:
                    xc = xacc.get(i, n)
                    _mod_gate_local(xc, i, gate, y, segments)
                    xacc.put(i, xc)
        if _H3_ATTN_DEBUG:
            _SAGE_ST["calls"] += 1
            if _SAGE_ST["calls"] <= 3 or _SAGE_ST["calls"] % 10 == 0:
                logging.info(
                    "[h3-attn] call=%d s=%d C=%d QB=%d alloc=%.2fGiB reserved=%.2fGiB max=%.2fGiB",
                    _SAGE_ST["calls"], s, C, QB,
                    torch.cuda.memory_allocated() / (1 << 30),
                    torch.cuda.memory_reserved() / (1 << 30),
                    torch.cuda.max_memory_allocated() / (1 << 30))
        _t3 = _ph()
        if _t2 is not None and _t3 is not None:
            _PH["attn"] += _t3 - _t2
        del k8, v8, q8, qs, vscale, vscale_flat, out_v
        if slotring_config.env("COMFY_H3_EMPTY_CACHE", "0") == "1":
            torch.cuda.empty_cache()
        if _H3_ATTN_DEBUG:
            try:
                import comfy_aimdo.model_vbar as _mv
                _res = _mv.vbars_analyze(0) / (1 << 30)
            except Exception:
                _res = -1.0
            _fr2, _tt2 = torch.cuda.mem_get_info()
            logging.info("[h3-attn] end alloc=%.2fGiB reserved=%.2fGiB vbar=%.2fGiB gpu_used=%.2fGiB",
                         torch.cuda.memory_allocated() / (1 << 30),
                         torch.cuda.memory_reserved() / (1 << 30), _res,
                         (_tt2 - _fr2) / (1 << 30))
        return x


# ---- H3 MLP activation tiling ------------------------------------------------
# allocation. Split it into token chunks with a shared swiglu slot (host or
# device), so the peak is one chunk instead of the whole tensor. Two phases keep
# the slot-ring module order: every fc1 chunk first, then every fc2 chunk -- the
# ring stays on fc1 during phase 1 and on fc2 during phase 2 instead of
# alternating, which would re-pin both modules per chunk.
# 同上：分块的每次 Linear 都会重算 lowvram 权重，默认不分块。
_H3_MLP_CHUNK = max(0, int(slotring_config.env("COMFY_H3_MLP_CHUNK", "8192") or "0"))
_H3_MLP_BUDGET = float(slotring_config.env("COMFY_H3_MLP_BUDGET_GB", "1.5") or 0) * (1 << 30)
class MLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, device=None, operations=None):
        super().__init__()
        self.fc1 = operations.Linear(hidden, ffn * 2, bias=False, dtype=dtype, device=device)
        self.fc2 = operations.Linear(ffn, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        """密集 MLP：整段 fc1 一次 4.31GB（75911 token）是显存峰值的主项。

        分块版把权重上下文提到循环外（`_prepared`），逐块只做 matmul，
        避免每块重过一次 LoRA 补丁；输出写进预分配缓冲，峰值从
        4.31GB 降到 C×28672×2。
        """
        T = int(x.shape[0]) if x.dim() == 2 else 0
        _full_bytes = T * int(self.fc1.out_features) * x.element_size()   # out_features 已含 swiglu 的 ×2
        if (_H3_MLP_CHUNK > 0 and x.is_cuda and x.dim() == 2 and T > _H3_MLP_CHUNK
                and _full_bytes > _H3_MLP_BUDGET):
            C = _H3_MLP_CHUNK
            out = torch.empty_like(x)
            with _prepared(self.fc1, x) as (w1, b1), _prepared(self.fc2, x) as (w2, b2):
                for i in range(0, T, C):
                    n = min(C, T - i)
                    h = x[i:i + n]
                    if _HOIST_STATE["mlp"] == 2:
                        y = comfy.ops.linear_input_act(self.fc2, self.fc1(h), "swiglu")
                    else:
                        y1 = _hoist_linear(self.fc1, h, w1, b1)
                        y = comfy.ops.linear_input_act_(y1, w2, b2, "swiglu")
                        if _HOIST_STATE["mlp"] == 0 and i == 0:
                            _hoist_check("mlp", y, comfy.ops.linear_input_act(
                                self.fc2, self.fc1(h), "swiglu"))
                    out[i:i + n].copy_(y)
            return out
        return comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")

    def forward_stream(self, x, prep, gate, segments):
        """Chunked MLP with the block's patched weights prepared ONCE.

        `prep(i, n)` supplies norm2(x)[chunk]; the gated result is accumulated
        into x. The two weight contexts stay open across the whole chunk loop so
        the LoRA patch / vbar resolve happens once per block rather than once
        per chunk (measured 5.5min -> per-chunk repatch was the cause).
        """
        T = int(x.shape[0])
        C = min(T, max(1024, _H3_MLP_CHUNK or 2048))
        with _prepared(self.fc1, x) as (w1, b1), _prepared(self.fc2, x) as (w2, b2):
            for i in range(0, T, C):
                n = min(C, T - i)
                h = prep(i, n)
                if _HOIST_STATE["mlp"] == 2:
                    y = comfy.ops.linear_input_act(self.fc2, self.fc1(h), "swiglu")
                else:
                    y1 = _hoist_linear(self.fc1, h, w1, b1)
                    y = comfy.ops.linear_input_act_(y1, w2, b2, "swiglu")
                    if _HOIST_STATE["mlp"] == 0 and i == 0:
                        _hoist_check("mlp", y, comfy.ops.linear_input_act(
                            self.fc2, self.fc1(h), "swiglu"))
                _mod_gate_range(x, i, gate, y, segments)
        return x


class AdalnProj(nn.Module):
    def __init__(self, t_dim, hidden, expand, modalities, apply_silu=True,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = operations.Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype, device=device)

    def forward(self, t_emb):
        # [M, t_dim] -> expand tensors of [M*modalities, hidden]
        x = self.linear(nn.functional.silu(t_emb) if self.apply_silu else t_emb)
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


# adaln modality tag per packed segment kind (text 1, visual 0, audio 2); mod rows are timestep * 3 + tag
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}


def _tag_runs(a, b, row_base, tags):
    # the presentation text span mixes tags (vision pads carry the video modality): one mod segment per tag run
    tags = tags.view(-1).tolist()
    runs = []
    run_start = 0
    for i in range(1, b - a + 1):
        if i == b - a or tags[i] != tags[run_start]:
            runs.append((a + run_start, a + i, row_base + int(tags[run_start])))
            run_start = i
    return runs


def _mod_row(vecs, row, dtype):
    # row is a mod-row index, or a per-token LongTensor of mod-row indices
    return vecs[row].to(dtype)


def _mod_scale_shift(h, shift, scale, segments):
    # segments: [(start, stop, mod_row)] covering h contiguously.
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    # other is the fresh attn/mlp output: accumulate the gated residual into the stream in place, one fused kernel per segment
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, eps, qk_eps, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype, device=device, operations=operations)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device, operations=operations)

    def forward(self, x, transformer_options={}):
        # attn/mlp outputs are fresh: accumulate residuals in place
        x = self.attn(self.norm1(x), transformer_options=transformer_options).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class TokenRefiner(nn.Module):
    def __init__(self, num_layers, hidden, heads, head_dim, ffn, eps, qk_eps, final_eps,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps, dtype=dtype, device=device, operations=operations)
            for _ in range(num_layers)])
        self.final_norm = operations.RMSNorm(hidden, eps=final_eps, dtype=dtype, device=device)

    def forward(self, x, transformer_options={}):
        for block in self.blocks:
            x = block(x, transformer_options=transformer_options)
        return self.final_norm(x)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps,
                 apply_silu=True, adaln_dtype=None, gate_compress=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, gate_compress=gate_compress,
                              dtype=dtype, device=device, operations=operations)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device, operations=operations)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        attention = self.attn if attention is None else attention
        if x.is_cuda and _H3_TRIM_STEP and transformer_options.get("block_index") == 0:
            # 每步一次的 vbar 页回收；分配器段的归还交给启动侧
            # expandable_segments，不在采样路径做整卡 empty_cache。
            _free_vbar_once()
        if (_stream_enabled() and x.is_cuda and x.dim() == 2
                and x.shape[0] > max(_H3_ATTN_CHUNK, 1) and rope_freqs is not None):
            if _H3_EMPTY_EVERY:
                _H3_BLK_N[0] += 1
                if _H3_BLK_N[0] % _H3_EMPTY_EVERY == 0:
                    torch.cuda.empty_cache()
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
            # 只有 stream_sage 会读 xacc；stock 回退路径（Spark 的 dense 步、
            # pytorch/sol 链）还要用 x 本体。先判断路由再决定要不要把 x 挪到
            # 宿主——_XHost 会把 x 的 storage 换成空张量，提前挪走会让回退路径
            # 的 self.norm1(x) 收到 size [0]。
            _plan = (_stream_attention_plan(transformer_options, self.attn, s=int(x.shape[0]))
                     if attention is self.attn else "stock")
            xacc = _XHost(x) if (_H3_X_HOST and attention is self.attn
                                 and _plan == "stream_sage") else None

            def _xchunk(i, n):
                return xacc.get(i, n) if xacc is not None else x[i:i + n]

            def prep_msa(i, n, xc=None):
                return _mod_scale_shift_range(self.norm1(_xchunk(i, n) if xc is None else xc), i,
                                              shift_msa, scale_msa, mod_segments)

            def prep_mlp(i, n, xc=None):
                return _mod_scale_shift_range(self.norm2(_xchunk(i, n) if xc is None else xc), i,
                                              shift_mlp, scale_mlp, mod_segments)

            _tr = _blk_trace_start()
            if _plan == "stream_sage":
                self.attn.forward_stream(x, prep_msa, rope_freqs, gate_msa, mod_segments, xacc=xacc)
                _blk_trace_mark(_tr, 1)
            else:
                # Two override styles land here:
                #  - BlockSparseAttention passes a closure in place of self.attn;
                #  - Spark-H3 installs transformer_options["optimized_attention_override"],
                #    which only the stock Attention.forward consults. The dense
                #    sage stream would silently bypass it, so the whole attention
                #    goes through the stock call (bit-identical to the
                #    non-streamed block) and only the MLP stays chunked.
                _ta = _ph()
                _out_attn = None
                if attention is self.attn:
                    _out_attn = _override_attention_bthd(
                        self.attn, int(x.shape[0]), prep_msa, rope_freqs,
                        transformer_options, x=x, gate=gate_msa, segments=mod_segments)
                if _out_attn is None:
                    h_full = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
                    _out_attn = attention(h_full, rope_freqs=rope_freqs,
                                          transformer_options=transformer_options)
                    del h_full
                    x = _mod_gate(x, gate_msa, _out_attn, mod_segments)
                elif _out_attn is not x:
                    x = _mod_gate(x, gate_msa, _out_attn, mod_segments)
                del _out_attn
                _ta1 = _ph()
                if _ta is not None and _ta1 is not None:
                    _PH["attn"] += _ta1 - _ta
                _blk_trace_mark(_tr, 1)
            if xacc is not None:
                x = xacc.to_device()
                xacc = None
            _tm = _ph()
            self.mlp.forward_stream(x, prep_mlp, gate_mlp, mod_segments)
            _tm1 = _ph()
            if _tm is not None and _tm1 is not None:
                _PH["mlp"] += _tm1 - _tm
                _PH["n"] += 1
                if _PH["n"] % 10 == 0:
                    logging.warning("[h3-phase] blk=%d 累计 qk=%.1fs v=%.1fs attn=%.1fs(内核%.1fs) mlp=%.1fs",
                                    _PH["n"], _PH["qk"], _PH["v"], _PH["attn"], _PH["atk"], _PH["mlp"])
            _blk_trace_mark(_tr, 2)
            _blk_trace_flush(_tr)
            return x
        if _H3_EMPTY_EVERY:
            _H3_BLK_N[0] += 1
            if _H3_BLK_N[0] % _H3_EMPTY_EVERY == 0:
                torch.cuda.empty_cache()
        _tr = _blk_trace_start()
        _prof = _blk_prof()
        if _prof is not None:
            _prof.start()
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        x = _mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
        _blk_trace_mark(_tr, 1)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        out = _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
        _blk_trace_mark(_tr, 2)
        if _prof is not None:
            _blk_prof_dump(_prof)
        _blk_trace_flush(_tr)
        return out


class FinalLayer(nn.Module):
    def __init__(self, hidden, t_dim, video_dim, audio_dim, eps, apply_silu=True, adaln_dtype=None, pdd_steps=1,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.video_dim = video_dim
        self.norm = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)
        # output heads are the checkpoint's fp32 island; norm/adaln are stored at model dtype.
        # a PDD checkpoint ships pdd_steps stacked heads per stream (a PDD LoRA grows plain heads to the same layout)
        self.video_out = operations.Linear(hidden, video_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)
        self.audio_out = None
        if audio_dim is not None:
            self.audio_out = operations.Linear(hidden, audio_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)

    @property
    def pdd_steps(self):
        return self.video_out.weight.shape[0] // self.video_dim

    def _modulate(self, x, shift, scale, seg):
        # seg: (start, stop, row) of a target stream, where row is a mod-row index or a per-token blend (see _mod_row)
        a, b, row = seg
        return (self.norm(x[a:b]) * (1.0 + _mod_row(scale, row, scale.dtype)) + _mod_row(shift, row, shift.dtype)).to(torch.float32)

    def _modulate_slice(self, x, shift, scale, a, b, row):
        return (self.norm(x[a:b]) * (1.0 + _mod_row(scale, row, scale.dtype)) + _mod_row(shift, row, shift.dtype)).to(torch.float32)

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        # grids: one decreasing sigma grid (pdd_steps + 1 points) per output stream, video first; a
        # model without an audio stream passes one grid
        shift, scale = self.adaln_proj(t_emb)
        n = self.pdd_steps
        if n > 1:
            # a step consumes the heads of the grid intervals it spans
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)
        out = []
        chunk = max(2048, int(_H3_ATTN_CHUNK or 8192))
        for head, seg, grid in zip((self.video_out, self.audio_out), (video_seg, audio_seg), grids):
            a, b, row = seg
            seg_len = int(b - a)
            if x.is_cuda and seg_len > chunk and not comfy.model_management.in_training:
                # Chunked FinalLayer: avoids materialising [seg_len, hidden] in fp32
                # (4.37 GiB at 2MP/15s + 2.19 GiB bf16 norm intermediate). Bit-identical.
                row0 = row[:1] if torch.is_tensor(row) else row
                h_probe = self._modulate_slice(x, shift, scale, a, a + 1, row0)
                with comfy.ops.CastBiasWeightContext(head, h_probe, offloadable=True) as (weight, bias):
                    if n == 1:
                        eff_w, eff_b = weight, bias
                    else:
                        dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
                        w_dt = torch.tensor(dt, dtype=h_probe.dtype, device=h_probe.device) / sum(dt)
                        rows = weight.reshape(len(grid) - 1, -1, weight.shape[1])
                        brows = bias.reshape(len(grid) - 1, -1)
                        first = max(start, 1)
                        eff_w = rows[0] + torch.einsum("n,noi->oi", w_dt[first - start:], rows[first:stop])
                        eff_b = brows[0] + torch.einsum("n,no->o", w_dt[first - start:], brows[first:stop])
                    out_seg = torch.empty((seg_len, eff_w.shape[0]), dtype=h_probe.dtype, device=x.device)
                    del h_probe
                    for off in range(0, seg_len, chunk):
                        m = min(chunk, seg_len - off)
                        row_c = row[off:off + m] if torch.is_tensor(row) else row
                        hc = self._modulate_slice(x, shift, scale, a + off, a + off + m, row_c)
                        out_seg[off:off + m] = nn.functional.linear(hc, eff_w, eff_b)
                out.append(out_seg)
            else:
                h = self._modulate(x, shift, scale, seg)
                out.append(head(h) if n == 1 else _pdd_head(head, h, grid, start, stop))
        return out


def _pdd_head(head, h, grid, start, stop):
    # PDD head bank: row block 0 is a full head, later blocks are offsets from it;
    # the step from grid[start] to grid[stop] takes the dt-weighted mean of the heads it spans
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    w = torch.tensor(dt, dtype=h.dtype, device=h.device) / sum(dt)
    with comfy.ops.CastBiasWeightContext(head, h, offloadable=True) as (weight, bias):
        rows = weight.reshape(len(grid) - 1, -1, weight.shape[1])
        brows = bias.reshape(len(grid) - 1, -1)
        first = max(start, 1)
        return nn.functional.linear(h, rows[0] + torch.einsum("n,noi->oi", w[first - start:], rows[first:stop]),
                                    brows[0] + torch.einsum("n,no->o", w[first - start:], brows[first:stop]))


class PackedLayout:
    """Static packed-sequence structure for one shape/conditioning signature."""

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]

        segments = [("text", text_len)]  # (kind, n_rows)
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]  # per segment: [n, 3] float64 (t, h, w)

        img_pos, img_update = [], []
        audio_pos, audio_update = [torch.zeros(0, dtype=torch.long)], [torch.zeros(0, dtype=torch.bool)]
        row = text_len

        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))
        # refs pack between text and the targets, so the target timeline starts after their spans
        cursor = float(text_len)
        for blk in refs or ():
            cursor += _ref_t_span(blk)

        if keyframes:
            # fl2va: keyframe cond rows right after text, sharing the target spatial grid;
            # anchors count from the target timeline origin, FRAME_RESCALE per pixel frame, 1.0 per audio latent frame
            for kf in keyframes:
                cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]
                video_latent = kf.get("latent")
                if video_latent is not None:
                    vt = video_latent.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    pos.append(_video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                audio_latent = kf.get("audio_latent")
                if audio_latent is not None:
                    rt = audio_latent.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(_audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    g = torch.empty(n, 3, dtype=torch.float64)
                    g[:, 0] = cursor
                    g[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(g)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    # the block's audio rows pack immediately before its video
                    # rows, both sharing the cursor origin
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(_video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        # target audio (none for the image model) then target video, always last
        if audio_t:
            segments.append(("audio", audio_t * 2))
            pos.append(_audio_grid(cursor, audio_t, *target_audio_w))
            audio_pos.append(torch.arange(row, row + audio_t * 2))
            audio_update.append(torch.ones(audio_t * 2, dtype=torch.bool))
            row += audio_t * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)  # [S, 3] float64
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        # contiguous segment table (start, stop, kind)
        # kinds: text / cond / cond_audio / ref_img / ref_audio / audio / video
        # the packed sequence is uniform per segment in (modality tag, timestep class),
        # except the text span (tag runs resolved at forward time from the presentation tags)
        seg_abs = []
        off = 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs
        try:
            import logging as _lg
            _by = {}
            for _k, _n in segments:
                _by[_k] = _by.get(_k, 0) + int(_n)
            _lg.info("[h3-pack] total=%d latent=(%d,%d,%d) text=%d audio_t=%s refs=%d %s",
                     off, int(latent_t), int(latent_h), int(latent_w), int(text_len),
                     audio_t, len(refs or ()),
                     " ".join("%s=%d" % (_k, _v) for _k, _v in sorted(_by.items())))
        except Exception:
            pass


class MiniMaxH3Model(nn.Module):
    def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2,
                 num_attention_heads=56, attention_head_dim=128, ffn_hidden_size=14336,
                 latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2), text_dim=5120,
                 timestep_input_dim=256, time_embed_hidden_size=5376, time_embed_dim=2688,
                 rope_inv_freq_len=16, norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5,
                 sigma_shift_video=12.0, sigma_shift_audio=3.0,
                 adaln_curve_grid=None, gate_compress=False, pdd_steps=1,
                 image_model=None, dtype=None, device=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.hidden_size = hidden_size
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = sigma_shift_video
        self.sigma_shift_audio = sigma_shift_audio
        self.use_adaln_curves = adaln_curve_grid is not None
        # curve-form checkpoints replace the time embedder and full-width adaln weights with a small shared basis of the time-embedding curve
        curve = {"apply_silu": not self.use_adaln_curves,
                 "adaln_dtype": torch.float32 if self.use_adaln_curves else dtype}
        video_patch_dim = latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.video_patch_proj = operations.Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        if audio_latents_dim is not None:
            self.audio_patch_proj = operations.Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        self.condition_proj = operations.Linear(text_dim, hidden_size, bias=True, dtype=dtype, device=device)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, dtype=torch.float32))
        else:
            self.time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim,
                                              dtype=torch.float32, device=device, operations=operations)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.empty(rope_inv_freq_len, dtype=torch.float32))
        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads,
                                          attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps,
                                          final_norm_eps, dtype=dtype, device=device, operations=operations)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                     time_embed_dim, norm_eps, qk_norm_eps, **curve, gate_compress=gate_compress,
                     dtype=dtype, device=device, operations=operations)
            for _ in range(num_layers)])
        self.final_layer = FinalLayer(hidden_size, time_embed_dim, video_patch_dim, audio_latents_dim,
                                      final_norm_eps, **curve, pdd_steps=pdd_steps, dtype=dtype, device=device, operations=operations)

    def preprocess_text_embeds(self, text_states):
        """[B, L, text_dim] Qwen states -> [B, L, hidden] refined text embeds."""
        if text_states.shape[-1] == self.hidden_size:
            return text_states
        return self.token_refiner(self.condition_proj(text_states[0])).unsqueeze(0)

    def rope_freqs(self, position_ids, device):
        # [S, 3] float64 -> [S, 96] fp32
        pos = position_ids.to(torch.float32).to(device)
        inv = comfy.model_management.cast_to(self.rope.inv_freq, device=device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)      # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)              # [S, 48]
        return torch.cat((half, half), dim=-1)                 # [S, 96]

    def _cond_video_rows(self, payload, device):
        """Concatenated visual condition rows (normalized latents -> patchified), with condition noise augmentation."""
        rows = []
        aug = payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)
        seed = int(payload.get("seed", 0))
        # every condition intentionally restarts the same RNG stream
        for z in payload.get("cond_video_latents", []):
            r = patchify_video(z.to(torch.float32), self.patch_size)
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _cond_audio_rows(self, payload, device):
        rows = []
        aug = payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP)
        seed = int(payload.get("seed", 0)) + 1
        for z in payload.get("cond_audio_latents", []):
            r = pack_audio(z.to(torch.float32))
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _embed_and_pack(self, video_x, audio_x, context, layout, payload, transformer_options):
        device = video_x.device
        dtype = context.dtype
        img_update = layout.img_update.to(device)
        audio_update = layout.audio_update.to(device)
        video_rows = patchify_video(video_x.to(torch.float32), self.patch_size)
        cond_video_rows = self._cond_video_rows(payload, device)

        all_video_rows = video_rows
        if cond_video_rows is not None:
            all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
            all_video_rows[~img_update] = cond_video_rows
            all_video_rows[img_update] = video_rows
        video_embed = self.video_patch_proj(all_video_rows).to(dtype)

        if audio_x is not None:
            audio_rows = pack_audio(audio_x.to(torch.float32))
            cond_audio_rows = self._cond_audio_rows(payload, device)
            all_audio_rows = audio_rows
            if cond_audio_rows is not None:
                all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
                all_audio_rows[~audio_update] = cond_audio_rows
                all_audio_rows[audio_update] = audio_rows
            audio_embed = self.audio_patch_proj(all_audio_rows).to(dtype)
        text_states = context[0]
        if text_states.shape[-1] != self.hidden_size:
            text_states = self.token_refiner(self.condition_proj(text_states),
                                             transformer_options=transformer_options)

        # segments are contiguous: assemble by slices, embed rows follow segment order
        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:  # ref_audio / audio
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n
        return h

    def _time_embedding(self, unique_t, device, dtype):
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if self.use_adaln_curves:
            # adaln projections consume interpolated coordinates of the time-embedding curve
            table = comfy.model_management.cast_to(self.adaln_t_table, device=device)
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)     # t in [0,1] -> fractional grid index, out-of-range t clamps to the curve ends
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)   # lower grid row, max-clamp keeps t=1.0 on the last interval instead of reading past the table
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))  # blend the two rows by the fractional part
        return self.time_embedder(t_vals).to(dtype)

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        device = h.device
        # rotation table computed once per forward, consumed by the kitchen split-half rope
        rope_freqs = rope_rotation_table(self.rope_freqs(layout.position_ids, device), h.dtype)

        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        # 二采（late-refiner）：块区间/刷新区间/切换点均由 ctx 决定
        ctx = _LATE_REFINER_CTX
        step = int(ctx["step"]) if ctx is not None else 0
        has_h = bool(ctx is not None and ctx.get("h") is not None)
        refresh_every = int(ctx.get("refresh_every") or 0) if ctx is not None else 0
        refresh_steps = (ctx.get("refresh_steps") or set()) if ctx is not None else set()
        switch_step = int(ctx.get("switch_step") or 0) if ctx is not None else 0
        switch_block = int(ctx.get("switch_block") or 0) if ctx is not None else 0
        in_low = bool(has_h and switch_step > 0 and step > switch_step
                      and ctx.get("h2") is not None)
        at_switch = bool(has_h and switch_step > 0 and step == switch_step)
        do_refresh = bool(has_h and not in_low and not at_switch
                          and ((refresh_every > 0 and step > 0 and step % refresh_every == 0)
                               or (step in refresh_steps)))
        resume = has_h and not do_refresh and not in_low
        capture = ctx is not None and not in_low and (not resume or do_refresh)
        if in_low:
            start = switch_block
        elif resume:
            start = int(ctx["start"])
        else:
            start = 0
        blocks = list(self.blocks)
        end = int(ctx["end"]) if (resume or in_low) else len(blocks) - 1
        if in_low:
            h = ctx["h2"].to(device=device, dtype=h.dtype, non_blocking=False)
        elif resume:
            # the blocks mutate their input in place, so every step gets its own copy
            h = ctx["h"].to(device=device, dtype=h.dtype, non_blocking=False)
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(blocks[start:end + 1], device, transformer_options)
        for j, block in enumerate(blocks[start:end + 1]):
            i = start + j
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            if capture and i == int(ctx["start"]):
                # input to the first late block, from a full forward
                ctx["h"] = h.detach().to("cpu", copy=True)
                _LATE_REFINER_LOG.info("[late-refiner] captured block %d input %s (refresh=%s)",
                                       i, tuple(ctx["h"].shape), do_refresh)
            if at_switch and i == switch_block:
                # fresh h at the range switch: computed from the current latent by blocks start..switch_block-1
                ctx["h2"] = h.detach().to("cpu", copy=True)
                _LATE_REFINER_LOG.info("[late-refiner] switch capture block %d at step %d",
                                       i, step)
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return {"img": block(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                         transformer_options=args["transformer_options"], attention=args.get("attention"))}
                h = blocks_replace[("double_block", i)](
                    {"img": h, "t_emb": t_emb, "mod_segments": mod_segments, "rope_freqs": rope_freqs,
                     "layout": layout, "transformer_options": transformer_options},
                    {"original_block": block_wrap})["img"]
            else:
                h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        if ctx is not None:
            ctx["step"] += 1
            if ctx["step"] == 2 and not do_refresh:
                _LATE_REFINER_LOG.info("[late-refiner] step 2+: blocks %d-%d only (h from step 1)",
                                       start, end)
        return h

    def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
        # the sampler carries the audio as (sigma_v / sigma_a) * x_audio; undo it outside
        # the wrappers so they and the network see the stream's own latent and velocity
        scale = float((minimax_payload or {}).get("audio_scale", 1.0))
        audio_src = x[1]
        if scale != 1.0:
            shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
            shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
            sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
            sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
            carry = (sigma_a / sigma_v).to(audio_src.dtype)
            x = [x[0], audio_src * carry]

        compile_allocations = comfy.model_prefetch.malloc_graph_enabled(x[0].device)
        if compile_allocations:
            out = [torch.empty_like(x[0]), torch.empty_like(x[1])]
            comfy.model_prefetch.malloc_graph_begin(x[0].device)
        graph_out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, minimax_payload=minimax_payload,
                  denoise_mask=denoise_mask, audio_denoise_mask=audio_denoise_mask, **kwargs)
        if compile_allocations:
            out[0].copy_(graph_out[0])
            out[1].copy_(graph_out[1])
            del graph_out
            comfy.model_prefetch.malloc_graph_end()
        else:
            out = graph_out

        # Masked rows predict at mask * sigma; scale their velocity to match the outer x0 conversion.
        if denoise_mask is not None:
            out[0] = out[0] * denoise_mask
        if audio_denoise_mask is not None:
            out[1] = out[1] * audio_denoise_mask

        if scale != 1.0:
            # d/d(sigma_v) of the carried variable
            out[1] = ((1.0 - scale) * (audio_src * carry)
                      + (1.0 + (scale - 1.0) * sigma_a).to(out[1].dtype) * out[1])
        return out

    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
        video_x, audio_x = x[0], x[1]
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, self.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = minimax_payload or {}
        device = video_x.device
        dtype = context.dtype  # compute dtype

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]
        # extra_conds prebuilds the layout once per sampling run
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                                  keyframes=payload.get("keyframes"),
                                  refs=payload.get("refs"))

        transformer_options["minimax_h3_layout"] = layout   # segment spans for attention patches

        # model_base passes model_sampling.timestep(sigma) = sigma * 1000
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))

        # distinct timesteps are known analytically: text/pad follow video, cond rows pin near 1
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}

        # masked rows run at their own strength: mask value m puts a row at sigma = m * sigma_stream,
        # so its label is 1 - m * sigma, clamped at the cond timestep for fully preserved rows
        t_pin_v = max(t_v, VISUAL_COND_TIMESTEP)
        t_pin_a = max(t_a, AUDIO_COND_TIMESTEP)
        video_rows_t = None
        audio_rows_t = None
        if denoise_mask is not None:
            m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
                if rows_t.unique().numel() == 1:
                    seg_t["video"] = float(rows_t[0])
                else:
                    video_rows_t = rows_t
        if audio_denoise_mask is not None:
            m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
            if not bool((m >= 1.0 - 1e-3).all()):
                sigma_a = 1.0 - t_a
                rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)
                if rows_t.unique().numel() == 1:
                    seg_t["audio"] = float(rows_t[0])
                else:
                    audio_rows_t = rows_t

        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments}
                          | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set())
                          | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}

        def rows_to_mod_index(rows_t, tag):
            # per-row timestep values -> per-row mod-row indices into the t_emb table
            levels = rows_t.unique()
            base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()],
                                dtype=torch.long, device=rows_t.device)
            return base[torch.searchsorted(levels, rows_t)]

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            elif kind == "video" and video_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(video_rows_t, SEG_TAG[kind])))
            elif kind == "audio" and audio_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(audio_rows_t, SEG_TAG[kind])))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        h = self._embed_and_pack(video_x, audio_x, context, layout, payload, transformer_options)
        t_emb = self._time_embedding(unique_t, device, dtype)
        h = self._run_blocks(h, t_emb, mod_segments, layout, transformer_options)

        # target streams are single contiguous segments (audio then video, last two)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        if video_rows_t is not None:
            video_seg = (va, vb, rows_to_mod_index(video_rows_t, 0) // 3)
        else:
            video_seg = (va, vb, t_row[seg_t["video"]])
        if audio_rows_t is not None:
            audio_seg = (aa, ab, rows_to_mod_index(audio_rows_t, 0) // 3)
        else:
            audio_seg = (aa, ab, t_row[seg_t["audio"]])
        grids = (pdd_grid(self.final_layer.pdd_steps, shift_v), pdd_grid(self.final_layer.pdd_steps, shift_a))
        v, a = self.final_layer(h, t_emb, video_seg, audio_seg, sigma_v, transformer_options.get("sample_sigmas"), grids)

        video_out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = unpack_audio(a)

        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]


class MiniMaxH3ImageModel(MiniMaxH3Model):
    """MiniMax-H3-Image: the H3 DiT without the audio stream, denoising one latent frame.

    Packed sequence [text | reference images | target image]. The checkpoint's PDD head bank is distilled on
    its own sigma grid (pdd_sigmas) instead of the video models' shifted uniform grid.
    """

    def __init__(self, pdd_sigmas, pdd_steps=1, **kwargs):
        super().__init__(audio_latents_dim=None, pdd_steps=pdd_steps, **kwargs)
        self.pdd_sigmas = [float(s) for s in pdd_sigmas]

    def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        compile_allocations = comfy.model_prefetch.malloc_graph_enabled(x.device)
        if compile_allocations:
            out = torch.empty_like(x)
            comfy.model_prefetch.malloc_graph_begin(x.device)
        graph_out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
        if not compile_allocations:
            return graph_out
        out.copy_(graph_out)
        del graph_out
        comfy.model_prefetch.malloc_graph_end()
        return out

    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        orig_h, orig_w = x.shape[3], x.shape[4]
        x = comfy.ldm.common_dit.pad_to_patch_size(x, self.patch_size)
        if x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = minimax_payload or {}
        device = x.device
        dtype = context.dtype

        latent_t, lat_h, lat_w = x.shape[2], x.shape[3], x.shape[4]
        text_len = context.shape[1]
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, 0):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, 0, refs=payload.get("refs"))
        transformer_options["minimax_h3_layout"] = layout

        # model_base passes sigma * 1000; text follows the target, reference rows pin near 1
        sigma = float(timestep.flatten()[0]) / 1000.0
        t = 1.0 - sigma
        seg_t = {"text": t, "video": t, "ref_img": max(t, VISUAL_COND_TIMESTEP)}
        unique_t = sorted({seg_t[k] for _, _, k in layout.segments})
        t_row = {v: i for i, v in enumerate(unique_t)}

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        h = self._embed_and_pack(x, None, context, layout, payload, transformer_options)
        t_emb = self._time_embedding(unique_t, device, dtype)
        h = self._run_blocks(h, t_emb, mod_segments, layout, transformer_options)

        va, vb, _ = layout.segments[-1]  # the target image is the last segment
        v, = self.final_layer(h, t_emb, (va, vb, t_row[t]), None, sigma, transformer_options.get("sample_sigmas"), (self.pdd_sigmas,))
        out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        return -out[:, :, :, :orig_h, :orig_w].to(x.dtype)
