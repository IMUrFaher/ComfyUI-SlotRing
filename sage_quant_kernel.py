"""Fused convrot(128) + int8 quantization, bit-identical to the Python path.

The Python reference (overlay `_sage_convrot` + `_sage_pack_q`) does ~27
elementwise passes over an fp32 copy of each chunk. This kernel does the whole
thing in registers per row: read 128 bf16, sign-flip, stage-0 pair combine,
five butterfly stages on the 32-axis, scale by 1/sqrt(32), row absmax, rint.

Same arithmetic in the same order in fp32 => same int8 codes (verified by
sage_kernel_test.py against the Python path).
"""
import torch
import triton
import triton.language as tl

SIGNS = (0x1035997B, 0x8087F5EE, 0xEE2E4E1A, 0x71132418)
ROT = 0.1767766952966369  # 1/sqrt(32)


def sign_bits():
    """128 sign flags, 1 = negate (matches _sage_sign_table)."""
    out = []
    for lane in range(32):
        bits = SIGNS[lane // 8]
        for c in range(4):
            out.append(((bits >> (4 * (lane % 8) + c)) & 1) ^ 1)
    return torch.tensor(out, dtype=torch.int8)


@triton.jit
def _butterfly_axis32(v, BM: tl.constexpr):
    """v: [BM, 32, 4] fp32. Five radix-2 stages on the 32 axis, Python order."""
    # bit = 1
    t = tl.reshape(v, (BM, 16, 2, 1, 4))
    t = tl.permute(t, (0, 1, 3, 4, 2))
    lo, hi = tl.split(t)
    o = tl.join(lo + hi, lo - hi)
    v = tl.reshape(tl.permute(o, (0, 1, 4, 2, 3)), (BM, 32, 4))
    # bit = 2
    t = tl.reshape(v, (BM, 8, 2, 2, 4))
    t = tl.permute(t, (0, 1, 3, 4, 2))
    lo, hi = tl.split(t)
    o = tl.join(lo + hi, lo - hi)
    v = tl.reshape(tl.permute(o, (0, 1, 4, 2, 3)), (BM, 32, 4))
    # bit = 4
    t = tl.reshape(v, (BM, 4, 2, 4, 4))
    t = tl.permute(t, (0, 1, 3, 4, 2))
    lo, hi = tl.split(t)
    o = tl.join(lo + hi, lo - hi)
    v = tl.reshape(tl.permute(o, (0, 1, 4, 2, 3)), (BM, 32, 4))
    # bit = 8
    t = tl.reshape(v, (BM, 2, 2, 8, 4))
    t = tl.permute(t, (0, 1, 3, 4, 2))
    lo, hi = tl.split(t)
    o = tl.join(lo + hi, lo - hi)
    v = tl.reshape(tl.permute(o, (0, 1, 4, 2, 3)), (BM, 32, 4))
    # bit = 16
    t = tl.reshape(v, (BM, 1, 2, 16, 4))
    t = tl.permute(t, (0, 1, 3, 4, 2))
    lo, hi = tl.split(t)
    o = tl.join(lo + hi, lo - hi)
    v = tl.reshape(tl.permute(o, (0, 1, 4, 2, 3)), (BM, 32, 4))
    return v


@triton.jit
def _convrot_rows(v, BM: tl.constexpr):
    """[BM,128] fp32 -> rotated [BM,128] fp32 (before the 1/sqrt(32) factor)."""
    v3 = tl.reshape(v, (BM, 32, 4))
    p = tl.reshape(v3, (BM, 32, 2, 2))
    e0, e1 = tl.split(p)               # channel pair elements
    sm = e0 + e1                       # s0 = (c0+c1), s1 = (c2+c3)
    df = e0 - e1                       # d0 = (c0-c1), d1 = (c2-c3)
    a0, a2 = tl.split(sm)
    a1, a3 = tl.split(df)
    b0 = (a0 + a2) * 0.5
    b1 = (a1 + a3) * 0.5
    b2 = (a0 - a2) * 0.5
    b3 = (a1 - a3) * 0.5
    j = tl.join(tl.join(b0, b1), tl.join(b2, b3))   # [BM,32,2,2]
    v = tl.reshape(tl.permute(j, (0, 1, 3, 2)), (BM, 32, 4))
    v = _butterfly_axis32(v, BM)
    return tl.reshape(v, (BM, 128))


@triton.jit
def amax_kernel(X, A, SIG, M, BLOCK_M: tl.constexpr):
    """rotated row absmax (fp32). scale 由 torch 算：amax/127.0 + 1e-7。"""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m = rows < M
    c = tl.arange(0, 128)
    v = tl.load(X + rows[:, None] * 128 + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    sg = tl.load(SIG + c).to(tl.int1)
    v = tl.where(sg[None, :], -v, v)
    r = _convrot_rows(v, BLOCK_M) * 0.1767766952966369
    tl.store(A + rows, tl.max(tl.abs(r), axis=1), mask=m)


@triton.jit
def quant_kernel(X, S, Q, SIG, M, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m = rows < M
    c = tl.arange(0, 128)
    v = tl.load(X + rows[:, None] * 128 + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    sg = tl.load(SIG + c).to(tl.int1)
    v = tl.where(sg[None, :], -v, v)
    r = _convrot_rows(v, BLOCK_M) * 0.1767766952966369
    y = tl.math.div_rn(r, tl.load(S + rows, mask=m)[:, None])
    fl = tl.floor(y)
    fr = y - fl
    odd = (fl - 2.0 * tl.floor(fl * 0.5)) != 0.0
    up = (fr > 0.5) | ((fr == 0.5) & odd)      # tie -> 进到偶数（torch.round）
    q = tl.maximum(tl.minimum(fl + tl.where(up, 1.0, 0.0), 127.0), -128.0)
    tl.store(Q + rows[:, None] * 128 + c[None, :], q.to(tl.int8), mask=m[:, None])


def quant_q(x, block_m=16):
    """x [..., 128] bf16 -> (int8 same shape, float32 scale [...])"""
    shape = x.shape
    M = 1
    for d in shape[:-1]:
        M *= d
    xv = x.reshape(M, 128).contiguous()
    sig = sign_bits().to(x.device)
    a = torch.empty((M,), dtype=torch.float32, device=x.device)
    amax_kernel[(triton.cdiv(M, block_m),)](xv, a, sig, M, BLOCK_M=block_m)
    s = a / 127.0 + 1e-7          # 与参考逐位一致的 torch 算法
    q = torch.empty((M, 128), dtype=torch.int8, device=x.device)
    quant_kernel[(triton.cdiv(M, block_m),)](xv, s, q, sig, M, BLOCK_M=block_m)
    return q.reshape(shape), s.reshape(shape[:-1])


@triton.jit
def y_only_kernel(X, S, Y, SIG, M, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m = rows < M
    c = tl.arange(0, 128)
    v = tl.load(X + rows[:, None] * 128 + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    sg = tl.load(SIG + c).to(tl.int1)
    v = tl.where(sg[None, :], -v, v)
    r = _convrot_rows(v, BLOCK_M) * 0.1767766952966369
    y = tl.math.div_rn(r, tl.load(S + rows, mask=m)[:, None])
    tl.store(Y + rows[:, None] * 128 + c[None, :], y, mask=m[:, None])


def y_only(x, s, block_m=16):
    M = 1
    for d in x.shape[:-1]:
        M *= d
    xv = x.reshape(M, 128).contiguous()
    y = torch.empty((M, 128), dtype=torch.float32, device=x.device)
    sig = sign_bits().to(x.device)
    y_only_kernel[(triton.cdiv(M, block_m),)](xv, s.reshape(-1), y, sig, M, BLOCK_M=block_m)
    return y.reshape(x.shape)


@triton.jit
def _rot_rows_strided(X, base, H, c, offs, SIG):
    """load 16 rows of one head: X[base + i*H*128 + h*128 + c]"""
    raise NotImplementedError


@triton.jit
def k_amax_kernel(X, A, SIG, N, H, GSTRIDE: tl.constexpr, NG, BLOCK_G: tl.constexpr):
    """X [N,H,128] -> A [H, NG] per-(16-key group, head) absmax of the rotation."""
    g = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, 16)
    c = tl.arange(0, 128)
    rows = g * 16 + i
    msk = rows < N
    sg = tl.load(SIG + c).to(tl.int1)
    ptr = X + (rows[:, None] * H + h) * 128 + c[None, :]
    v = tl.load(ptr, mask=msk[:, None], other=0.0).to(tl.float32)
    v = tl.where(sg[None, :], -v, v)
    r = _convrot_rows(v, 16) * 0.1767766952966369
    tl.store(A + h * NG + g, tl.max(tl.abs(r)), mask=(g < NG))


@triton.jit
def k_quant_kernel(X, S, O, SIG, N, H, SSTRIDE, OFF, NG, BLOCK_G: tl.constexpr):
    g = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, 16)
    c = tl.arange(0, 128)
    rows = g * 16 + i
    msk = rows < N
    sg = tl.load(SIG + c).to(tl.int1)
    v = tl.load(X + (rows[:, None] * H + h) * 128 + c[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
    v = tl.where(sg[None, :], -v, v)
    r = _convrot_rows(v, 16) * 0.1767766952966369
    s = tl.load(S + h * NG + g)
    y = tl.math.div_rn(r, s)
    fl = tl.floor(y)
    fr = y - fl
    odd = (fl - 2.0 * tl.floor(fl * 0.5)) != 0.0
    up = (fr > 0.5) | ((fr == 0.5) & odd)
    q = tl.maximum(tl.minimum(fl + tl.where(up, 1.0, 0.0), 127.0), -128.0)
    # O layout [1, H, S, 128]
    tl.store(O + (h * SSTRIDE + OFF + rows[:, None]) * 128 + c[None, :],
             q.to(tl.int8), mask=msk[:, None])


def pack_k(kc, out8, outs, off):
    """kc [n,H,128] bf16 -> k8 [1,H,s,128] + scale [1,H,pad/16], same as Python path."""
    n, H, D = kc.shape
    assert D == 128 and off % 16 == 0
    SSTRIDE = out8.shape[2]
    NG = outs.shape[2]
    g0 = off // 16
    ng = (n + 15) // 16
    sig = sign_bits().to(kc.device)
    a = torch.empty((H, NG), dtype=torch.float32, device=kc.device)
    x = kc.contiguous()
    k_amax_kernel[(ng, H)](x, a, sig, n, H, GSTRIDE=16, NG=NG, BLOCK_G=16)
    # kernel 的组号是块内局部下标 0..ng-1，写回 outs 时才加 g0
    s = a[:, :ng] / 127.0 + 1e-7
    # quant kernel 的组号同为块内局部下标，所以直接用 [H, ng] 的 s（行距 = ng）
    k_quant_kernel[(ng, H)](x, s, out8, sig, n, H, SSTRIDE, off, ng, BLOCK_G=16)
    outs[0, :, g0:g0 + ng].copy_(s)
