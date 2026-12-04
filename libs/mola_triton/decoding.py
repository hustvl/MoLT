"""Inference kernels for single-token MoLT attention and Memory KV."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice


def can_use_cached_attention(q, k, v, positions, depth_kv=()):
    tensors = (q, k, v, *(x for slot in depth_kv for x in slot))
    return (
        not torch.is_grad_enabled()
        and q.is_cuda and torch.version.hip is None
        and q.ndim == 4 and q.shape[1] == 1
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] in (8, 16, 32, 64, 128)
        and k.shape == v.shape and k.shape[0] == q.shape[0]
        and k.shape[-1] == q.shape[-1] and q.shape[2] % k.shape[2] == 0
        and positions.shape == (1,) and positions.device == q.device
        and positions.dtype in (torch.int32, torch.int64)
        and all(x.device == q.device and x.dtype == q.dtype and x.stride(-1) == 1
                for x in tensors)
        and all(x.shape == (q.shape[0], 1, k.shape[2], q.shape[-1])
                for slot in depth_kv for x in slot)
        and torch.cuda.get_device_capability(q.device)[0] >= 8
    )


@triton.jit(do_not_specialize=["T", "qb", "qh", "kb", "kt", "kh", "vb", "vt", "vh"])
def _cached_joint(Q, K, V, Pos, DK, DV, Part, Lse, Out,
                  T, L: tl.constexpr, H: tl.constexpr, G: tl.constexpr,
                  D: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr,
                  STRICT: tl.constexpr, qb, qh, kb, kt, kh, vb, vt, vh,
                  ds, vs):
    split, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n, d = split * BLOCK + tl.arange(0, BLOCK), tl.arange(0, D)
    kvh = h // G
    q = tl.load(Q + b * qb + h * qh + d).to(tl.float32)
    seq = n < T
    pos = tl.load(Pos)
    visible = seq & (n < pos if STRICT else n <= pos)
    k = tl.load(K + b * kb + n[:, None] * kt + kvh * kh + d[None, :],
                mask=seq[:, None], other=0).to(tl.float32)
    v = tl.load(V + b * vb + n[:, None] * vt + kvh * vh + d[None, :],
                mask=seq[:, None], other=0).to(tl.float32)
    if L > 0:
        dep = (n >= T) & (n < T + L)
        kaddr = tl.full((BLOCK,), 0, tl.int64)
        vaddr = tl.full((BLOCK,), 0, tl.int64)
        # Preserve every slot, including aliases, without stacking or copying.
        for j in tl.static_range(L):
            kaddr = tl.where(n == T + j,
                            (DK[j] + b * ds[2 * j] + kvh * ds[2 * j + 1]).to(tl.int64), kaddr)
            vaddr = tl.where(n == T + j,
                            (DV[j] + b * vs[2 * j] + kvh * vs[2 * j + 1]).to(tl.int64), vaddr)
        k += tl.load(kaddr[:, None].to(tl.pointer_type(Q.dtype.element_ty)) + d[None, :],
                     mask=dep[:, None], other=0).to(tl.float32)
        v += tl.load(vaddr[:, None].to(tl.pointer_type(Q.dtype.element_ty)) + d[None, :],
                     mask=dep[:, None], other=0).to(tl.float32)
        visible = visible | dep
    scores = tl.sum(k * q[None, :], 1) * (D ** -0.5)
    scores = tl.where(visible, scores, -float("inf"))
    m = tl.max(scores, 0)
    m = tl.where(m == -float("inf"), 0., m)
    p = tl.exp(scores - m)
    z = tl.sum(p, 0)
    out = tl.sum(p[:, None] * v, 0) / tl.where(z > 0, z, 1.)
    if SPLITS == 1:
        tl.store(Out + (b * H + h) * D + d, out)
    else:
        tl.store(Part + ((b * H + h) * SPLITS + split) * D + d, out)
        tl.store(Lse + (b * H + h) * SPLITS + split, m + tl.log(z))


@triton.jit
def _merge(Part, Lse, Out, D: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    s, d = tl.arange(0, BLOCK), tl.arange(0, D)
    lse = tl.load(Lse + h * SPLITS + s, mask=s < SPLITS, other=-float("inf"))
    m = tl.max(lse, 0)
    m = tl.where(m == -float("inf"), 0., m)
    weights = tl.exp(lse - m)
    z = tl.sum(weights, 0)
    values = tl.load(Part + (h * SPLITS + s[:, None]) * D + d[None, :],
                     mask=(s < SPLITS)[:, None], other=0.)
    out = tl.sum(weights[:, None] * values, 0) / tl.where(z > 0, z, 1.)
    tl.store(Out + h * D + d, out)


def cached_attention(q, k, v, positions, *, strict=False, depth_kv=(), workspace=None):
    """One softmax over contiguous-prefix sequence KV and original depth slots."""
    batch, _, heads, dim = q.shape
    length, slots, block = k.shape[1], len(depth_kv), 256
    if length + slots == 0:
        return torch.zeros_like(q)
    splits = triton.cdiv(length + slots, block)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    part = lse = out
    if splits > 1:
        key = (q.device, torch.cuda.current_stream(q.device).cuda_stream,
               batch, heads, splits, dim)
        saved = None if workspace is None else workspace.get(key)
        if saved is None:
            part = torch.empty((batch, heads, splits, dim), device=q.device, dtype=torch.float32)
            lse = torch.empty((batch, heads, splits), device=q.device, dtype=torch.float32)
            if workspace is not None:
                workspace[key] = (part, lse)
        else:
            part, lse = saved
    dk, dv = tuple(k for k, _ in depth_kv), tuple(v for _, v in depth_kv)
    ds = tuple(s for x in dk for s in (x.stride(0), x.stride(2)))
    vs = tuple(s for x in dv for s in (x.stride(0), x.stride(2)))
    _cached_joint[(splits, heads, batch)](
        q, k, v, positions, dk, dv, part, lse, out,
        length, slots, heads, heads // k.shape[2], dim, splits, block, strict,
        q.stride(0), q.stride(2), *k.stride()[:3], *v.stride()[:3], ds, vs, num_warps=4)
    if splits > 1:
        _merge[(batch * heads,)](part, lse, out, dim, splits, triton.next_power_of_2(splits))
    return out


@triton.jit
def _memory_norm_rope(K, Gain, InvFreq, Pos, Out,
                      K_BATCH: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
                      NORMALIZE: tl.constexpr, EPS: tl.constexpr, LAYERS: tl.constexpr):
    b, head = tl.program_id(0), tl.program_id(1)
    layer, h = head // HEADS, head % HEADS
    d = tl.arange(0, DIM)
    value = tl.load(K + b * K_BATCH + (layer * 2 * HEADS + h) * DIM + d).to(tl.float32)
    if NORMALIZE:
        value *= tl.rsqrt(tl.sum(value * value, 0) / DIM + EPS)
        value *= tl.load(Gain + layer * DIM + d).to(tl.float32)
        # Match RMSNorm's BF16/FP16 rounding before FP32 RoPE.
        value = value.to(K.dtype.element_ty).to(tl.float32)
    half = DIM // 2
    partner = tl.where(d < half, d + half, d - half)
    rotated = tl.gather(value, partner, axis=0)
    rotated = tl.where(d < half, -rotated, rotated)
    frequency = tl.load(InvFreq + d % half)
    angle = tl.load(Pos).to(tl.float32) * frequency
    value = value * libdevice.cos(angle) + rotated * libdevice.sin(angle)
    tl.store(Out + (b * LAYERS * HEADS + head) * DIM + d, value)


def grouped_memory_kv(source, positions, weight, gain, inv_freq, *, heads, dim, eps):
    """Packed independent readers share one GEMM and one K postprocessing launch."""
    projected = F.linear(source, weight)
    layers = weight.shape[0] // (2 * heads * dim)
    keys = torch.empty((source.shape[0], 1, layers, heads, dim),
                       device=source.device, dtype=source.dtype)
    _memory_norm_rope[(source.shape[0], layers * heads)](
        projected, projected if gain is None else gain, inv_freq, positions, keys,
        projected.stride(0), heads, dim, gain is not None, eps, layers,
        num_warps=4, enable_fp_fusion=False)
    values = projected.view(source.shape[0], 1, layers, 2, heads, dim)[:, :, :, 1]
    return list(zip(keys.unbind(2), values.unbind(2)))
