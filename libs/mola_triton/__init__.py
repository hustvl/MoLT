"""MoLA for aligned prefill and single-token cached decoding.

PyTorch FlashAttention handles the sequence. Triton merges the depth slots
into the same softmax and adds their gradients to the FlashAttention backward.
Inference kernels also read cached KV directly and group Memory KV projections.
"""

import torch
import triton
import triton.language as tl

from .decoding import can_use_cached_attention, cached_attention, grouped_memory_kv


_FLASH_AVAILABLE = getattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)()


def can_use_flash_mola(q, k, v):
    """Whether the model can use this kernel for aligned sequence attention."""
    return (
        _FLASH_AVAILABLE
        and q.is_cuda
        and torch.version.hip is None
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[1] == k.shape[1] > 0
        and q.shape[-1] in (8, 16, 32, 64, 128)
        and q.shape[2] % k.shape[2] == 0
        and q.shape[2] // k.shape[2] in (1, 2, 4, 8, 16, 32)
        and k.stride(-1) == v.stride(-1) == 1
        and torch.cuda.get_device_capability(q.device)[0] >= 8
    )


@triton.jit
def _depth_merge_fwd(
    q, seq_out, seq_lse, depth_k, depth_v, out, joint_lse,
    N, T, L, scale,
    s_qb, s_qt, s_qh,
    s_sb, s_st, s_sh,
    s_lb, s_lh,
    s_kb, s_kt, s_kl, s_kh,
    G: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    hkv = tl.program_id(1)
    rows = tl.arange(0, BLOCK_T * G)
    token = tl.program_id(0) * BLOCK_T + rows // G
    valid = token < N
    b, t = token // T, token % T
    head = hkv * G + rows % G
    d = tl.arange(0, D)

    q_row = (b * s_qb + t * s_qt + head * s_qh)[:, None] + d[None, :]
    qv = tl.load(q + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
    o = tl.load(seq_out + (b * s_sb + t * s_st + head * s_sh)[:, None] + d[None, :],
                mask=valid[:, None], other=0.0).to(tl.float32)
    lse_row = b * s_lb + head * s_lh + t
    m = tl.load(seq_lse + lse_row, mask=valid, other=0.0)
    acc = tl.full([BLOCK_T * G], 1.0, tl.float32)
    slot_row = b * s_kb + t * s_kt + hkv * s_kh
    for slot in range(L):
        kv_row = (slot_row + slot * s_kl)[:, None] + d[None, :]
        k_slot = tl.load(depth_k + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
        v_slot = tl.load(depth_v + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
        score = tl.sum(qv * k_slot, axis=1) * scale
        m_new = tl.maximum(m, score)
        keep, add = tl.exp(m - m_new), tl.exp(score - m_new)
        acc = acc * keep + add
        o = o * keep[:, None] + add[:, None] * v_slot
        m = m_new
    tl.store(out + q_row, (o / acc[:, None]).to(out.dtype.element_ty), mask=valid[:, None])
    tl.store(joint_lse + lse_row, m + tl.log(acc), mask=valid)


@triton.jit
def _depth_merge_bwd(
    q, depth_k, depth_v, out, grad_out, joint_lse, dq_seq, dq, d_depth_k, d_depth_v,
    N, T, L, scale,
    s_qb, s_qt, s_qh,
    s_lb, s_lh,
    s_kb, s_kt, s_kl, s_kh,
    s_db, s_dt, s_dh,
    G: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    hkv = tl.program_id(1)
    rows = tl.arange(0, BLOCK_T * G)
    token = tl.program_id(0) * BLOCK_T + rows // G
    valid = token < N
    b, t = token // T, token % T
    head = hkv * G + rows % G
    d = tl.arange(0, D)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_valid = tokens < N

    q_row = (b * s_qb + t * s_qt + head * s_qh)[:, None] + d[None, :]
    qv = tl.load(q + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
    do = tl.load(grad_out + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(do * tl.load(out + q_row, mask=valid[:, None], other=0.0).to(tl.float32), axis=1)
    lse = tl.load(joint_lse + b * s_lb + head * s_lh + t, mask=valid, other=0.0)
    slot_row = b * s_kb + t * s_kt + hkv * s_kh
    slot_token = (tokens // T) * s_kb + (tokens % T) * s_kt + hkv * s_kh
    dq_acc = tl.zeros([BLOCK_T * G, D], dtype=tl.float32)
    for slot in range(L):
        kv_row = (slot_row + slot * s_kl)[:, None] + d[None, :]
        k_slot = tl.load(depth_k + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
        v_slot = tl.load(depth_v + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
        prob = tl.exp(tl.sum(qv * k_slot, axis=1) * scale - lse)
        d_score = prob * (tl.sum(do * v_slot, axis=1) - delta)
        dq_acc += d_score[:, None] * k_slot
        dk = tl.sum(tl.reshape(d_score[:, None] * qv, (BLOCK_T, G, D)), axis=1) * scale
        dv = tl.sum(tl.reshape(prob[:, None] * do, (BLOCK_T, G, D)), axis=1)
        kv_token = (slot_token + slot * s_kl)[:, None] + d[None, :]
        tl.store(d_depth_k + kv_token, dk.to(d_depth_k.dtype.element_ty), mask=token_valid[:, None])
        tl.store(d_depth_v + kv_token, dv.to(d_depth_v.dtype.element_ty), mask=token_valid[:, None])
    seq_row = (b * s_db + t * s_dt + head * s_dh)[:, None] + d[None, :]
    dq_total = tl.load(dq_seq + seq_row, mask=valid[:, None], other=0.0).to(tl.float32) + dq_acc * scale
    tl.store(dq + q_row, dq_total.to(dq.dtype.element_ty), mask=valid[:, None])


def _launch(q, depth_k, lse):
    b, t, heads, dim = q.shape
    slots, kv_heads = depth_k.shape[2:4]
    group = heads // kv_heads
    block_t = max(1, 32 // group)
    grid = (triton.cdiv(b * t, block_t), kv_heads)
    sizes = (b * t, t, slots, dim ** -0.5)
    strides = (*q.stride()[:3], *lse.stride()[:2], *depth_k.stride()[:4])
    meta = dict(G=group, D=dim, BLOCK_T=block_t, num_warps=4)
    return grid, sizes, strides, meta


class _FlashMoLA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, depth_k, depth_v):
        q, depth_k, depth_v = q.contiguous(), depth_k.contiguous(), depth_v.contiguous()
        flash = torch.ops.aten._scaled_dot_product_flash_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            0.0, True, False, scale=q.shape[-1] ** -0.5,
        )
        seq_out, seq_lse = flash[:2]
        out, joint_lse = torch.empty_like(q), torch.empty_like(seq_lse)
        grid, sizes, strides, meta = _launch(q, depth_k, seq_lse)
        _depth_merge_fwd[grid](
            q, seq_out, seq_lse, depth_k, depth_v, out, joint_lse, *sizes,
            *strides[:3], seq_out.stride(0), seq_out.stride(2), seq_out.stride(1),
            *strides[3:], **meta,
        )
        cum_q, cum_k, max_q, max_k, seed, offset = flash[2:8]
        ctx.save_for_backward(q, k, v, depth_k, depth_v, out, joint_lse, cum_q, cum_k, seed, offset)
        ctx.max_qk = (max_q, max_k)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, depth_k, depth_v, out, joint_lse, cum_q, cum_k, seed, offset = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        # Joint output and LSE make the FlashAttention backward use the shared softmax.
        dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            grad_out.transpose(1, 2), q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            out.transpose(1, 2), joint_lse, cum_q, cum_k, *ctx.max_qk, 0.0, True, seed, offset,
            scale=q.shape[-1] ** -0.5,
        )
        dq_total = torch.empty_like(q)
        d_depth_k, d_depth_v = torch.empty_like(depth_k), torch.empty_like(depth_v)
        grid, sizes, strides, meta = _launch(q, depth_k, joint_lse)
        _depth_merge_bwd[grid](
            q, depth_k, depth_v, out, grad_out, joint_lse, dq, dq_total, d_depth_k, d_depth_v,
            *sizes, *strides, dq.stride(0), dq.stride(2), dq.stride(1), **meta,
        )
        return dq_total, dk.transpose(1, 2), dv.transpose(1, 2), d_depth_k, d_depth_v


def flash_mola(q, k, v, depth_k, depth_v, *, strict=False):
    """Joint attention for q [B,T,Hq,D], k/v [B,T,Hkv,D], and depth K/V [B,T,L,Hkv,D].

    Inputs use CUDA FP16/BF16 with at least one depth slot. Sequence attention
    sees j <= t by default, or j < t with strict=True.
    """
    if not strict:
        return _FlashMoLA.apply(q, k, v, depth_k, depth_v)

    # The first query only sees depth slots. For the others, shifting Q by
    # one position turns strict prefix attention into ordinary causal attention.
    b, t, hq, d = q.shape
    hkv = k.shape[2]
    q0 = q[:, :1].reshape(b, 1, hkv, hq // hkv, d).float()
    scores = torch.einsum("btkgd,btlkd->btkgl", q0, depth_k[:, :1].float()) * d ** -0.5
    first = torch.einsum("btkgl,btlkd->btkgd", scores.softmax(dim=-1), depth_v[:, :1].float())
    first = first.reshape(b, 1, hq, d).to(q.dtype)
    if t == 1:
        return first + (k[:, :0].sum() + v[:, :0].sum())
    rest = _FlashMoLA.apply(q[:, 1:], k[:, :-1], v[:, :-1], depth_k[:, 1:], depth_v[:, 1:])
    return torch.cat((first, rest), dim=1)
