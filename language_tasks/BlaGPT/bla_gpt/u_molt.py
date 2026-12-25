"""Minimal U-shaped Mixture-of-Loops Transformer for BlaGPT.

Loop KV: restart from embeddings; read Memory KV projected from z^{r-1} at j < t.
MoLA: one softmax over sequence KV and same-token, current-loop depth KV.
MoLT Decoder: initialize from raw encoder output X^{r,L_E}; read Decoder KV
projected from z^r at j <= t, with separate projections in every decoder layer.

Targets are already shifted by BlaGPT's loader.
"""

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch
from coqpit import Coqpit
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if __package__:
    from .utils import register_model
else:
    from utils import register_model


def _load_mola_triton():
    # BlaGPT's trainer loads this file directly, with only bla_gpt on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    try:
        from libs import mola_triton
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        return None
    finally:
        sys.path.pop(0)
    return mola_triton


_mola_triton = _load_mola_triton()


@dataclass
class UMoLTConfig(Coqpit):
    vocab_size: int = 50304
    hidden_size: int = 768
    num_heads: int = 12
    num_kv_heads: int = 3
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    intermediate_size: Optional[int] = None
    block_size: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    qk_norm: bool = True
    norm_placement: str = "pre"

    num_loops: int = 2
    num_eval_loops: int = 2
    detach_loop_feedback: bool = True
    checkpoint_loop_loss: bool = False
    loop_loss_weights: List[float] = field(default_factory=lambda: [1.0, 2.0])
    # None: all encoder layers use Loop KV; MoLA readers follow Loop KV layers.
    loop_kv_layers: Optional[List[int]] = None
    mola_layers: Optional[List[int]] = None
    # full: all earlier writers + own at strict readers. first: writer 0 once.
    depth_sources: str = "full"
    mola_backend: str = "auto"  # FlashAttention + Triton when supported; or "eager".

    # Fields recognized by BlaGPT's unmodified trainer.
    sequence_length: int = 1024
    device_batch_size: int = 4
    compile_model: bool = False
    optimizer_name: str = "AdamW"
    optimizer_args: dict = field(default_factory=lambda: {
        "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1,
    })

    @property
    def head_dim(self):
        return self.hidden_size // self.num_heads

    @property
    def ffn_size(self):
        size = int(self.hidden_size * 4 * 2 / 3)
        return self.intermediate_size or 256 * ((size + 255) // 256)

    @property
    def loop_kv_ids(self):
        return tuple(range(self.num_encoder_layers) if self.loop_kv_layers is None
                     else self.loop_kv_layers)

    @property
    def mola_ids(self):
        return self.loop_kv_ids if self.mola_layers is None else tuple(self.mola_layers)

    def check_values(self):
        for name in ("vocab_size", "hidden_size", "num_heads", "num_kv_heads",
                     "num_encoder_layers", "num_decoder_layers", "block_size",
                     "num_loops", "num_eval_loops"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_heads or self.head_dim % 2:
            raise ValueError("hidden_size must give an even head_dim")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.intermediate_size is not None and self.intermediate_size < 1:
            raise ValueError("intermediate_size must be positive")
        if any(not math.isfinite(v) or v <= 0 for v in
               (self.rope_theta, self.norm_eps, self.initializer_range)):
            raise ValueError("rope_theta, norm_eps and initializer_range must be positive")
        if self.norm_placement not in ("pre", "post"):
            raise ValueError("norm_placement must be pre or post")
        if self.depth_sources not in ("full", "first"):
            raise ValueError("depth_sources must be full or first")
        if self.mola_backend not in ("auto", "eager"):
            raise ValueError("mola_backend must be auto or eager")
        for name in ("loop_kv_layers", "mola_layers"):
            ids = getattr(self, name)
            if ids is not None and (len(set(ids)) != len(ids) or any(
                    type(i) is not int or not 0 <= i < self.num_encoder_layers for i in ids)):
                raise ValueError(f"{name} must contain unique encoder layer indices")
        weights = self.loop_loss_weights
        if (len(weights) != self.num_loops or
                any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0):
            raise ValueError("loop_loss_weights needs one nonnegative weight per loop and a positive sum")


def _acc_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x):
        y = x.to(_acc_dtype(x))
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.to(y.dtype)
        return y.to(x.dtype)


def _rope(x, positions, theta):
    """Non-interleaved RoPE; tensors have shape [batch, time, heads, head_dim]."""
    dtype, dim = _acc_dtype(x), x.shape[-1]
    inv_freq = theta ** (-torch.arange(0, dim, 2, device=x.device, dtype=dtype) / dim)
    angles = torch.outer(positions.to(dtype), inv_freq)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1)[None, :, None]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1)[None, :, None]
    y = x.to(dtype)
    left, right = y.chunk(2, dim=-1)
    return (y * cos + torch.cat((-right, left), dim=-1) * sin).to(x.dtype)


def _loop_prediction(head, hidden, targets, recompute):
    """Only the final logits escape the loop. Recompute earlier projections in backward."""
    if targets is None:
        return head(hidden).float(), None

    def project(x):
        logits = head(x).float()
        # BlaGPT supplies shifted targets. An entirely masked batch has zero loss.
        ce = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1),
                             ignore_index=-1, reduction="sum")
        return None if recompute else logits, ce / (targets != -1).sum().clamp_min(1)

    if recompute and torch.is_grad_enabled():
        return checkpoint(project, hidden, use_reentrant=False)
    return project(hidden)


def _append_kv(previous, current):
    if previous is None:
        return current
    return tuple(torch.cat((a, b), dim=1) for a, b in zip(previous, current))


def _project_memory_kv(model, layers, ids, source, positions):
    """Group single-token Memory KV readers without changing their parameters."""
    readers = [layers[i].attn for i in ids]
    cfg = model.config
    if (not readers or model.training or torch.is_grad_enabled()
            or cfg.mola_backend != "auto" or _mola_triton is None
            or not source.is_cuda or torch.version.hip is not None
            or source.dtype not in (torch.bfloat16, torch.float16)
            or source.shape[1] != 1 or cfg.head_dim not in (8, 16, 32, 64, 128)
            or positions.shape != (1,) or positions.device != source.device
            or positions.dtype not in (torch.int32, torch.int64)
            or torch.cuda.get_device_capability(source.device)[0] < 8):
        return [attn.project_memory_kv(source, positions) for attn in readers]
    params = []
    for attn in readers:
        norm = attn.k_mem_norm
        if (attn.config.head_dim != cfg.head_dim or
                attn.config.num_kv_heads != cfg.num_kv_heads or
                attn.config.rope_theta != cfg.rope_theta or
                type(norm) not in (RMSNorm, nn.Identity) or
                isinstance(norm, RMSNorm) != cfg.qk_norm or
                (cfg.qk_norm and (norm.eps != cfg.norm_eps or norm.weight is None)) or
                type(attn.k_mem_proj) is not nn.Linear or
                type(attn.v_mem_proj) is not nn.Linear or
                attn.k_mem_proj.bias is not None or attn.v_mem_proj.bias is not None):
            return [a.project_memory_kv(source, positions) for a in readers]
        params.extend((attn.k_mem_proj.weight, attn.v_mem_proj.weight))
        if cfg.qk_norm:
            params.append(norm.weight)
    if any(p.device != source.device or p.dtype != source.dtype for p in params):
        return [attn.project_memory_kv(source, positions) for attn in readers]
    try:
        signature = (tuple((id(p), p.data_ptr(), p._version, p.shape, p.stride(),
                            p.dtype, p.device) for p in params),
                     cfg.head_dim, cfg.num_kv_heads, cfg.rope_theta, cfg.norm_eps, cfg.qk_norm,
                     torch.cuda.current_stream(source.device).cuda_stream)
    except RuntimeError:
        # Parameters created in inference_mode have no version counter.
        signature = None
    saved = getattr(model, "_memory_kv_projection", None)
    if signature is None or saved is None or saved[0] != signature:
        weight = torch.cat([p.detach() for a in readers
                            for p in (a.k_mem_proj.weight, a.v_mem_proj.weight)])
        gain = torch.stack([a.k_mem_norm.weight.detach() for a in readers]) if cfg.qk_norm else None
        inv_freq = cfg.rope_theta ** (
            -torch.arange(0, cfg.head_dim, 2, device=source.device, dtype=torch.float32) / cfg.head_dim)
        saved = (signature, weight, gain, inv_freq)
        if signature is not None:
            model._memory_kv_projection = saved
    return _mola_triton.grouped_memory_kv(
        source, positions, *saved[1:], heads=cfg.num_kv_heads, dim=cfg.head_dim, eps=cfg.norm_eps)


def _joint_attention(q, sequence_kv, positions, *, strict=False, depth_kv=()):
    """One normalization for sequence and depth; fully masked rows return zero.

    q: [B, Tq, Hq, D]; sequence KV: [B, Tk, Hkv, D]; each depth slot is
    [B, Tq, Hkv, D]. A writer applies key normalization/RoPE exactly once.
    """
    k, v = sequence_kv
    groups = q.shape[2] // k.shape[2]
    k, v = (a.repeat_interleave(groups, dim=2) for a in (k, v))
    qa = q.to(_acc_dtype(q))
    key_positions = torch.arange(k.shape[1], device=q.device)
    allowed = (key_positions[None] < positions[:, None] if strict
               else key_positions[None] <= positions[:, None])
    seq = torch.einsum("bqhd,bkhd->bhqk", qa, k.to(qa.dtype)) / math.sqrt(q.shape[-1])
    seq = seq.masked_fill(~allowed[None, None], -torch.inf)
    if depth_kv:
        dk, dv = (torch.stack([slot[i] for slot in depth_kv], dim=2)
                  .repeat_interleave(groups, dim=3) for i in (0, 1))
        dep = torch.einsum("bqhd,bqlhd->bhql", qa, dk.to(qa.dtype)) / math.sqrt(q.shape[-1])
        probs = torch.cat((seq, dep), dim=-1).softmax(dim=-1)
        out = torch.einsum("bhqk,bkhd->bqhd", probs[..., :k.shape[1]], v.to(qa.dtype))
        out = out + torch.einsum("bhql,bqlhd->bqhd", probs[..., k.shape[1]:], dv.to(qa.dtype))
    else:
        # Avoid an all-negative-infinity softmax, including the strict t=0 row.
        seq = seq.masked_fill(~allowed.any(dim=-1)[None, None, :, None], 0.0)
        probs = seq.softmax(dim=-1).masked_fill(~allowed[None, None], 0.0)
        out = torch.einsum("bhqk,bkhd->bqhd", probs, v.to(qa.dtype))
    return out.to(q.dtype)


class SwiGLUFFN(nn.Module):
    """The FFN sublayer in Eqs. (1) and (2), using SwiGLU."""
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.ffn_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.ffn_size, bias=False)
        self.down_proj = nn.Linear(config.ffn_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MoLTAttention(nn.Module):
    """Shared query and output operations for MoLA and causal cross-attention."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.q_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self._decode_workspace = {}

    def _heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], -1, self.config.head_dim)

    def query(self, x, positions):
        return _rope(self.q_norm(self._heads(self.q_proj(x))), positions, self.config.rope_theta)

    def output(self, q, sequence_kv, positions, *, strict=False, depth_kv=(), aligned=False):
        if (not self.training and self.config.mola_backend == "auto" and _mola_triton is not None
                and _mola_triton.can_use_cached_attention(q, *sequence_kv, positions, depth_kv)):
            out = _mola_triton.cached_attention(
                q, *sequence_kv, positions, strict=strict, depth_kv=depth_kv,
                workspace=self._decode_workspace)
        elif (aligned and depth_kv and self.config.mola_backend == "auto" and _mola_triton is not None
                and _mola_triton.can_use_flash_mola(q, *sequence_kv)):
            depth_k, depth_v = (torch.stack(slots, dim=2) for slots in zip(*depth_kv))
            out = _mola_triton.flash_mola(q, *sequence_kv, depth_k, depth_v, strict=strict)
        else:
            out = _joint_attention(q, sequence_kv, positions, strict=strict, depth_kv=depth_kv)
        return self.o_proj(out.flatten(2))


class MoLA(_MoLTAttention):
    """Mixture-of-Loops Attention with Local KV (Eq. 3) and Memory KV (Eq. 4)."""
    def __init__(self, config, loop_kv=False):
        super().__init__(config)
        self.loop_kv = loop_kv
        width, kv_width = config.hidden_size, config.num_kv_heads * config.head_dim
        self.k_loc_proj = nn.Linear(width, kv_width, bias=False)
        self.v_loc_proj = nn.Linear(width, kv_width, bias=False)
        self.k_loc_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        if loop_kv:
            self.k_mem_proj = nn.Linear(width, kv_width, bias=False)
            self.v_mem_proj = nn.Linear(width, kv_width, bias=False)
            self.k_mem_norm = (RMSNorm(config.head_dim, config.norm_eps)
                               if config.qk_norm else nn.Identity())

    def project_local_kv(self, layer_input, positions):
        k = self.k_loc_norm(self._heads(self.k_loc_proj(layer_input)))
        v = self._heads(self.v_loc_proj(layer_input))
        return _rope(k, positions, self.config.rope_theta), v

    def project_memory_kv(self, loop_output, positions):
        k = self.k_mem_norm(self._heads(self.k_mem_proj(loop_output)))
        v = self._heads(self.v_mem_proj(loop_output))
        return _rope(k, positions, self.config.rope_theta), v


class MoLTCrossAttention(_MoLTAttention):
    """Causal cross-attention with per-layer Decoder KV from z^r (Eq. 6)."""
    def __init__(self, config):
        super().__init__(config)
        width, kv_width = config.hidden_size, config.num_kv_heads * config.head_dim
        self.k_enc_proj = nn.Linear(width, kv_width, bias=False)
        self.v_enc_proj = nn.Linear(width, kv_width, bias=False)
        self.k_enc_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()

    def project_decoder_kv(self, loop_output, positions):
        k = self.k_enc_norm(self._heads(self.k_enc_proj(loop_output)))
        v = self._heads(self.v_enc_proj(loop_output))
        return _rope(k, positions, self.config.rope_theta), v


class MoLTBlock(nn.Module):
    def __init__(self, config, attention):
        super().__init__()
        self.attn = attention
        self.attn_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.ffn = SwiGLUFFN(config)
        self.post_norm = config.norm_placement == "post"

    def attention_input(self, x):
        return x if self.post_norm else self.attn_norm(x)

    def finish(self, x, attention_output):
        if self.post_norm:
            x = self.attn_norm(x + attention_output)
            return self.ffn_norm(x + self.ffn(x))
        x = x + attention_output
        return x + self.ffn(self.ffn_norm(x))


class MoLTEncoder(nn.Module):
    """Every loop starts from embeddings and an empty current-loop Local KV list."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([
            MoLTBlock(config, MoLA(config, i in config.loop_kv_ids))
            for i in range(config.num_encoder_layers)
        ])
        self.embedding_norm = (RMSNorm(config.hidden_size, config.norm_eps, affine=False)
                               if config.norm_placement == "post" else nn.Identity())
        self.loop_output_norm = RMSNorm(config.hidden_size, config.norm_eps)

    def forward(self, embeddings, positions, prev_loop_output=None, sequence_kv=None, *,
                aligned=False, first_loop=False):
        x, current_local_kv = self.embedding_norm(embeddings), []
        for i, block in enumerate(self.layers):
            attn = block.attn
            attn_input = block.attention_input(x)
            q = attn.query(attn_input, positions)
            own_kv = attn.project_local_kv(attn_input, positions)
            if sequence_kv is not None:
                if attn.loop_kv and not first_loop:
                    # An empty MoL prefix has no Memory KV; only loop 1 uses Local KV.
                    sequence = (sequence_kv[i] if sequence_kv[i] is not None else
                                tuple(a[:, :0] for a in own_kv))
                else:
                    sequence = sequence_kv[i] = _append_kv(sequence_kv[i], own_kv)
            elif attn.loop_kv and prev_loop_output is not None:
                sequence = attn.project_memory_kv(prev_loop_output, positions)
            else:
                sequence = own_kv
            depth_kv = []
            if i in self.config.mola_ids:
                if self.config.depth_sources == "first":
                    depth_kv = ([current_local_kv[0]] if current_local_kv else
                                [own_kv] if attn.loop_kv else [])
                else:
                    # Inclusive ordinary attention already contains its own diagonal.
                    depth_kv = (current_local_kv + [own_kv] if attn.loop_kv else
                                list(current_local_kv))
            x = block.finish(x, attn.output(q, sequence, positions,
                                           strict=attn.loop_kv, depth_kv=depth_kv,
                                           aligned=aligned))
            current_local_kv.append(own_kv)  # Eq. (3), from the layer input X^{r,l}.
        return x, self.loop_output_norm(x)


class MoLTDecoder(nn.Module):
    """Cross-only decoder initialized from X^{r,L_E}, with Decoder KV from z^r."""
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([
            MoLTBlock(config, MoLTCrossAttention(config)) for _ in range(config.num_decoder_layers)
        ])

    def forward(self, residual, loop_output, positions, decoder_kv=None, last_token_only=False,
                project_only=False):
        x = residual[:, -1:] if last_token_only else residual
        query_positions = positions[-1:] if last_token_only else positions
        for i, block in enumerate(self.layers):
            kv = block.attn.project_decoder_kv(loop_output, positions)
            if decoder_kv is not None:
                kv = decoder_kv[i] = _append_kv(decoder_kv[i], kv)
            # Decoder output does not feed the encoder or subsequent Decoder KV.
            if not project_only:
                q = block.attn.query(block.attention_input(x), query_positions)
                x = block.finish(x, block.attn.output(q, kv, query_positions))
        return None if project_only else x


@dataclass
class UMoLTOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    loop_losses: List[torch.Tensor]


@torch.no_grad()
def _generate(model, idx, max_new_tokens, temperature, top_k, schedule, num_loops):
    """The three decoding schedules in Section 3.5."""
    model._check_input(idx)
    if schedule not in ("fixed_loop", "mol", "mol_hybrid"):
        raise ValueError("schedule must be fixed_loop, mol or mol_hybrid")
    if (type(max_new_tokens) is not int or max_new_tokens < 0 or
            idx.shape[1] + max_new_tokens > model.config.block_size):
        raise ValueError("max_new_tokens must be nonnegative and fit within block_size")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer")
    if max_new_tokens == 0:
        return idx
    was_training = model.training
    model.eval()
    try:
        if schedule == "fixed_loop":
            state = model.new_fixed_loop_state(num_loops)
            logits, state = model.fixed_loop_step(idx, state, last_token_only=True)
        elif schedule == "mol":
            logits, state = model.forward_mol(idx, last_token_only=True)
        else:
            logits, state = model.prefill_mol_hybrid(idx, num_loops)
        for step in range(max_new_tokens):
            scores = logits[:, -1]
            if temperature == 0:
                token = scores.argmax(dim=-1, keepdim=True)
            else:
                scores = scores / temperature
                if top_k is not None:
                    cutoff = scores.topk(min(top_k, scores.shape[-1])).values[:, -1:]
                    scores = scores.masked_fill(scores < cutoff, -torch.inf)
                token = torch.multinomial(scores.softmax(dim=-1), 1)
            idx = torch.cat((idx, token), dim=1)
            if step + 1 < max_new_tokens:
                if schedule == "fixed_loop":
                    logits, state = model.fixed_loop_step(token, state, last_token_only=True)
                else:
                    logits, state = model.mol_step(token, state)
        return idx
    finally:
        model.train(was_training)


class UMoLT(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.check_values()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.encoder = MoLTEncoder(config)
        self.decoder = MoLTDecoder(config)
        self.prediction_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _check_input(self, input_ids, start=0):
        if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a nonempty [batch, time] tensor")
        if start + input_ids.shape[1] > self.config.block_size:
            raise ValueError("input exceeds block_size; start a new sequence/cache")

    def forward_fixed_loop(self, input_ids, targets=None, num_loops=None, last_token_only=False):
        """N parallel loops; training uses the multi-loop objective in Eq. (8)."""
        self._check_input(input_ids)
        cfg = self.config
        loops = num_loops if num_loops is not None else (
            cfg.num_loops if self.training else cfg.num_eval_loops)
        if type(loops) is not int or loops < 1:
            raise ValueError("num_loops must be a positive integer")
        if targets is not None:
            if targets.shape != input_ids.shape or last_token_only:
                raise ValueError("targets must match input_ids; last_token_only is inference-only")
            if self.training and loops != len(cfg.loop_loss_weights):
                raise ValueError("training num_loops must match loop_loss_weights")
        embeddings = self.embed_tokens(input_ids)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        prev_loop_output, losses, logits = None, [], None
        for r in range(loops):
            residual, loop_output = self.encoder(
                embeddings, positions, prev_loop_output=prev_loop_output, aligned=True)
            # Decoder output never enters Loop KV, so unsupervised intermediate decoders can be skipped.
            if targets is not None or r == loops - 1:
                hidden = self.decoder(residual, loop_output, positions, last_token_only=last_token_only)
                logits, ce = _loop_prediction(
                    self.lm_head, self.prediction_norm(hidden), targets,
                    cfg.checkpoint_loop_loss and self.training and r < loops - 1)
                if ce is not None:
                    losses.append(ce)
            prev_loop_output = (loop_output.detach() if cfg.detach_loop_feedback else loop_output)
        loss = None
        if losses:
            loss = (sum(w * ce for w, ce in zip(cfg.loop_loss_weights, losses)) /
                    sum(cfg.loop_loss_weights)) if self.training else losses[-1]
        return UMoLTOutput(logits, loss, losses)

    def forward(self, idx, targets=None):
        """BlaGPT contract: (logits, scalar_loss); no-target logits are [B, 1, vocab]."""
        out = self.forward_fixed_loop(idx, targets, last_token_only=targets is None)
        return out.logits, out.loss

    def new_fixed_loop_state(self, num_loops=None):
        loops = self.config.num_eval_loops if num_loops is None else num_loops
        if type(loops) is not int or loops < 1:
            raise ValueError("num_loops must be a positive integer")
        return {"position": 0, "num_loops": loops,
                "encoder_kv": [[None] * len(self.encoder.layers) for _ in range(loops)],
                "decoder_kv": [None] * len(self.decoder.layers)}

    def _fixed_loop_encoder(self, input_ids, state):
        self._check_input(input_ids, state["position"])
        positions = torch.arange(state["position"], state["position"] + input_ids.shape[1],
                                 device=input_ids.device)
        embeddings, loop_output = self.embed_tokens(input_ids), None
        for r, sequence_kv in enumerate(state["encoder_kv"]):
            if r > 0:
                memory = _project_memory_kv(
                    self, self.encoder.layers, self.config.loop_kv_ids, loop_output, positions)
                for i, kv in zip(self.config.loop_kv_ids, memory):
                    sequence_kv[i] = _append_kv(sequence_kv[i], kv)
            residual, loop_output = self.encoder(
                embeddings, positions, sequence_kv=sequence_kv, first_loop=r == 0,
                aligned=state["position"] == 0)
        return residual, loop_output, positions

    @torch.no_grad()
    def fixed_loop_step(self, input_ids, state=None, last_token_only=False):
        """Fixed-loop cached prefill/continuation; matches forward_fixed_loop at N."""
        if state is None:
            state = self.new_fixed_loop_state()
        residual, loop_output, positions = self._fixed_loop_encoder(input_ids, state)
        hidden = self.decoder(residual, loop_output, positions, decoder_kv=state["decoder_kv"],
                              last_token_only=last_token_only)
        state["position"] += input_ids.shape[1]
        return self.lm_head(self.prediction_norm(hidden)).float(), state

    @torch.no_grad()
    def prefill_mol_hybrid(self, input_ids, num_loops=None):
        """MoL-Hybrid-N: parallel prompt, initializing Memory KV from final z^N."""
        state = self.new_fixed_loop_state(num_loops)
        residual, loop_output, positions = self._fixed_loop_encoder(input_ids, state)
        hidden = self.decoder(residual, loop_output, positions, decoder_kv=state["decoder_kv"],
                              last_token_only=True)
        mol_state = self.new_mol_state()
        mol_state.update(position=input_ids.shape[1], encoder_kv=state["encoder_kv"][-1],
                         decoder_kv=state["decoder_kv"])
        memory = _project_memory_kv(
            self, self.encoder.layers, self.config.loop_kv_ids, loop_output, positions)
        for i, kv in zip(self.config.loop_kv_ids, memory):
            mol_state["encoder_kv"][i] = kv
        return self.lm_head(self.prediction_norm(hidden)).float(), mol_state

    def new_mol_state(self):
        return {"position": 0, "encoder_kv": [None] * len(self.encoder.layers),
                "decoder_kv": [None] * len(self.decoder.layers)}

    @torch.no_grad()
    def mol_step(self, input_ids, state=None, emit_logits=True):
        """One token; publish all KV and optionally compute its prediction.

        MoL decoding publishes Memory KV only after the current encoder has finished.
        """
        if state is None:
            state = self.new_mol_state()
        self._check_input(input_ids, state["position"])
        if input_ids.shape[1] != 1:
            raise ValueError("mol_step accepts one token; use forward_mol for a prefix")
        pos = torch.arange(state["position"], state["position"] + 1, device=input_ids.device)
        residual, loop_output = self.encoder(
            self.embed_tokens(input_ids), pos, sequence_kv=state["encoder_kv"])
        memory = _project_memory_kv(
            self, self.encoder.layers, self.config.loop_kv_ids, loop_output, pos)
        for i, kv in zip(self.config.loop_kv_ids, memory):
            state["encoder_kv"][i] = _append_kv(state["encoder_kv"][i], kv)
        hidden = self.decoder(residual, loop_output, pos, decoder_kv=state["decoder_kv"],
                              project_only=not emit_logits)
        state["position"] += 1
        return self.lm_head(self.prediction_norm(hidden)).float() if emit_logits else None, state

    @torch.no_grad()
    def forward_mol(self, input_ids, state=None, last_token_only=False):
        """Extend MoL KV in token order; optionally emit only the final prediction."""
        self._check_input(input_ids, 0 if state is None else state["position"])
        logits = []
        for i, token in enumerate(input_ids.split(1, dim=1)):
            output, state = self.mol_step(
                token, state, emit_logits=not last_token_only or i == input_ids.shape[1] - 1)
            if output is not None:
                logits.append(output)
        return torch.cat(logits, dim=1), state

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, schedule="fixed_loop",
                 num_loops=None):
        """Generate with Fixed-loop, MoL or MoL-Hybrid decoding (Section 3.5)."""
        return _generate(self, idx, max_new_tokens, temperature, top_k, schedule, num_loops)


@register_model
def register_umolt():
    return UMoLTConfig(), UMoLT
