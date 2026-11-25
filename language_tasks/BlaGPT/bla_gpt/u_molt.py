"""Minimal U-shaped Mixture-of-Loops Transformer for BlaGPT.

Loop KV: restart from embeddings; read the preceding encoder source at j < t.
MoLA: one softmax over sequence KV and same-token, current-loop depth KV.
MoLT Decoder: initialize from raw encoder output; cross-attend to its normalized
source at j <= t, with separate KV projections in every decoder layer.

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
    detach_loop_memory: bool = True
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
    def feedback_ids(self):
        return tuple(range(self.num_encoder_layers) if self.loop_kv_layers is None
                     else self.loop_kv_layers)

    @property
    def reader_ids(self):
        return self.feedback_ids if self.mola_layers is None else tuple(self.mola_layers)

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


def _append_kv(previous, current):
    if previous is None:
        return current
    return tuple(torch.cat((a, b), dim=1) for a, b in zip(previous, current))


def _joint_attention(q, kv, positions, *, strict=False, depth=()):
    """One normalization for sequence and depth; fully masked rows return zero.

    q: [B, Tq, Hq, D]; sequence KV: [B, Tk, Hkv, D]; each depth slot is
    [B, Tq, Hkv, D]. A writer applies key normalization/RoPE exactly once.
    """
    k, v = kv
    groups = q.shape[2] // k.shape[2]
    k, v = (a.repeat_interleave(groups, dim=2) for a in (k, v))
    qa = q.to(_acc_dtype(q))
    key_positions = torch.arange(k.shape[1], device=q.device)
    allowed = (key_positions[None] < positions[:, None] if strict
               else key_positions[None] <= positions[:, None])
    seq = torch.einsum("bqhd,bkhd->bhqk", qa, k.to(qa.dtype)) / math.sqrt(q.shape[-1])
    seq = seq.masked_fill(~allowed[None, None], -torch.inf)
    if depth:
        dk, dv = (torch.stack([slot[i] for slot in depth], dim=2)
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


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.ffn_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.ffn_size, bias=False)
        self.down_proj = nn.Linear(config.ffn_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoLA(nn.Module):
    """Mixture-of-Loops Attention: GQA, QK normalization, RoPE, and optional Loop KV."""
    def __init__(self, config, feedback=False):
        super().__init__()
        self.config = config
        self.feedback = feedback
        width, kv_width = config.hidden_size, config.num_kv_heads * config.head_dim
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_width, bias=False)
        self.v_proj = nn.Linear(width, kv_width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        if feedback:
            self.memory_k_proj = nn.Linear(width, kv_width, bias=False)
            self.memory_v_proj = nn.Linear(width, kv_width, bias=False)
            self.memory_k_norm = (RMSNorm(config.head_dim, config.norm_eps)
                                  if config.qk_norm else nn.Identity())

    def _heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], -1, self.config.head_dim)

    def query(self, x, positions):
        return _rope(self.q_norm(self._heads(self.q_proj(x))), positions, self.config.rope_theta)

    def project_kv(self, source, positions):
        k = self.k_norm(self._heads(self.k_proj(source)))
        return _rope(k, positions, self.config.rope_theta), self._heads(self.v_proj(source))

    def project_memory(self, source, positions):
        k = self.memory_k_norm(self._heads(self.memory_k_proj(source)))
        v = self._heads(self.memory_v_proj(source))
        return _rope(k, positions, self.config.rope_theta), v

    def output(self, q, kv, positions, *, strict=False, depth=(), aligned=False):
        if (aligned and depth and self.config.mola_backend == "auto" and _mola_triton is not None
                and _mola_triton.can_use_flash_mola(q, *kv)):
            depth_k, depth_v = (torch.stack(slots, dim=2) for slots in zip(*depth))
            out = _mola_triton.flash_mola(q, *kv, depth_k, depth_v, strict=strict)
        else:
            out = _joint_attention(q, kv, positions, strict=strict, depth=depth)
        return self.o_proj(out.flatten(2))


class MoLTBlock(nn.Module):
    def __init__(self, config, attention):
        super().__init__()
        self.attn = attention
        self.attn_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.mlp_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.mlp = SwiGLU(config)
        self.post_norm = config.norm_placement == "post"

    def attention_input(self, x):
        return x if self.post_norm else self.attn_norm(x)

    def finish(self, x, attention_output):
        if self.post_norm:
            x = self.attn_norm(x + attention_output)
            return self.mlp_norm(x + self.mlp(x))
        x = x + attention_output
        return x + self.mlp(self.mlp_norm(x))


class MoLTEncoder(nn.Module):
    """Every loop starts from embeddings and an empty local depth bank."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([
            MoLTBlock(config, MoLA(config, i in config.feedback_ids))
            for i in range(config.num_encoder_layers)
        ])
        self.embedding_norm = (RMSNorm(config.hidden_size, config.norm_eps, affine=False)
                               if config.norm_placement == "post" else nn.Identity())
        self.boundary_norm = RMSNorm(config.hidden_size, config.norm_eps)

    def forward(self, embeddings, positions, memory=None, cache=None, *, aligned=False):
        x, bank = self.embedding_norm(embeddings), []
        for i, block in enumerate(self.layers):
            attn = block.attn
            attn_input = block.attention_input(x)
            q, own = attn.query(attn_input, positions), attn.project_kv(attn_input, positions)
            if cache is not None:
                if attn.feedback:
                    # An empty recurrent prefix is not the first unrolled loop.
                    sequence = cache[i] if cache[i] is not None else tuple(a[:, :0] for a in own)
                else:
                    sequence = cache[i] = _append_kv(cache[i], own)
            elif attn.feedback and memory is not None:
                sequence = attn.project_memory(memory, positions)
            else:
                sequence = own
            depth = []
            if i in self.config.reader_ids:
                if self.config.depth_sources == "first":
                    depth = [bank[0] if bank else own]
                else:
                    # Inclusive ordinary attention already contains its own diagonal.
                    depth = bank + [own] if attn.feedback else list(bank)
            x = block.finish(x, attn.output(q, sequence, positions,
                                           strict=attn.feedback, depth=depth,
                                           aligned=aligned and cache is None))
            bank.append(own)  # Always local input KV, never memory KV or block output.
        return x, self.boundary_norm(x)


class MoLTDecoder(nn.Module):
    """Cross-only decoder; a shared encoder source, separate projected KV per layer."""
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([
            MoLTBlock(config, MoLA(config)) for _ in range(config.num_decoder_layers)
        ])

    def forward(self, residual, source, positions, cache=None, last_token_only=False):
        x = residual[:, -1:] if last_token_only else residual
        query_positions = positions[-1:] if last_token_only else positions
        for i, block in enumerate(self.layers):
            kv = block.attn.project_kv(source, positions)
            if cache is not None:
                kv = cache[i] = _append_kv(cache[i], kv)
            q = block.attn.query(block.attention_input(x), query_positions)
            x = block.finish(x, block.attn.output(q, kv, query_positions))
        return x


@dataclass
class UMoLTOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    loop_losses: List[torch.Tensor]


class UMoLT(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.check_values()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.encoder = MoLTEncoder(config)
        self.decoder = MoLTDecoder(config)
        self.output_norm = RMSNorm(config.hidden_size, config.norm_eps)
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

    def forward_unrolled(self, input_ids, targets=None, num_loops=None, last_token_only=False):
        """Fixed-N parallel unrolling. Eval loss is final-loop CE; train loss is weighted CE."""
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
        memory, losses, logits = None, [], None
        for r in range(loops):
            residual, source = self.encoder(embeddings, positions, memory=memory, aligned=True)
            # Decoder output never enters Loop KV, so unsupervised intermediate decoders can be skipped.
            if targets is not None or r == loops - 1:
                hidden = self.decoder(residual, source, positions, last_token_only=last_token_only)
                logits = self.lm_head(self.output_norm(hidden)).float()
                if targets is not None:
                    # BlaGPT provides x[t+1] at targets[t]; do not shift a second time.
                    token_losses = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1),
                                                   ignore_index=-1, reduction="sum")
                    losses.append(token_losses / (targets != -1).sum().clamp_min(1))
            memory = source.detach() if cfg.detach_loop_memory else source
        loss = None
        if losses:
            loss = (sum(w * ce for w, ce in zip(cfg.loop_loss_weights, losses)) /
                    sum(cfg.loop_loss_weights)) if self.training else losses[-1]
        return UMoLTOutput(logits, loss, losses)

    def forward(self, idx, targets=None):
        """BlaGPT contract: (logits, scalar_loss); no-target logits are [B, 1, vocab]."""
        out = self.forward_unrolled(idx, targets, last_token_only=targets is None)
        return out.logits, out.loss

    def new_recurrent_state(self):
        return {"position": 0, "encoder": [None] * len(self.encoder.layers),
                "decoder": [None] * len(self.decoder.layers)}

    @torch.no_grad()
    def recurrent_step(self, input_ids, state=None):
        """One token, one encoder/decoder traversal; mutates and returns the request's state.

        This evaluates the token-ordered stabilized recurrence, not a fixed-N unroll.
        Encoder memory is published only after the whole current encoder has finished.
        """
        if state is None:
            state = self.new_recurrent_state()
        self._check_input(input_ids, state["position"])
        if input_ids.shape[1] != 1:
            raise ValueError("recurrent_step accepts one token; use forward_recurrent for a prefix")
        pos = torch.arange(state["position"], state["position"] + 1, device=input_ids.device)
        residual, source = self.encoder(self.embed_tokens(input_ids), pos, cache=state["encoder"])
        for i in self.config.feedback_ids:
            kv = self.encoder.layers[i].attn.project_memory(source, pos)
            state["encoder"][i] = _append_kv(state["encoder"][i], kv)
        hidden = self.decoder(residual, source, pos, cache=state["decoder"])
        state["position"] += 1
        return self.lm_head(self.output_norm(hidden)).float(), state

    @torch.no_grad()
    def forward_recurrent(self, input_ids, state=None):
        """Process a prefix in token order, retaining per-layer projected KV."""
        self._check_input(input_ids, 0 if state is None else state["position"])
        logits = []
        for token in input_ids.split(1, dim=1):
            output, state = self.recurrent_step(token, state)
            logits.append(output)
        return torch.cat(logits, dim=1), state

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, schedule="unrolled"):
        """Generate with fixed-N prefix recomputation or cached token-ordered recurrence."""
        self._check_input(idx)
        if schedule not in ("unrolled", "recurrent"):
            raise ValueError("schedule must be unrolled or recurrent")
        if (type(max_new_tokens) is not int or max_new_tokens < 0 or
                idx.shape[1] + max_new_tokens > self.config.block_size):
            raise ValueError("max_new_tokens must be nonnegative and fit within block_size")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        if max_new_tokens == 0:
            return idx
        was_training = self.training
        self.eval()
        try:
            if schedule == "recurrent":
                logits, state = self.forward_recurrent(idx)
            for step in range(max_new_tokens):
                if schedule == "unrolled":
                    logits, _ = self(idx)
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
                if schedule == "recurrent" and step + 1 < max_new_tokens:
                    logits, state = self.recurrent_step(token, state)
            return idx
        finally:
            self.train(was_training)


@register_model
def register_umolt():
    return UMoLTConfig(), UMoLT
