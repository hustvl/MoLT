"""Minimal MoLT-R (Eq. 1) and MoLT-KV (Eq. 2), sharing MoLA and FFN blocks.

Fixed-loop decoding retains per-loop sequence KV. MoLT-KV also supports MoL and
MoL-Hybrid decoding, with Memory KV projected from the normalized loop output z.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from coqpit import Coqpit
from torch import nn
from torch.nn import functional as F

if __package__:
    from .u_molt import MoLA, MoLTBlock, RMSNorm, _append_kv, _generate, _project_memory_kv
    from .utils import register_model
else:
    from u_molt import MoLA, MoLTBlock, RMSNorm, _append_kv, _generate, _project_memory_kv
    from utils import register_model


@dataclass
class MoLTConfig(Coqpit):
    vocab_size: int = 50304
    hidden_size: int = 768
    num_heads: int = 12
    num_kv_heads: int = 3
    num_layers: int = 12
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
    loop_loss_weights: List[float] = field(default_factory=lambda: [1.0, 2.0])
    # KV: None selects every Loop KV layer. R has no Memory KV projections.
    loop_kv_layers: Optional[List[int]] = None
    mola_layers: Optional[List[int]] = None
    depth_sources: str = "full"
    mola_backend: str = "auto"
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
        return tuple(range(self.num_layers) if self.loop_kv_layers is None else self.loop_kv_layers)

    def check_values(self):
        for name in ("vocab_size", "hidden_size", "num_heads", "num_kv_heads",
                     "num_layers", "block_size", "num_loops", "num_eval_loops"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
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
                    type(i) is not int or not 0 <= i < self.num_layers for i in ids)):
                raise ValueError(f"{name} must contain unique layer indices")
        weights = self.loop_loss_weights
        if (len(weights) != self.num_loops or
                any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0):
            raise ValueError("loop_loss_weights needs one nonnegative weight per loop and a positive sum")


@dataclass
class MoLTOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    loop_losses: List[torch.Tensor]


class MoLT(nn.Module):
    """Shared L-layer backbone, normalization, prediction head and fixed-loop decoding."""
    _loop_kv = False

    def __init__(self, config):
        super().__init__()
        config.check_values()
        if not self._loop_kv and config.loop_kv_layers is not None:
            raise ValueError("MoLT-R has no Loop KV layers")
        self.config = config
        self.loop_kv_ids = config.loop_kv_ids if self._loop_kv else ()
        self.mola_ids = (tuple(config.mola_layers) if config.mola_layers is not None else
                         self.loop_kv_ids if self._loop_kv else tuple(range(config.num_layers)))
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embedding_norm = (RMSNorm(config.hidden_size, config.norm_eps, affine=False)
                               if config.norm_placement == "post" else nn.Identity())
        self.layers = nn.ModuleList([
            MoLTBlock(config, MoLA(config, i in self.loop_kv_ids)) for i in range(config.num_layers)
        ])
        self.loop_output_norm = RMSNorm(config.hidden_size, config.norm_eps)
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

    def _stack(self, x, positions, prev_loop_output=None, sequence_kv=None,
               prev_local_kv=(), first_loop=False, aligned=False):
        current_local_kv = []
        for i, block in enumerate(self.layers):
            attn, inp = block.attn, block.attention_input(x)
            q, own_kv = attn.query(inp, positions), attn.project_local_kv(inp, positions)
            if sequence_kv is not None:
                if attn.loop_kv and not first_loop:
                    sequence = (sequence_kv[i] if sequence_kv[i] is not None else
                                tuple(a[:, :0] for a in own_kv))
                else:
                    sequence = sequence_kv[i] = _append_kv(sequence_kv[i], own_kv)
            elif attn.loop_kv and prev_loop_output is not None:
                sequence = attn.project_memory_kv(prev_loop_output, positions)
            else:
                sequence = own_kv
            depth_kv = []
            if i in self.mola_ids:
                if self.config.depth_sources == "first":
                    depth_kv = list(prev_local_kv[:1]) + (
                        [current_local_kv[0]] if current_local_kv else [own_kv] if attn.loop_kv else [])
                else:
                    depth_kv = list(prev_local_kv) + current_local_kv + (
                        [own_kv] if attn.loop_kv else [])
            x = block.finish(x, attn.output(q, sequence, positions, strict=attn.loop_kv,
                                           depth_kv=depth_kv,
                                           aligned=aligned or sequence_kv is None))
            current_local_kv.append(own_kv)
        return self.loop_output_norm(x), current_local_kv

    def forward_fixed_loop(self, input_ids, targets=None, num_loops=None, last_token_only=False):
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
        embeddings = self.embedding_norm(self.embed_tokens(input_ids))
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x, prev_loop_output, prev_local_kv, losses = embeddings, None, (), []
        for r in range(loops):
            loop_output, local_kv = self._stack(
                x, positions, prev_loop_output=prev_loop_output, prev_local_kv=prev_local_kv)
            if targets is not None or r == loops - 1:
                logits = self.lm_head(loop_output[:, -1:] if last_token_only else loop_output).float()
                if targets is not None:
                    ce = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1),
                                         ignore_index=-1, reduction="sum")
                    losses.append(ce / (targets != -1).sum().clamp_min(1))
            next_loop_output = (loop_output.detach() if cfg.detach_loop_feedback else loop_output)
            if self._loop_kv:
                prev_loop_output = next_loop_output
            else:
                x = next_loop_output
                prev_local_kv = ([(k.detach(), v.detach()) for k, v in local_kv]
                                 if cfg.detach_loop_feedback else local_kv)
        loss = None
        if losses:
            loss = (sum(w * ce for w, ce in zip(cfg.loop_loss_weights, losses)) /
                    sum(cfg.loop_loss_weights)) if self.training else losses[-1]
        return MoLTOutput(logits, loss, losses)

    def forward(self, idx, targets=None):
        out = self.forward_fixed_loop(idx, targets, last_token_only=targets is None)
        return out.logits, out.loss

    def new_fixed_loop_state(self, num_loops=None):
        loops = self.config.num_eval_loops if num_loops is None else num_loops
        if type(loops) is not int or loops < 1:
            raise ValueError("num_loops must be a positive integer")
        return {"position": 0, "num_loops": loops,
                "sequence_kv": [[None] * len(self.layers) for _ in range(loops)]}

    def _fixed_loop_stack(self, input_ids, state):
        self._check_input(input_ids, state["position"])
        positions = torch.arange(state["position"], state["position"] + input_ids.shape[1],
                                 device=input_ids.device)
        embeddings = self.embedding_norm(self.embed_tokens(input_ids))
        x, loop_output, prev_local_kv = embeddings, None, ()
        for r, sequence_kv in enumerate(state["sequence_kv"]):
            if self._loop_kv and r > 0:
                memory = _project_memory_kv(self, self.layers, self.loop_kv_ids, loop_output, positions)
                for i, kv in zip(self.loop_kv_ids, memory):
                    sequence_kv[i] = _append_kv(sequence_kv[i], kv)
            loop_output, local_kv = self._stack(
                x, positions, sequence_kv=sequence_kv, prev_local_kv=prev_local_kv,
                first_loop=r == 0, aligned=state["position"] == 0)
            if not self._loop_kv:
                x, prev_local_kv = loop_output, local_kv
        return loop_output, positions

    @torch.no_grad()
    def fixed_loop_step(self, input_ids, state=None, last_token_only=False):
        """Fixed-loop cached prefill/continuation, retaining sequence KV per loop."""
        if state is None:
            state = self.new_fixed_loop_state()
        loop_output, _ = self._fixed_loop_stack(input_ids, state)
        state["position"] += input_ids.shape[1]
        return self.lm_head(loop_output[:, -1:] if last_token_only else loop_output).float(), state

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, schedule="fixed_loop",
                 num_loops=None):
        if not self._loop_kv and schedule in ("mol", "mol_hybrid"):
            raise ValueError("MoLT-R requires fixed_loop decoding")
        return _generate(self, idx, max_new_tokens, temperature, top_k, schedule, num_loops)


class MoLTR(MoLT):
    """Loop Residual with current- and preceding-loop Local KV (Eq. 1)."""


class MoLTKV(MoLT):
    """Loop KV with embedding restart and strict-prefix Memory KV (Eq. 2)."""
    _loop_kv = True

    def new_mol_state(self):
        return {"position": 0, "sequence_kv": [None] * len(self.layers)}

    @torch.no_grad()
    def mol_step(self, input_ids, state=None, emit_logits=True):
        if state is None:
            state = self.new_mol_state()
        self._check_input(input_ids, state["position"])
        if input_ids.shape[1] != 1:
            raise ValueError("mol_step accepts one token; use forward_mol for a prefix")
        positions = torch.arange(state["position"], state["position"] + 1, device=input_ids.device)
        loop_output, _ = self._stack(self.embedding_norm(self.embed_tokens(input_ids)), positions,
                                     sequence_kv=state["sequence_kv"])
        memory = _project_memory_kv(self, self.layers, self.loop_kv_ids, loop_output, positions)
        for i, kv in zip(self.loop_kv_ids, memory):
            state["sequence_kv"][i] = _append_kv(state["sequence_kv"][i], kv)
        state["position"] += 1
        return self.lm_head(loop_output).float() if emit_logits else None, state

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

    @torch.no_grad()
    def prefill_mol_hybrid(self, input_ids, num_loops=None):
        """MoL-Hybrid-N initializes prompt Memory KV from the final z^N."""
        state = self.new_fixed_loop_state(num_loops)
        loop_output, positions = self._fixed_loop_stack(input_ids, state)
        mol_state = self.new_mol_state()
        mol_state.update(position=input_ids.shape[1], sequence_kv=state["sequence_kv"][-1])
        memory = _project_memory_kv(self, self.layers, self.loop_kv_ids, loop_output, positions)
        for i, kv in zip(self.loop_kv_ids, memory):
            mol_state["sequence_kv"][i] = kv
        return self.lm_head(loop_output[:, -1:]).float(), mol_state


@register_model
def register_molt_r():
    return MoLTConfig(), MoLTR


@register_model
def register_molt_kv():
    return MoLTConfig(), MoLTKV
