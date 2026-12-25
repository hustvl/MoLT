# MoLT-R, MoLT-KV and MoL-Hybrid on BlaGPT

The plain-stack models in [bla_gpt/molt.py](bla_gpt/molt.py) reuse the existing
U-MoLT attention, normalization and FFN blocks. BlaGPT discovers `molt_r` and
`molt_kv` through its existing registry; no trainer or registry changes are required.
Both models use `MoLTConfig`, with one full `num_layers` stack shared across loops.
The [U-MoLT guide](README_UMOLT.md) covers the encoder/decoder architecture.

## Paper terminology and semantics

The implementation is distilled from the MoDA-loop repository and named according to
MoLT Sections 3.1–3.5. Code components, parameters and interfaces use the paper terminology.

| Paper concept | Code |
| --- | --- |
| Loop Residual, Eq. (1) | `MoLTR`; later loops start from `loop_output` (`z^{r-1}`) |
| Loop KV, Eq. (2) | `MoLTKV`, `loop_kv_layers`, `loop_kv_ids` |
| Local KV, Eq. (3) | `k_loc_proj`, `v_loc_proj`, `k_loc_norm`, `project_local_kv` |
| Memory KV, Eq. (4) | `k_mem_proj`, `v_mem_proj`, `k_mem_norm`, `project_memory_kv` |
| MoLA and sequence/depth sources, Eq. (5) | `MoLA`, `sequence_kv`, `depth_kv`, `mola_ids` |
| Decoder KV, Eq. (6) | `MoLTCrossAttention`, `k_enc_proj`, `v_enc_proj`, `k_enc_norm`, `project_decoder_kv` |
| FFN | `SwiGLUFFN`, `ffn`, `ffn_norm` |
| Normalized loop output `z^r` | `loop_output_norm`; U-MoLT's decoder uses a separate `prediction_norm` |
| Multi-loop objective, Eq. (8) | `loop_loss_weights`, `loop_losses` |

| Model | Loop input and sequence KV | Same-token depth KV |
| --- | --- | --- |
| MoLT-R | First loop: embeddings; later loops: `z^{r-1}`. Each layer reads its own Local KV at `j <= t`. | All preceding-loop Local KV and earlier current-loop Local KV at token `t`; own KV already appear in sequence KV. |
| MoLT-KV | Every loop starts from embeddings. Loop KV layers read Local KV at `j < t` in loop 1, then Memory KV projected from `z^{r-1}` at `j < t`. Ordinary layers use Local KV at `j <= t`. | Earlier current-loop Local KV plus the Loop KV layer's own KV at `t`. |
| U-MoLT | MoLT Encoder with Loop KV, followed by MoLT Decoder with causal cross-attention to Decoder KV from `z^r`. | Current-loop encoder Local KV. |

Local slots always come from the attention input, with key normalization and RoPE applied once.
Sequence and depth sources share one softmax; the inclusive self diagonal is not duplicated.
`depth_sources="full"` implements the table above. `"first"` selects writer 0 once per participating loop,
deduplicating its current-loop self diagonal. `mola_layers=[]` disables depth retrieval.
For KV, `loop_kv_layers=None` selects every layer and `mola_layers=None` follows those layers;
for R, `mola_layers=None` selects every layer and `loop_kv_layers` must remain `None`.

## Direct use

Run from `language_tasks/BlaGPT`, using the dependencies in `requirements-umolt.txt`:

```python
import torch
from bla_gpt.molt import MoLTConfig, MoLTR, MoLTKV

config = MoLTConfig(
    vocab_size=128, hidden_size=64, num_heads=4, num_kv_heads=2,
    num_layers=4, intermediate_size=128, block_size=64,
)
residual_model = MoLTR(config)
kv_model = MoLTKV(config)
tokens = torch.randint(0, config.vocab_size, (2, 9))

# BlaGPT's targets are already shifted. -1 is the ignore index.
logits, loss = kv_model(tokens[:, :-1], tokens[:, 1:])
loss.backward()

residual_model.eval()
kv_model.eval()
with torch.no_grad():
    # Fixed N loops, with separate per-loop sequence caches.
    state = residual_model.new_fixed_loop_state(num_loops=2)
    prompt_logits, state = residual_model.fixed_loop_step(tokens[:, :4], state)
    next_logits, state = residual_model.fixed_loop_step(tokens[:, 4:5], state)

    # MoL-Hybrid-2: parallel two-loop prompt, then one full stack per token.
    prompt_logits, state = kv_model.prefill_mol_hybrid(tokens[:, :4], num_loops=2)
    next_logits, state = kv_model.mol_step(tokens[:, 4:5], state)
    generated = kv_model.generate(
        tokens[:1, :4], 8, temperature=0, schedule="mol_hybrid", num_loops=2)
```

`forward_fixed_loop` returns full logits and optional per-loop losses.
`model(inputs, targets)` returns `(logits, loss)` for BlaGPT; without targets its logits have shape `[B, 1, vocab]`.
Training uses normalized `loop_loss_weights` (default `[1, 2]`); eval uses final-loop CE.
`detach_loop_feedback` cuts gradients through `z^{r-1}` and R's preceding-loop Local KV.
The registration names are `--model_name molt_r`, `--model_name molt_kv`, and `--model_name umolt`.
Plain models use `num_layers`; U-MoLT uses `num_encoder_layers` and `num_decoder_layers`.
No new large-scale training recipes are supplied.

## Training memory

Set `checkpoint_loop_loss=True` on `MoLTConfig` or `UMoLTConfig` to recompute
the vocabulary projection and cross-entropy of intermediate loops during
backward. This trades one extra head projection per intermediate loop for
less saved activation memory. The final logits, per-loop losses and feedback
policy are unchanged. The default is off. Single-loop training and inference
do not checkpoint the head.

## Decoding schedules

| `generate(schedule=...)` | Prompt | Each generated token | Supported models |
| --- | --- | --- | --- |
| `"fixed_loop"` (default) | N parallel loops | N traversals, reusing per-loop sequence KV | R, KV, U |
| `"mol"` | Process tokens in order | One traversal, extending prefix Memory KV | KV, U |
| `"mol_hybrid"` | N parallel loops; project Memory KV from final `z^N` | One traversal, extending prefix Memory KV | KV, U |

`num_loops` selects N for Fixed-loop and MoL-Hybrid generation, defaulting to `num_eval_loops`.
`fixed_loop_step` accepts a prompt, a chunk or one continuation token. Its output matches
`forward_fixed_loop` over the complete prefix at the same N. Pass `last_token_only=True`
to return only the final logits. R's preceding-loop depth KV are transient for the current chunk,
while its sequence KV persists independently for each loop.

`mol_step` accepts one token; `forward_mol` processes a prefix in token order.
`forward_mol(..., last_token_only=True)` returns `[B, 1, vocab]`, skipping earlier prediction
heads and U-MoLT decoder queries/FFNs while still publishing all Memory KV and Decoder KV.
`generate(schedule="mol")` uses this path automatically; the default returns full prefix logits.
After a complete stack/encoder traversal, Memory KV projected from the current `loop_output`
are appended to Loop KV layers' caches. Publishing them after the traversal prevents same-position
feedback. Ordinary layers append their own Local KV. U's decoder separately caches each layer's
Decoder KV.

`prefill_mol_hybrid` returns last-prompt logits plus a MoL state. For both MoLT-KV and U-MoLT,
it keeps final-loop ordinary Local KV and initializes Memory KV by projecting the final normalized
loop output `z^N`. MoL-Hybrid-1 and MoL-Hybrid-2 set `num_loops=1` and `num_loops=2`, respectively.
U-MoLT also keeps Decoder KV from that final prefill loop.

U-MoLT only computes the last prompt query in its final decoder, while caching Decoder KV for every
prompt position. Its unsupervised intermediate decoder passes are skipped.
After prefill, earlier-loop caches are discarded. Depth KV are transient during a traversal.

**MoL and MoL-Hybrid generally differ from Fixed-loop computation.**
MoLT-R depends on same-position computation from the preceding loop and supports only Fixed-loop decoding.
Plain-stack states use `sequence_kv`; U-MoLT states use `encoder_kv` and `decoder_kv`.
Cache states belong to one request, are updated in place, and must stay within `block_size`.
Use the matching step function for each state type. `generate` temporarily enters eval mode and restores
the previous mode.

## Verification

```bash
python -m pytest tests/test_molt_decoding.py tests/test_mola_triton.py
```

Tests compare full-network predictions against independent dense matrix calculations,
cached chunks against full prefixes, MoL and MoL-Hybrid against cache-free references,
final-loop Memory KV and Decoder KV projections, causal visibility, cross-loop gradients, and greedy generation.
CUDA tests cover fused MoLA forward/backward, cached attention, grouped Memory KV,
parameter-cache invalidation, concurrent CUDA streams, and default dispatch.
With `mola_backend="auto"`, initial cached Fixed-loop/MoL-Hybrid prefill uses the same
FlashAttention/Triton MoLA path as full forward when supported. Evaluation without gradients
also uses dedicated single-token cached attention, including offset query positions,
and grouped Memory KV projection with fused Memory K RMSNorm/RoPE. These optimizations
are enabled by default in generation; CPU, FP32, and unsupported inputs fall back to eager.
Fused and eager attention use different BF16/FP16 rounding, so their logits need not be
bitwise identical.
Local checkpoint-validation reports under `reports/decoding_*/` are excluded from version control.

For another official BlaGPT clone, copy both `bla_gpt/molt.py` and `bla_gpt/u_molt.py`,
keeping `libs/mola_triton` at the same relative location. Preserve `.git` for registry discovery.
Parameter and API names follow the paper, with no aliases for earlier experimental component names.
Existing checkpoints using earlier names require explicit weight mapping.
