"""Independent dense reference and cache equivalence checks for the minimal port."""

import pytest
import torch
from torch.nn import functional as F

from molt import MoLTConfig, MoLTKV, MoLTR
from u_molt import UMoLT, UMoLTConfig


def make_model(kind, **kwargs):
    torch.manual_seed(12)
    cfg = dict(vocab_size=31, hidden_size=32, num_heads=4, num_kv_heads=2,
               intermediate_size=48, block_size=32, mola_backend="eager",
               detach_loop_feedback=False)
    cfg.update(kwargs)
    if kind == "u":
        return UMoLT(UMoLTConfig(num_encoder_layers=3, num_decoder_layers=2, **cfg))
    return (MoLTR if kind == "r" else MoLTKV)(MoLTConfig(num_layers=3, **cfg))


def rms(x, norm):
    if isinstance(norm, torch.nn.Identity):
        return x
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.eps)
    return y if norm.weight is None else y * norm.weight


def rotary(x, theta):
    half = x.shape[-1] // 2
    phase = torch.arange(x.shape[1], device=x.device)[:, None] * (
        theta ** (-torch.arange(half, device=x.device).float() / half))[None]
    c, s = phase.cos()[None, :, None], phase.sin()[None, :, None]
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * c - b * s, b * c + a * s), -1)


def projection(attn, x, cfg, kind="loc"):
    shape = (*x.shape[:2], cfg.num_kv_heads, cfg.head_dim)
    k = F.linear(x, getattr(attn, f"k_{kind}_proj").weight).reshape(shape)
    v = F.linear(x, getattr(attn, f"v_{kind}_proj").weight).reshape(shape)
    return rotary(rms(k, getattr(attn, f"k_{kind}_norm")), cfg.rope_theta), v


def dense_attention(q, kv, depth, strict):
    """Assemble each token's visible sources explicitly, then normalize once."""
    groups = q.shape[2] // kv[0].shape[2]
    result = []
    for t in range(q.shape[1]):
        end = min(t if strict else t + 1, kv[0].shape[1])
        keys = [kv[0][:, :end]] + [slot[0][:, t:t + 1] for slot in depth]
        vals = [kv[1][:, :end]] + [slot[1][:, t:t + 1] for slot in depth]
        k, v = (torch.cat(a, 1).repeat_interleave(groups, 2) for a in (keys, vals))
        if k.shape[1] == 0:
            result.append(torch.zeros_like(q[:, t]))
        else:
            scores = torch.einsum("bhd,bkhd->bhk", q[:, t], k) / q.shape[-1] ** .5
            result.append(torch.einsum("bhk,bkhd->bhd", scores.softmax(-1), v))
    return torch.stack(result, 1)


def block_reference(block, h, cfg, kv, depth, strict):
    x = h if block.post_norm else rms(h, block.attn_norm)
    q = F.linear(x, block.attn.q_proj.weight).reshape(*x.shape[:2], cfg.num_heads, cfg.head_dim)
    q = rotary(rms(q, block.attn.q_norm), cfg.rope_theta)
    h = h + F.linear(dense_attention(q, kv, depth, strict).flatten(2), block.attn.o_proj.weight)
    if block.post_norm:
        h = rms(h, block.attn_norm)
        x = h
    else:
        x = rms(h, block.ffn_norm)
    h = h + F.linear(F.silu(F.linear(x, block.ffn.gate_proj.weight)) *
                     F.linear(x, block.ffn.up_proj.weight), block.ffn.down_proj.weight)
    return rms(h, block.ffn_norm) if block.post_norm else h


def reference_loop(model, embeddings, prev_loop_output=None, prev_local_kv=(),
                   decoder_prefix=None, prefix_local_kv=()):
    """Eqs. (1)-(7) evaluated with dense matrices, without model computation helpers."""
    cfg = model.config
    is_u = isinstance(model, UMoLT)
    layers = model.encoder.layers if is_u else model.layers
    mola_ids = cfg.mola_ids if is_u else model.mola_ids
    loop_kv_ids = cfg.loop_kv_ids if is_u else model.loop_kv_ids
    h, current_local_kv = embeddings, []
    for i, block in enumerate(layers):
        inp = h if block.post_norm else rms(h, block.attn_norm)
        own_kv = projection(block.attn, inp, cfg)
        sequence_kv = (projection(block.attn, prev_loop_output, cfg, "mem")
                       if i in loop_kv_ids and prev_loop_output is not None else own_kv)
        if prefix_local_kv and i not in loop_kv_ids:
            sequence_kv = tuple(torch.cat((past, new[:, -1:]), 1)
                                for past, new in zip(prefix_local_kv[i], own_kv))
        depth_kv = []
        if i in mola_ids:
            if cfg.depth_sources == "first":
                depth_kv = list(prev_local_kv[:1])
                if current_local_kv:
                    depth_kv.append(current_local_kv[0])
                elif i in loop_kv_ids:
                    depth_kv.append(own_kv)
            else:
                depth_kv = list(prev_local_kv) + current_local_kv + (
                    [own_kv] if i in loop_kv_ids else [])
        h = block_reference(block, h, cfg, sequence_kv, depth_kv, i in loop_kv_ids)
        current_local_kv.append(own_kv)
    if is_u:
        loop_output = rms(h, model.encoder.loop_output_norm)
        decoder_output = (loop_output if decoder_prefix is None else
                          torch.cat((decoder_prefix, loop_output[:, -1:]), 1))
        for block in model.decoder.layers:
            h = block_reference(block, h, cfg, projection(block.attn, decoder_output, cfg, "enc"),
                                [], False)
        prediction = rms(h, model.prediction_norm)
    else:
        prediction = loop_output = rms(h, model.loop_output_norm)
    return F.linear(prediction, model.lm_head.weight), loop_output, current_local_kv


def reference_fixed_loop(model, ids, loops):
    norm = model.encoder.embedding_norm if isinstance(model, UMoLT) else model.embedding_norm
    embeddings = rms(F.embedding(ids, model.embed_tokens.weight), norm)
    h, prev_loop_output, prev_local_kv = embeddings, None, ()
    for _ in range(loops):
        logits, loop_output, local_kv = reference_loop(model, h, prev_loop_output, prev_local_kv)
        if isinstance(model, MoLTR):
            h, prev_local_kv = loop_output, local_kv
        else:
            prev_loop_output = loop_output
    return logits, loop_output, local_kv


@pytest.mark.parametrize("kind", ["r", "kv", "u"])
@pytest.mark.parametrize("loops", [1, 2, 3])
@pytest.mark.parametrize("depth", ["full", "first"])
@pytest.mark.parametrize("placement", ["pre", "post"])
def test_dense_reference_and_cached_chunks(kind, loops, depth, placement):
    model = make_model(kind, depth_sources=depth, norm_placement=placement,
                       loop_kv_layers=None if kind == "r" else [0, 2], mola_layers=[0, 1, 2]).eval()
    ids = torch.randint(0, 31, (2, 7))
    expected, _, _ = reference_fixed_loop(model, ids, loops)
    actual = model.forward_fixed_loop(ids, num_loops=loops).logits
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    state = model.new_fixed_loop_state(loops)
    outputs = []
    for chunk in (ids[:, :1], ids[:, 1:4], ids[:, 4:]):
        logits, state = model.fixed_loop_step(chunk, state)
        outputs.append(logits)
    torch.testing.assert_close(torch.cat(outputs, 1), expected, atol=2e-6, rtol=2e-5)
    assert state["position"] == ids.shape[1]


@pytest.mark.parametrize("kind", ["kv", "u"])
@pytest.mark.parametrize("readers", [[], [0, 2]])
def test_mol_against_cache_free_reference(kind, readers):
    model = make_model(kind, loop_kv_layers=[0, 2], mola_layers=readers).eval()
    ids = torch.randint(0, 31, (2, 6))
    norm = model.encoder.embedding_norm if kind == "u" else model.embedding_norm
    embeddings = rms(F.embedding(ids, model.embed_tokens.weight), norm)
    prefix_loop_output, reference = embeddings[:, :0], []
    for end in range(1, ids.shape[1] + 1):
        logits, loop_output, _ = reference_loop(model, embeddings[:, :end], prefix_loop_output)
        reference.append(logits[:, -1:])
        prefix_loop_output = torch.cat((prefix_loop_output, loop_output[:, -1:]), 1)
    actual, state = model.forward_mol(ids[:, :3])
    tail, state = model.forward_mol(ids[:, 3:], state)
    torch.testing.assert_close(torch.cat((actual, tail), 1), torch.cat(reference, 1),
                               atol=2e-6, rtol=2e-5)
    caches = state["encoder_kv"] if kind == "u" else state["sequence_kv"]
    for i in (0, 2):
        torch.testing.assert_close(caches[i], projection(
            (model.encoder.layers if kind == "u" else model.layers)[i].attn,
            prefix_loop_output, model.config, "mem"))


@pytest.mark.parametrize("kind", ["kv", "u"])
@pytest.mark.parametrize("loops", [1, 2, 3])
def test_mol_hybrid_projects_final_loop_output(kind, loops):
    model = make_model(kind, loop_kv_layers=[0, 2]).eval()
    ids = torch.randint(0, 31, (2, 5))
    expected, loop_output, _ = reference_fixed_loop(model, ids, loops)
    logits, state = model.prefill_mol_hybrid(ids, loops)
    torch.testing.assert_close(logits, expected[:, -1:], atol=2e-6, rtol=2e-5)
    fixed = model.new_fixed_loop_state(loops)
    model.fixed_loop_step(ids, fixed, last_token_only=True)
    caches = state["encoder_kv"] if kind == "u" else state["sequence_kv"]
    layers = model.encoder.layers if kind == "u" else model.layers
    for i in range(3):
        expected_kv = (projection(layers[i].attn, loop_output, model.config, "mem")
                       if i in (0, 2) else
                       (fixed["encoder_kv"] if kind == "u" else fixed["sequence_kv"])[-1][i])
        torch.testing.assert_close(caches[i], expected_kv)
    assert state["position"] == 5
    if kind == "u":
        for block, cache in zip(model.decoder.layers, state["decoder_kv"]):
            torch.testing.assert_close(cache, projection(block.attn, loop_output, model.config, "enc"))
    token = torch.randint(0, 31, (2, 1))
    out, state = model.mol_step(token, state)
    assert out.shape == (2, 1, 31) and state["position"] == 6


@pytest.mark.parametrize("kind", ["kv", "u"])
@pytest.mark.parametrize("loops", [1, 2, 3])
def test_mol_hybrid_continuation_against_cache_free_reference(kind, loops):
    model = make_model(kind, loop_kv_layers=[0, 2]).eval()
    ids = torch.randint(0, 31, (2, 7))
    _, prefix_loop_output, prefix_local_kv = reference_fixed_loop(model, ids[:, :4], loops)
    norm = model.encoder.embedding_norm if kind == "u" else model.embedding_norm
    embeddings = rms(F.embedding(ids, model.embed_tokens.weight), norm)
    _, state = model.prefill_mol_hybrid(ids[:, :4], loops)
    for t in range(4, 7):
        expected, loop_output, local_kv = reference_loop(
            model, embeddings[:, :t + 1], prefix_loop_output,
            decoder_prefix=prefix_loop_output, prefix_local_kv=prefix_local_kv)
        actual, state = model.mol_step(ids[:, t:t + 1], state)
        torch.testing.assert_close(actual, expected[:, -1:], atol=2e-6, rtol=2e-5)
        prefix_loop_output = torch.cat((prefix_loop_output, loop_output[:, -1:]), 1)
        prefix_local_kv = [tuple(torch.cat((past, new[:, -1:]), 1)
                                for past, new in zip(previous, current))
                           for previous, current in zip(prefix_local_kv, local_kv)]


@pytest.mark.parametrize("kind", ["kv", "u"])
def test_stabilized_mol_hybrid_matches_mol_through_continuation(kind):
    model = make_model(kind).eval()
    ids = torch.randint(0, 31, (2, 7))
    expected, _ = model.forward_mol(ids)
    actual, state = model.prefill_mol_hybrid(ids[:, :4], num_loops=5)
    torch.testing.assert_close(actual, expected[:, 3:4], atol=2e-6, rtol=2e-5)
    for t in range(4, 7):
        actual, state = model.mol_step(ids[:, t:t + 1], state)
        torch.testing.assert_close(actual, expected[:, t:t + 1], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("kind", ["r", "kv", "u"])
def test_empty_depth_without_qk_norm(kind):
    model = make_model(kind, mola_layers=[], qk_norm=False).eval()
    ids = torch.randint(0, 31, (2, 4))
    expected, _, _ = reference_fixed_loop(model, ids, 2)
    state, outputs = model.new_fixed_loop_state(2), []
    for token in ids.split(1, dim=1):
        logits, state = model.fixed_loop_step(token, state)
        outputs.append(logits)
    torch.testing.assert_close(torch.cat(outputs, 1), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("kind", ["kv", "u"])
def test_first_writer_does_not_duplicate_ordinary_self_diagonal(kind):
    model = make_model(kind, loop_kv_layers=[1, 2], mola_layers=[0], depth_sources="first").eval()
    baseline = make_model(kind, loop_kv_layers=[1, 2], mola_layers=[], depth_sources="first").eval()
    ids = torch.randint(0, 31, (2, 5))
    # Writer 0 at layer 0 already exists on the inclusive sequence diagonal.
    torch.testing.assert_close(model.forward_fixed_loop(ids).logits,
                               baseline.forward_fixed_loop(ids).logits, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["r", "kv", "u"])
@pytest.mark.parametrize("detach", [False, True])
def test_training_contract_and_cross_loop_gradients(kind, detach):
    model = make_model(kind, detach_loop_feedback=detach)
    ids = torch.randint(0, 31, (2, 5))
    targets = torch.randint(0, 31, ids.shape)
    targets[0, -1] = -1
    loop_outputs = []
    norm = model.encoder.loop_output_norm if kind == "u" else model.loop_output_norm
    handle = norm.register_forward_hook(lambda _, inp, out: loop_outputs.append(out))
    result = model.forward_fixed_loop(ids, targets)
    handle.remove()
    gradient, = torch.autograd.grad(result.loop_losses[-1], loop_outputs[0],
                                   allow_unused=True, retain_graph=True)
    assert (gradient is None) == detach
    if gradient is not None:
        assert gradient.norm() > 0
    torch.testing.assert_close(result.loss, (result.loop_losses[0] + 2 * result.loop_losses[1]) / 3)
    final_ce = F.cross_entropy(result.logits.flatten(0, 1), targets.flatten(), ignore_index=-1)
    torch.testing.assert_close(result.loop_losses[-1], final_ce)
    result.loss.backward()
    if kind != "r":
        layers = model.encoder.layers if kind == "u" else model.layers
        assert layers[0].attn.k_mem_proj.weight.grad.norm() > 0
    else:
        assert not any("_mem_" in name for name, _ in model.named_parameters())
    model.eval()
    torch.testing.assert_close(model(ids, targets)[1], final_ce)
    assert model(ids)[0].shape == (2, 1, 31)


@pytest.mark.parametrize("kind", ["r", "kv", "u"])
def test_generation_and_causality(kind):
    model = make_model(kind)
    ids = torch.randint(0, 31, (2, 6))
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 31
    torch.testing.assert_close(model.forward_fixed_loop(ids).logits[:, :4],
                               model.forward_fixed_loop(changed).logits[:, :4])
    model.eval()
    expected = ids[:, :2]
    for _ in range(4):
        logits = model.forward_fixed_loop(expected, last_token_only=True).logits
        expected = torch.cat((expected, logits[:, -1].argmax(-1, keepdim=True)), 1)
    model.train()
    actual = model.generate(ids[:, :2], 4, temperature=0)
    assert torch.equal(actual, expected) and model.training
    if kind == "r":
        for schedule in ("mol", "mol_hybrid"):
            with pytest.raises(ValueError, match="fixed_loop"):
                model.generate(ids, 1, schedule=schedule)
    else:
        for schedule in ("mol", "mol_hybrid"):
            generated = model.generate(ids[:, :2], 4, temperature=0, schedule=schedule)
            assert generated.shape == (2, 6) and model.training
    with pytest.raises(ValueError, match="block_size"):
        model.generate(ids, 30)
    with pytest.raises(ValueError, match="schedule"):
        model.generate(ids, 1, schedule="unknown")


def assert_same_state(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_same_state(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_same_state(a, e)
    else:
        assert actual == expected


@pytest.mark.parametrize("kind", ["kv", "u"])
@pytest.mark.parametrize("prefix_length", [1, 5])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_mol_last_token_preserves_all_kv_and_continuation(kind, prefix_length, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = make_model(kind, loop_kv_layers=[0, 2]).eval().to(device=device, dtype=dtype)
    ids = torch.randint(0, 31, (2, prefix_length + 6), device=device)
    full, full_state = model.forward_mol(ids[:, :prefix_length])
    counts, handles = {}, []
    watched = {"head": model.lm_head}
    if kind == "u":
        watched.update({f"decoder_ffn_{i}": block.ffn
                        for i, block in enumerate(model.decoder.layers)})
        watched.update({f"decoder_kv_{i}": block.attn.k_enc_proj
                        for i, block in enumerate(model.decoder.layers)})
    for name, module in watched.items():
        counts[name] = 0

        def record(_module, _inputs, _output, name=name):
            counts[name] += 1

        handles.append(module.register_forward_hook(record))
    last, last_state = model.forward_mol(ids[:, :prefix_length], last_token_only=True)
    for handle in handles:
        handle.remove()
    assert last.shape == (2, 1, 31)
    torch.testing.assert_close(last, full[:, -1:], atol=0, rtol=0)
    assert_same_state(last_state, full_state)
    assert counts["head"] == 1
    if kind == "u":
        for i in range(len(model.decoder.layers)):
            assert counts[f"decoder_ffn_{i}"] == 1
            assert counts[f"decoder_kv_{i}"] == prefix_length
    # The optimization also works when extending an existing request in chunks.
    full, full_state = model.forward_mol(ids[:, prefix_length:prefix_length + 3], full_state)
    last, last_state = model.forward_mol(
        ids[:, prefix_length:prefix_length + 3], last_state, last_token_only=True)
    torch.testing.assert_close(last, full[:, -1:], atol=0, rtol=0)
    assert_same_state(last_state, full_state)
    for token in ids[:, prefix_length + 3:].split(1, dim=1):
        full, full_state = model.mol_step(token, full_state)
        last, last_state = model.mol_step(token, last_state)
        torch.testing.assert_close(last, full, atol=0, rtol=0)
        assert_same_state(last_state, full_state)


@pytest.mark.parametrize("kind", ["kv", "u"])
@torch.inference_mode()
def test_mol_generation_matches_full_prefix_predictions(kind):
    model = make_model(kind).eval()
    prompt = torch.randint(0, 31, (2, 5))
    logits, state = model.forward_mol(prompt)
    expected = prompt
    for i in range(4):
        token = logits[:, -1].argmax(-1, keepdim=True)
        expected = torch.cat((expected, token), 1)
        if i < 3:
            logits, state = model.mol_step(token, state)
    actual = model.generate(prompt, 4, temperature=0, schedule="mol")
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("kind", ["r", "kv", "u"])
@pytest.mark.parametrize("detach", [True, False])
def test_checkpoint_loop_loss(kind, detach):
    model = make_model(kind, detach_loop_feedback=detach, num_loops=3,
                       loop_loss_weights=[1., 0., 2.])
    ids = torch.randint(0, 31, (2, 5))
    targets = torch.randint(0, 31, ids.shape)
    targets[0] = -1
    expected = model.forward_fixed_loop(ids, targets)
    expected.loss.backward()
    grads = [p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    model.config.checkpoint_loop_loss = True
    actual = model.forward_fixed_loop(ids, targets)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loop_losses, expected.loop_losses)
    torch.testing.assert_close(actual.loss, expected.loss)
    actual.loss.backward()
    for p, grad in zip(model.parameters(), grads):
        torch.testing.assert_close(p.grad, grad)
