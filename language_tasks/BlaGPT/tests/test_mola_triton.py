import pytest
import torch

from u_molt import UMoLT, UMoLTConfig, _joint_attention, _mola_triton, _project_memory_kv
from molt import MoLTConfig, MoLTKV, MoLTR


def require_flash_mola(q, k, v):
    if _mola_triton is None or not _mola_triton.can_use_flash_mola(q, k, v):
        pytest.skip("Flash MoLA is unavailable on this GPU")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "strict,length,dtype",
    [(True, 1, torch.bfloat16), (True, 17, torch.bfloat16), (False, 33, torch.float16)],
)
def test_joint_attention_and_gradients_match_eager(strict, length, dtype):
    torch.manual_seed(42)
    shapes = [(2, length, 12, 64), *[(2, length, 3, 64)] * 2,
              *[(2, length, 3, 3, 64)] * 2]
    args = [torch.randn(s, device="cuda", dtype=dtype, requires_grad=True) for s in shapes]
    require_flash_mola(*args[:3])
    out = _mola_triton.flash_mola(*args, strict=strict)

    ref_args = [x.detach().float().requires_grad_() for x in args]
    q, k, v, dk, dv = ref_args
    ref = _joint_attention(
        q, (k, v), torch.arange(length, device="cuda"), strict=strict,
        depth_kv=tuple(zip(dk.unbind(2), dv.unbind(2))),
    )
    grad = torch.randn_like(out)
    actual = (out, *torch.autograd.grad(out, args, grad))
    expected = (ref, *torch.autograd.grad(ref, ref_args, grad.float()))
    for a, e in zip(actual, expected):
        error = (a.float() - e).norm()
        assert error <= 0.01 * e.norm() + 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_default_model_uses_flash_only_for_parallel_mola(monkeypatch):
    torch.manual_seed(42)
    k = torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.bfloat16)
    require_flash_mola(k, k, k)
    model = UMoLT(UMoLTConfig(
        vocab_size=64, hidden_size=256, num_heads=4, num_kv_heads=1,
        num_encoder_layers=2, num_decoder_layers=1, intermediate_size=128,
        block_size=32, loop_kv_layers=[0], mola_layers=[0, 1],
        detach_loop_feedback=False,
    )).cuda()
    ids = torch.randint(0, 64, (2, 13), device="cuda")
    kernel = _mola_triton.flash_mola
    calls = []

    def record(*args, strict):
        calls.append(strict)
        return kernel(*args, strict=strict)

    monkeypatch.setattr(_mola_triton, "flash_mola", record)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, loss = model(ids[:, :-1], ids[:, 1:])
        assert calls == [True, False, True, False]
        calls.clear()
        cached, _ = model.forward_mol(ids[:, :3])
        assert not calls
        model.config.mola_backend = "eager"
        ref, ref_loss = model(ids[:, :-1], ids[:, 1:])
        ref_cached, _ = model.forward_mol(ids[:, :3])
    assert not calls
    torch.testing.assert_close(logits, ref, atol=0.015, rtol=0.02)
    torch.testing.assert_close(loss, ref_loss, atol=0.005, rtol=0)
    torch.testing.assert_close(cached, ref_cached, atol=0, rtol=0)
    param = model.encoder.layers[0].attn.k_mem_proj.weight
    grad, = torch.autograd.grad(loss, param)
    ref_grad, = torch.autograd.grad(ref_loss, param)
    assert ref_grad.norm() > 0
    assert (grad - ref_grad).norm() <= 0.04 * ref_grad.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("model_class", [MoLTR, MoLTKV])
def test_plain_models_flash_logits_and_gradients_match_eager(model_class):
    torch.manual_seed(42)
    probe = torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.bfloat16)
    require_flash_mola(probe, probe, probe)
    model = model_class(MoLTConfig(
        vocab_size=64, hidden_size=256, num_heads=4, num_kv_heads=1,
        num_layers=3, intermediate_size=128, block_size=32, detach_loop_feedback=False,
    )).cuda()
    ids = torch.randint(0, 64, (2, 13), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, loss = model(ids[:, :-1], ids[:, 1:])
        model.config.mola_backend = "eager"
        reference, reference_loss = model(ids[:, :-1], ids[:, 1:])
    torch.testing.assert_close(logits, reference, atol=0.015, rtol=0.02)
    torch.testing.assert_close(loss, reference_loss, atol=0.005, rtol=0)
    param = (model.layers[0].attn.k_mem_proj.weight if model_class is MoLTKV
             else model.layers[0].attn.k_loc_proj.weight)
    gradient, = torch.autograd.grad(loss, param)
    reference_gradient, = torch.autograd.grad(reference_loss, param)
    assert reference_gradient.norm() > 0
    assert (gradient - reference_gradient).norm() <= 0.04 * reference_gradient.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind,schedule", [
    ("r", "fixed_loop"), ("kv", "fixed_loop"), ("u", "fixed_loop"),
    ("kv", "mol_hybrid"), ("u", "mol_hybrid"),
])
@pytest.mark.parametrize("loops", [1, 2])
@torch.inference_mode()
def test_cached_initial_prefill_uses_flash_but_continuation_does_not(
        kind, schedule, loops, monkeypatch):
    torch.manual_seed(42)
    probe = torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.bfloat16)
    require_flash_mola(probe, probe, probe)
    cfg = dict(vocab_size=64, hidden_size=256, num_heads=4, num_kv_heads=1,
               intermediate_size=128, block_size=32, mola_layers=[0, 1, 2])
    if kind == "u":
        model = UMoLT(UMoLTConfig(
            num_encoder_layers=3, num_decoder_layers=2, loop_kv_layers=[0, 2], **cfg))
    else:
        model = (MoLTR if kind == "r" else MoLTKV)(MoLTConfig(
            num_layers=3, loop_kv_layers=None if kind == "r" else [0, 2], **cfg))
    model = model.eval().cuda().to(torch.bfloat16)
    ids = torch.randint(0, 64, (2, 16), device="cuda")
    kernel, calls = _mola_triton.flash_mola, []

    def record(*args, strict):
        calls.append((strict, args[0].shape[1], args[1].shape[1]))
        return kernel(*args, strict=strict)

    monkeypatch.setattr(_mola_triton, "flash_mola", record)

    def prefill():
        if schedule == "fixed_loop":
            return model.fixed_loop_step(
                ids[:, :13], model.new_fixed_loop_state(loops), last_token_only=True)
        return model.prefill_mol_hybrid(ids[:, :13], loops)

    actual, state = prefill()
    expected_strict = ([False] * (2 + 3 * (loops - 1)) if kind == "r"
                       else [True, False, True] * loops)
    assert calls == [(strict, 13, 13) for strict in expected_strict]
    calls.clear()
    whole = model.forward_fixed_loop(ids[:, :13], num_loops=loops, last_token_only=True).logits
    torch.testing.assert_close(actual, whole, atol=0, rtol=0)
    calls.clear()
    if schedule == "fixed_loop":
        tail, _ = model.fixed_loop_step(ids[:, 13:], state)
    else:
        tail = torch.cat([model.mol_step(token, state)[0]
                          for token in ids[:, 13:].split(1, dim=1)], 1)
    assert not calls
    model.config.mola_backend = "eager"
    reference, reference_state = prefill()
    if schedule == "fixed_loop":
        reference_tail, _ = model.fixed_loop_step(ids[:, 13:], reference_state)
    else:
        reference_tail = torch.cat([model.mol_step(token, reference_state)[0]
                                    for token in ids[:, 13:].split(1, dim=1)], 1)
    torch.testing.assert_close(actual, reference, atol=0.015, rtol=0.02)
    torch.testing.assert_close(tail, reference_tail, atol=0.02, rtol=0.03)
    assert not calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("strict,length,slots,position", [
    (True, 0, 0, 0), (True, 1, 0, 0), (True, 1, 3, 0),
    (False, 17, 0, 7), (True, 257, 3, 128), (False, 1025, 3, 1024),
    (True, 1025, 0, 0),
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_cached_attention_matches_dense_with_aliases_and_strides(strict, length, slots, position, dtype):
    torch.manual_seed(43)
    q = torch.randn((2, 1, 12, 64), device="cuda", dtype=dtype)
    k, v = [torch.randn((2, length, 6, 64), device="cuda", dtype=dtype)[:, :, ::2]
            for _ in range(2)]
    slot = tuple(torch.randn((2, 1, 6, 64), device="cuda", dtype=dtype)[:, :, ::2]
                 for _ in range(2))
    # Different strides and duplicate pointers must both retain their semantics.
    depth = (slot, tuple(x.contiguous() for x in slot), slot) if slots else ()
    pos = torch.tensor([position], device="cuda")
    if _mola_triton is None or not _mola_triton.can_use_cached_attention(q, k, v, pos, depth):
        pytest.skip("Cached attention is unavailable")
    workspace = {}
    actual = _mola_triton.cached_attention(q, k, v, pos, strict=strict, depth_kv=depth,
                                         workspace=workspace)
    ref = _joint_attention(q, (k, v), pos, strict=strict, depth_kv=depth)
    torch.testing.assert_close(actual, ref, atol=0.004, rtol=0.005)
    snapshot = actual.clone()
    _mola_triton.cached_attention(-q, k, v, pos, strict=strict, depth_kv=depth,
                                 workspace=workspace)
    assert torch.equal(actual, snapshot)  # Outputs must never alias reusable scratch.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["kv", "u"])
def test_default_decode_dispatch_and_training_fallback(kind, monkeypatch):
    cfg = dict(vocab_size=64, hidden_size=256, num_heads=4, num_kv_heads=1,
               intermediate_size=128, block_size=32)
    model = (MoLTKV(MoLTConfig(num_layers=3, **cfg)) if kind == "kv" else
             UMoLT(UMoLTConfig(num_encoder_layers=3, num_decoder_layers=2, **cfg)))
    model = model.eval().cuda().bfloat16()
    ids = torch.randint(0, 64, (1, 4), device="cuda")
    calls = {"attention": 0, "memory": 0}
    attention, memory = _mola_triton.cached_attention, _mola_triton.grouped_memory_kv

    def record_attention(*args, **kwargs):
        calls["attention"] += 1
        return attention(*args, **kwargs)

    def record_memory(*args, **kwargs):
        calls["memory"] += 1
        return memory(*args, **kwargs)

    monkeypatch.setattr(_mola_triton, "cached_attention", record_attention)
    monkeypatch.setattr(_mola_triton, "grouped_memory_kv", record_memory)
    keys = tuple(model.state_dict())
    output = model.generate(ids, 3, temperature=0, schedule="mol")
    assert output.shape == (1, 7)
    assert calls["attention"] > 0 and calls["memory"] == 6
    assert tuple(model.state_dict()) == keys
    calls.update(attention=0, memory=0)
    model.config.mola_backend = "eager"
    model.generate(ids, 3, temperature=0, schedule="mol")
    assert calls == dict(attention=0, memory=0)
    model.config.mola_backend = "auto"
    model.train()
    with torch.no_grad():
        model.forward_mol(ids)
    assert calls == dict(attention=0, memory=0)
    # Gradient-enabled eval and unsupported FP32 keep the eager computation.
    model.eval()
    model(ids[:, :1], ids[:, 1:2])[1].backward()
    assert calls == dict(attention=0, memory=0)
    model.float()
    model.forward_mol(ids)
    assert calls == dict(attention=0, memory=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("readers", [[], [0, 2, 4], list(range(6))])
@pytest.mark.parametrize("qk_norm", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_grouped_memory_matches_readers_and_refreshes_parameters(readers, qk_norm, dtype):
    model = MoLTKV(MoLTConfig(
        vocab_size=64, hidden_size=256, num_heads=4, num_kv_heads=1,
        num_layers=6, intermediate_size=128, block_size=2048,
        loop_kv_layers=readers, qk_norm=qk_norm,
    )).eval().cuda().to(dtype)
    source = torch.randn((2, 1, 256), device="cuda", dtype=dtype)
    positions = torch.tensor([1031], device="cuda")
    keys = tuple(model.state_dict())

    def check():
        actual = _project_memory_kv(model, model.layers, readers, source, positions)
        expected = [model.layers[i].attn.project_memory_kv(source, positions) for i in readers]
        for a, e in zip(actual, expected):
            for x, y in zip(a, e):
                torch.testing.assert_close(x, y, atol=0.006, rtol=0.01)
        return getattr(model, "_memory_kv_projection", None)

    with torch.no_grad():
        first = check()
        assert check() is first
        if readers:
            model.layers[readers[0]].attn.k_mem_proj.weight.add_(0.03)
            second = check()
            assert second is not first
            updated = {k: v.clone() + 0.001 for k, v in model.state_dict().items()}
            model.load_state_dict(updated)
            third = check()
            assert third is not second
            model.to(torch.float32)
            source = source.float()
            check()  # FP32 fallback after dtype movement.
        assert tuple(model.state_dict()) == keys


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_untracked_memory_parameters_do_not_reuse_stale_pack():
    model = MoLTKV(MoLTConfig(
        vocab_size=64, hidden_size=256, num_heads=4, num_kv_heads=1,
        num_layers=3, intermediate_size=128,
    )).eval().cuda().bfloat16()
    source = torch.randn((1, 1, 256), device="cuda", dtype=torch.bfloat16)
    pos = torch.tensor([17], device="cuda")
    before = _project_memory_kv(model, model.layers, model.loop_kv_ids, source, pos)
    model.layers[0].attn.v_mem_proj.weight.add_(0.1)
    after = _project_memory_kv(model, model.layers, model.loop_kv_ids, source, pos)
    assert not torch.equal(before[0][1], after[0][1])
    reference = model.layers[0].attn.project_memory_kv(source, pos)
    torch.testing.assert_close(after[0][1], reference[1], atol=0.006, rtol=0.01)
    assert not hasattr(model, "_memory_kv_projection")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.no_grad()
def test_cached_attention_workspace_isolated_between_cuda_streams():
    q = torch.randn((2, 1, 4, 64), device="cuda", dtype=torch.bfloat16)
    k, v = [torch.randn((2, 1025, 1, 64), device="cuda", dtype=q.dtype) for _ in range(2)]
    pos = torch.tensor([1024], device="cuda")
    negative_q = -q
    default = torch.cuda.current_stream()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    workspace, results = {}, []
    for stream, query in zip(streams, (q, negative_q)):
        stream.wait_stream(default)
        with torch.cuda.stream(stream):
            results.append(_mola_triton.cached_attention(query, k, v, pos, workspace=workspace))
    for stream in streams:
        default.wait_stream(stream)
    assert len(workspace) == 2
    assert len({part.data_ptr() for part, _ in workspace.values()}) == 2
    for actual, query in zip(results, (q, negative_q)):
        torch.testing.assert_close(actual, _joint_attention(query, (k, v), pos),
                                   atol=0.004, rtol=0.005)
