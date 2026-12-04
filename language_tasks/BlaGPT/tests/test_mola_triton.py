import pytest
import torch

from u_molt import UMoLT, UMoLTConfig, _joint_attention, _mola_triton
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
