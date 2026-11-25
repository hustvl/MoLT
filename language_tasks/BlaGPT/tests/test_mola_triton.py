import pytest
import torch

from u_molt import UMoLT, UMoLTConfig, _joint_attention, _mola_triton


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
        depth=tuple(zip(dk.unbind(2), dv.unbind(2))),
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
        detach_loop_memory=False,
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
        cached, _ = model.forward_recurrent(ids[:, :3])
        assert not calls
        model.config.mola_backend = "eager"
        ref, ref_loss = model(ids[:, :-1], ids[:, 1:])
        ref_cached, _ = model.forward_recurrent(ids[:, :3])
    assert not calls
    torch.testing.assert_close(logits, ref, atol=0.015, rtol=0.02)
    torch.testing.assert_close(loss, ref_loss, atol=0.005, rtol=0)
    torch.testing.assert_close(cached, ref_cached, atol=0, rtol=0)
    param = model.encoder.layers[0].attn.memory_k_proj.weight
    grad, = torch.autograd.grad(loss, param)
    ref_grad, = torch.autograd.grad(ref_loss, param)
    assert ref_grad.norm() > 0
    assert (grad - ref_grad).norm() <= 0.04 * ref_grad.norm()
