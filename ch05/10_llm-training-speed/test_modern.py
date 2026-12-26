"""Small CPU architecture tests and optional CUDA forward/backward parity checks."""

import importlib

import pytest
import torch
from modern_gpt import LOOP_CONFIG, MODERN_CONFIG, layer_order, rotate
from torch.nn import functional as F

train = importlib.import_module("03_train_from_scratch")


def tiny(config):
    return {**config, "emb_dim": 32, "n_heads": 4, "n_kv_heads": 2,
            "vocab_size": 128, "context_length": 16, "hidden_dim": 64}


def test_rope():
    x = torch.tensor([[[[1., 2., 3., 4.]]]])
    cos = torch.zeros(1, 1, 2)
    torch.testing.assert_close(rotate(x, cos, 1 - cos), torch.tensor([[[[-3., -4., 1., 2.]]]]))


def test_loop_shares_weights_and_accumulates_gradients():
    cfg = tiny(LOOP_CONFIG)
    loop = train.build_model(cfg)
    dense = train.build_model(tiny(MODERN_CONFIG))
    assert layer_order(cfg) == (0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7)
    assert len(loop.blocks) == 8
    for i, source in enumerate(loop.order):
        dense.blocks[i].load_state_dict(loop.blocks[source].state_dict())
    dense.tok_emb.load_state_dict(loop.tok_emb.state_dict())
    dense.out_head.load_state_dict(loop.out_head.state_dict())
    ids = torch.randint(0, 128, (2, 16))
    left, right = loop(ids), dense(ids)
    torch.testing.assert_close(left, right)
    left.square().mean().backward()
    right.square().mean().backward()
    torch.testing.assert_close(
        loop.blocks[2].att.qkv.weight.grad,
        dense.blocks[2].att.qkv.weight.grad + dense.blocks[6].att.qkv.weight.grad,
    )


@pytest.mark.parametrize("config", [MODERN_CONFIG, LOOP_CONFIG])
def test_causal_and_loss(config):
    model = train.build_model(tiny(config))
    ids = torch.randint(0, 128, (2, 16))
    logits = model(ids)
    torch.testing.assert_close(logits[:, :8], model(ids[:, :8]), atol=1e-6, rtol=1e-5)
    expected = F.cross_entropy(logits.flatten(0, 1), ids.flatten())
    torch.testing.assert_close(model(ids, targets=ids), expected)
    with pytest.raises(ValueError, match="context length"):
        model(ids.repeat(1, 2))


def test_config_checks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        train.build_model(tiny(MODERN_CONFIG), fused=True)
    with pytest.raises(ValueError, match="requires"):
        train.build_model(tiny(MODERN_CONFIG), fused_output=True)
    with pytest.raises(ValueError, match="GQA"):
        train.build_model({**tiny(MODERN_CONFIG), "n_kv_heads": 3})
    with pytest.raises(ValueError, match="loop depth"):
        layer_order({**LOOP_CONFIG, "loop_layers": 9})
    with pytest.raises(ValueError, match="modern"):
        train.build_model(train.GPT_CONFIG, fused=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Liger")
@pytest.mark.parametrize("fused_output", [False, True])
def test_fused_backward(fused_output):
    pytest.importorskip("liger_kernel")
    torch.manual_seed(123)
    # Force multiple output chunks and repeated backpropagation through one shared block.
    cfg = {**LOOP_CONFIG, "emb_dim": 128, "n_heads": 4, "n_kv_heads": 2, "vocab_size": 8192,
           "hidden_dim": 384, "n_layers": 3, "loop_layers": 1}
    a = train.build_model(cfg).cuda()
    b = train.build_model(cfg, fused=True, fused_output=fused_output).cuda()
    b.load_state_dict(a.state_dict())
    ids = torch.randint(0, cfg["vocab_size"], (2, 128), device="cuda")
    batch = (ids, ids.roll(-1, 1))
    device = torch.device("cuda")
    loss_a, _ = train.forward_loss(a, batch, device)
    loss_b, logits = train.forward_loss(b, batch, device)
    assert logits is None and loss_b.dtype == torch.float32
    torch.testing.assert_close(loss_b, loss_a, rtol=0, atol=1e-3)
    (loss_a / 16).backward()
    (loss_b / 16).backward()
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert (p.grad - q.grad).norm() < 0.04 * p.grad.norm()
    b.eval()
    eval_loss, scores = train.forward_loss(b, batch, device)
    assert scores.shape == (*ids.shape, cfg["vocab_size"])
    torch.testing.assert_close(eval_loss, loss_b, rtol=0, atol=1e-3)
