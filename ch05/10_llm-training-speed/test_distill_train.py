"""CPU checks for the student path without downloading model weights or tokenizer files."""

import json
from types import SimpleNamespace

import distill_train as sft
import pytest
import torch
from torch.nn import functional as F


class Characters:
    n_vocab = 128
    eot_token = 127

    @staticmethod
    def encode_ordinary(text):
        return list(map(ord, text))

    encode = encode_ordinary

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))


def write(path, pairs):
    path.write_text("".join(json.dumps({"source": s, "prompt": p, "answer": a}) + "\n" for s, p, a in pairs))


def test_supervision_and_leakage(tmp_path):
    path = tmp_path / "rows.jsonl"
    write(path, [("open", "Test me", "abc"), ("program", "x", "y")])
    seen = set()
    rows = sft.load_pairs(path, Characters, 128, seen)
    prefix = Characters.encode("Question: Test me\nAnswer:")
    answer = Characters.encode(" abc")
    assert rows[0].inputs.tolist() == prefix + answer
    assert rows[0].labels.tolist() == [-100] * (len(prefix) - 1) + answer + [127]
    x, y, count = next(sft.batches(rows, 2))
    assert count == len(answer) + 1 + len(" y") + 1
    assert x.shape == y.shape
    assert (y[0, len(rows[1].labels):] == -100).all()
    with pytest.raises(ValueError, match="context"):
        sft.load_pairs(path, Characters, len(rows[0].inputs) - 1, set())
    write(path, [("teacher", " TEST   me ", "different")])
    with pytest.raises(ValueError, match="Duplicate"):
        sft.load_pairs(path, Characters, 128, seen)


def test_per_source_exact_match_and_token_weighting(monkeypatch):
    class NextCharacter(torch.nn.Module):
        def forward(self, ids):
            output = F.one_hot(ids + 1, 129).float()
            output[..., 128] = 2  # greedy decoding must ignore this padded vocabulary entry
            return output

    rows = [
        sft.Example("program", torch.tensor([1, 126]), torch.tensor([-100, 127])),
        sft.Example("open", torch.tensor([2, 3, 4]), torch.tensor([-100, 4, 127])),
        sft.Example("open", torch.tensor([126]), torch.tensor([127])),
    ]
    model = NextCharacter()
    monkeypatch.setattr(sft, "run_probes", lambda *a: {})
    report = sft.evaluate(model, rows, Characters, torch.device("cpu"), 2)
    assert report["by_source"]["program"]["exact_match"] == 1
    assert report["by_source"]["open"]["exact_match"] == 0.5
    x, y, n = next(sft.batches(rows, 3))
    assert n == 4
    expected = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    assert report["val_loss"] == pytest.approx(expected.item())


def test_accumulation_matches_padded_update(tmp_path):
    path = tmp_path / "train.jsonl"
    write(path, [("program", "a", "b"), ("teacher", "two", "much longer answer")])
    rows = sft.load_pairs(path, Characters, 128, set())
    model = torch.nn.Embedding(128, 128)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    x, y, n = next(sft.batches(rows, 2))
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    grad, = torch.autograd.grad(loss, model.parameters())
    expected = model.weight.detach() - grad
    metrics = sft.train_epoch(model, rows, optimizer, torch.device("cpu"), 1, 1)
    assert metrics["answer_tokens"] == n
    assert metrics["train_loss"] == pytest.approx(loss.item())
    torch.testing.assert_close(model.weight, expected)


def test_student_preserves_source_and_measures_base(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sft.tiktoken, "get_encoding", lambda name: Characters)
    cfg = {**sft.pretrain.MODERN_CONFIG, "n_layers": 1, "emb_dim": 16, "hidden_dim": 32, "n_heads": 2,
           "n_kv_heads": 1, "vocab_size": 128, "context_length": 128}
    source = sft.pretrain.build_model(cfg)
    state = {"step": 30000, "schedule": {"config": cfg, "tokens_per_step": 131072}}
    path = tmp_path / "base.pt"
    torch.save({"state": state, "model": source.state_dict()}, path)
    original = path.read_bytes()
    write(tmp_path / "train.jsonl", [("program", "2+1", "3"), ("teacher", "What color is grass?", "Green")])
    write(tmp_path / "val.jsonl", [("program", "3+4", "7"), ("open", "Translate hello", "hola")])
    args = SimpleNamespace(checkpoint=path, data=tmp_path, run=tmp_path / "student",
                           batch_size=1, epochs=1, lr=1e-5, fused=False)
    sft.main(args)
    assert path.read_bytes() == original
    base, tuned = [json.loads(line) for line in (args.run / "metrics.jsonl").read_text().splitlines()]
    assert base["epoch"] == 0 and tuned["epoch"] == 1
    assert set(tuned["by_source"]) == {"open", "program"}
    assert "count" in base["probes"]
    student = torch.load(args.run / "best.pt", weights_only=True)
    assert student["state"] == state
    assert student["source_step"] == 30000
    assert student["beats_baseline"] == (tuned["val_loss"] < base["val_loss"])
    assert not torch.equal(student["model"]["out_head.weight"], source.out_head.weight)
    assert not (args.run / "best.tmp").exists()
    with pytest.raises(FileExistsError):
        sft.main(args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Liger")
def test_chunked_output_ignores_prompt_and_padding():
    pytest.importorskip("liger_kernel")
    device = torch.device("cuda")
    torch.manual_seed(123)
    cfg = {**sft.pretrain.MODERN_CONFIG, "n_layers": 1, "emb_dim": 128, "hidden_dim": 384,
           "n_heads": 4, "n_kv_heads": 2, "vocab_size": 8192}
    ref = sft.pretrain.build_model(cfg).to(device)
    fused = sft.pretrain.build_model(cfg, fused=True, fused_output=True).to(device)
    fused.load_state_dict(ref.state_dict())
    inputs = torch.randint(0, cfg["vocab_size"], (2, 128))
    labels = inputs.roll(-1, 1)
    labels[:, :29] = -100
    labels[1, 50:] = -100
    loss, _ = sft.pretrain.forward_loss(ref, (inputs, labels), device)
    chunked, _ = sft.pretrain.forward_loss(fused, (inputs, labels), device)
    torch.testing.assert_close(chunked, loss, rtol=0, atol=1e-3)
    loss.backward()
    chunked.backward()
    diff = (ref.out_head.weight.grad - fused.out_head.weight.grad).norm()
    assert diff < 0.04 * ref.out_head.weight.grad.norm()
