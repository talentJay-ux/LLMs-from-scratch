"""CPU regressions using a tiny local corpus. No Hub or GPU required."""

import importlib
import json
from types import SimpleNamespace

import fineweb_dataloader as fw
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

train = importlib.import_module("03_train_from_scratch")


class Encoder:
    eot_token = 127
    n_vocab = 128

    def encode_ordinary_batch(self, texts, num_threads):
        return [list(t.encode("ascii")) for t in texts]


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "test.parquet"
    text = "a b c. " * 100
    ids = [next(str(i) for i in range(1000) if fw.is_validation(str(i)) == v) for v in (False, True)]
    pq.write_table(
        pa.table(
            {
                "id": ids + ["skip", "skip2", "skip3"],
                "text": [text, text.upper(), "ignored", "ignored", " "],
                "language": ["en", "en", "en", "de", "en"],
                "language_score": [0.9, 1.0, 0.89, 1.0, 1.0],
            }
        ),
        path,
    )
    fw.prepare_shard(path, tmp_path, Encoder())
    return tmp_path


def test_local_data(corpus):
    train_set = fw.LocalBlocks(corpus, "train", 16)
    val = fw.LocalBlocks(corpus, "val", 16)
    assert len(train_set) == len(val) == 43
    assert set(val.files[0]) == set(b"A B C. ") | {127}
    assert set(train_set.files[0]) == set(b"a b c. ") | {127}
    assert train_set.files[0][-1] == 127
    assert sorted(train_set.order[0]) == list(range(len(train_set)))
    assert np.array_equal(train_set.order[0], fw.LocalBlocks(corpus, "train", 16).order[0])
    for i, (x, y) in enumerate(train_set):
        start = train_set.order[0][i] * 16
        expected = train_set.files[0][start : start + 17]
        assert x.tolist() == expected[:-1].tolist()
        assert y.tolist() == expected[1:].tolist()
    del train_set
    (corpus / "test/train.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="Truncated"):
        fw.LocalBlocks(corpus, "train", 16)


def test_content_overlap_across_shards():
    # "abc" occurs in train and val under different IDs. Its first token is
    # both the final target of block 0 and the first input of block 1.
    train_set = SimpleNamespace(files=[np.array([97, 98, 99, 127], dtype="<u2")])

    class Val:
        def __init__(self):
            self.length = 4
            self.files = [np.array([1, 2, 3, 127, 97, 98, 99, 127, 4, 5, 6, 7, 127], dtype="<u2")]
            self.order = [[2, 0, 1]]

        def __len__(self):
            return 3

    assert fw.held_out_indices(train_set, Val(), 127) == [0]


def test_schedule_and_alarm():
    def lr(step):
        return train.calculate_learning_rate(step, 30000, 2861, 3e-4)

    assert 0 < lr(1) < lr(2) < lr(2861) == 3e-4
    assert lr(2861) > lr(2862) > lr(30000) == lr(30001)
    assert lr(30000) == pytest.approx(3e-5)
    state = {"best_val": 4.0, "min_share": 0.1, "bad_evals": 0}
    bad = {"val_loss": 6.0, "top1_share": 0.9}
    assert not train.check_collapse(state, bad)
    assert not train.check_collapse(state, {"val_loss": 3.8, "top1_share": 0.8})
    assert [train.check_collapse(state, bad) for _ in range(3)] == [False, False, True]
    with pytest.raises(FloatingPointError):
        train.check_collapse(state, {"val_loss": float("nan"), "top1_share": 1.0})


def test_val_warning_does_not_stop_training():
    state = {"best_val": 4.0, "min_share": 0.1, "bad_evals": 0}
    for n in range(1, 4):
        assert not train.check_collapse(state, {"val_loss": 4.21, "top1_share": 0.1})
        assert state["val_warnings"] == n
    assert not train.check_collapse(state, {"val_loss": 4.1, "top1_share": 0.1})
    assert state["val_warnings"] == 0


@pytest.mark.parametrize("model_name", ("gpt", "modern", "loop"))
def test_resume_matches_uninterrupted(corpus, monkeypatch, model_name):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train.tiktoken, "get_encoding", lambda _: Encoder())
    monkeypatch.setattr(train, "generate_sample", lambda *a: "sample")
    monkeypatch.setattr(train, "run_probes", lambda *a: {"count": {"accuracy": 0.5}})
    cfg = {**train.MODEL_CONFIGS[model_name], "context_length": 16, "n_heads": 2, "n_layers": 1, "emb_dim": 16, "vocab_size": 128}
    if model_name != "gpt":
        cfg.update(n_kv_heads=1, hidden_dim=32)
    if model_name == "loop":
        cfg["loop_layers"] = 1
    args = SimpleNamespace(
        model=model_name,
        fused=False,
        fused_output=False,
        data=corpus,
        run=corpus / "base",
        peak_lr=3e-4,
        tokens_per_step=64,
        warmup_tokens=128,
        steps=4,
        batch_size=2,
        resume=False,
        stop_after=None,
        compile=False,
    )
    torch.set_num_threads(1)
    train.main(args, cfg)
    args.run, args.stop_after = corpus / "pilot", 2
    train.main(args, cfg)
    args.resume, args.stop_after = True, None
    train.main(args, cfg)
    a, b = (torch.load(corpus / p / "latest.pt", weights_only=True) for p in ("base", "pilot"))
    assert all(torch.equal(t, b["model"][k]) for k, t in a["model"].items())
    assert a["state"]["step"] == b["state"]["step"] == 4
    steps = [json.loads(line) for line in (args.run / "metrics.jsonl").read_text().splitlines()]
    assert [s["tokens"] for s in steps] == [64, 128, 192, 256]
    assert steps[1]["lr"] == 3e-4
    assert steps[-1]["lr"] == pytest.approx(3e-5)
    assert steps[-1]["probes"]["count"]["accuracy"] == 0.5
    with pytest.raises(ValueError, match="changed"):
        train.main(args, {**cfg, "n_layers": 2})
    args.peak_lr *= 2
    with pytest.raises(ValueError, match="changed"):
        train.main(args, cfg)
