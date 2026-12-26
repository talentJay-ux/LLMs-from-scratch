"""Exercise the pinned-source pipeline without a network or tokenizer download."""

import hashlib
import json

import distill_open as corpus
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


class Characters:
    @staticmethod
    def encode_ordinary(text):
        return list(text)


def row(prompt, answer="A short response."):
    return {"source": corpus.SUBSET,
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    rows = [
        row("  What is a tree?  ", " A perennial plant.  "),
        row("WHAT is   a tree?"),
        row("Name a large city.", "Tokyo."),
        row("Describe a lake.", ""),
        row("Discuss a movie."),
        row("Can you elaborate?", "<|endoftext|>"),
        row("x" * 193),
        row("Repeat a word.", "x" * 385),
        {**row("Ignored source."), "source": "other"},
        {"source": corpus.SUBSET, "messages": [{"role": "assistant", "content": "No prompt."}]},
    ]
    rows[0]["messages"].extend(row("Follow up please.")["messages"])
    path = tmp_path / corpus.SHARD
    pq.write_table(pa.Table.from_pylist(rows), path)
    monkeypatch.setattr(corpus, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return tmp_path


def test_reproducible_clean_pairs(cache):
    output = cache / "subdir" / "open.jsonl"
    corpus.prepare(cache, output, 2, Characters())
    content = output.read_bytes()
    rows = [json.loads(line) for line in content.splitlines()]
    assert [item["row"] for item in rows] == [1, 3]
    assert rows[0]["prompt"] == "What is a tree?"
    assert rows[0]["answer"] == "A perennial plant."
    assert all(item["source"] == "open" and item["revision"] == corpus.REVISION for item in rows)
    corpus.prepare(cache, output, 2, Characters())
    assert content == output.read_bytes()
    with pytest.raises(ValueError, match="Not enough"):
        corpus.prepare(cache, output, 3, Characters())
    assert content == output.read_bytes()


def test_reject_corrupt_shard(cache, monkeypatch):
    path = cache / corpus.SHARD
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        corpus.get_shard(cache)
    path.unlink()

    def fake_download(cmd, check):
        assert check and cmd[-1] == corpus.URL
        assert f"/{corpus.REVISION}/data/train-" in cmd[-1]
        corpus.Path(cmd[cmd.index("-o") + 1]).write_bytes(b"incomplete")

    monkeypatch.setattr(corpus.subprocess, "run", fake_download)
    with pytest.raises(ValueError, match="SHA-256"):
        corpus.get_shard(cache)
    assert not list(cache.iterdir())
