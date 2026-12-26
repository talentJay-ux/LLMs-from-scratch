"""Prepare FineWeb shards once for 03. Example 04 keeps its streaming API.

    python -m pip install torch numpy tiktoken pyarrow huggingface_hub tensorboard
    python fineweb_dataloader.py --data ~/fineweb --download

Already have the Parquet files? Put them in ~/fineweb/raw and omit --download.
Each shard gets train.bin, val.bin and metadata.json. Keep them together.
"""
import argparse
import hashlib
import json
import zlib
from bisect import bisect_right
from pathlib import Path

import numpy as np
import tiktoken
import torch
from torch.utils.data import DataLoader, IterableDataset
from torch.utils.data import Dataset as TorchDataset

MIN_LANGUAGE_SCORE = 0.9

def is_en_high_conf(ex):
    if ex.get("language") != "en":
        return False
    if not (ex.get("language_score") or 0.0) >= MIN_LANGUAGE_SCORE:
        return False
    for k in ("text", "content", "body", "document"):
        if isinstance(ex.get(k), str) and ex[k].strip():
            return True
    return False

def to_text(ex):
    for k in ("text","content","body","document"):
        v = ex.get(k)
        if isinstance(v, str) and v.strip():
            return {"text": v}
    return {"text": ""}

class TokenBlockIterableDataset(IterableDataset):
    def __init__(self, stream, encoder, max_length=1024, add_eot=True):
        self.stream = stream
        self.max_length = max_length
        self.add_eot = add_eot
        self.enc = encoder
        self.EOT = encoder.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    def __iter__(self):
        buf = []
        for ex in self.stream:  # Hugging Face already partitions shards by worker.
            if not ex:
                continue
            text = ex.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue

            toks = self.enc.encode(text, allowed_special={"<|endoftext|>"})
            # append EOT token to the end of text
            if self.add_eot:
                toks.append(self.EOT)

            buf.extend(toks)
            while len(buf) >= self.max_length + 1:
                x = torch.tensor(buf[:self.max_length], dtype=torch.long)
                y = torch.tensor(buf[1:self.max_length+1], dtype=torch.long)
                yield x, y
                del buf[:self.max_length]    


class FixedPairsDataset(TorchDataset):
    def __init__(self, pairs):
        self.pairs = pairs  # list of (x, y) tensors

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def materialize_from_loader(loader, max_batches=32):
    pairs = []
    for i, (x, y) in enumerate(loader):
        pairs.extend(list(zip(x, y)))
        if (i + 1) >= max_batches:
            break
    return FixedPairsDataset(pairs)


def make_fixed_eval_loaders(train_loader,
                            val_loader,
                            max_train_batches=8,
                            max_val_batches=16):
    # 继承原 loader 的关键参数
    train_bs = getattr(train_loader, "batch_size", 1) or 1
    val_bs   = getattr(val_loader, "batch_size", 1) or 1
    pin_train = getattr(train_loader, "pin_memory", False)
    pin_val   = getattr(val_loader, "pin_memory", False)

    # 固化前 N 个 batch
    fixed_train_eval = materialize_from_loader(train_loader, max_batches=max_train_batches)
    fixed_val_eval   = materialize_from_loader(val_loader,   max_batches=max_val_batches)

    # 包成新的（map-style）DataLoader
    train_eval_loader = DataLoader(
        fixed_train_eval,
        batch_size=train_bs,
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=pin_train,
    )
    val_eval_loader = DataLoader(
        fixed_val_eval,
        batch_size=val_bs,
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=pin_val,
    )
    return train_eval_loader, val_eval_loader

def get_fineweb_loaders(max_length=1024, batch_size=32, val_mod=100, num_workers=0, add_eot=True):
    """
    train_loader, val_loader
    """
    from datasets import load_dataset

    fineweb = load_dataset("HuggingFaceFW/fineweb", split="train", streaming=True)
    fineweb = fineweb.filter(is_en_high_conf)
    fineweb = fineweb.map(to_text)

    train_stream = fineweb.filter(lambda ex, idx: (idx % val_mod) != 0, with_indices=True)
    val_stream   = fineweb.filter(lambda ex, idx: (idx % val_mod) == 0, with_indices=True)

    enc = tiktoken.get_encoding("gpt2")
    train_ds = TokenBlockIterableDataset(train_stream, encoder=enc, max_length=max_length, add_eot=add_eot)
    val_ds   = TokenBlockIterableDataset(val_stream,   encoder=enc, max_length=max_length, add_eot=add_eot)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


# Example 03. Each raw file becomes a pair of flat arrays of GPT-2 token IDs.
REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"


def is_validation(doc_id):
    return zlib.crc32(doc_id.encode("utf-8")) % 100 == 0


def prepare_shard(source, root, encoder, threads=6):
    import pyarrow.parquet as pq

    output = root / source.stem
    if (output / "metadata.json").exists():
        meta = json.loads((output / "metadata.json").read_text())
        if meta.get("source_bytes", source.stat().st_size) != source.stat().st_size:
            raise ValueError(f"Source changed: {source}. Prepare in a new directory.")
        return
    # An interrupted conversion never exposes a partial shard to the trainer.
    temp = root / (source.stem + ".partial")
    temp.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    docs = {"train": 0, "val": 0}
    hashes = {split: hashlib.sha256() for split in counts}
    parquet = pq.ParquetFile(source)
    columns = ["id", "text", "language", "language_score"]
    with (temp / "train.bin").open("wb") as train, (temp / "val.bin").open("wb") as val:
        for batch in parquet.iter_batches(batch_size=2048, columns=columns):
            rows = [r for r in batch.to_pylist() if is_en_high_conf(r)]
            tokens = encoder.encode_ordinary_batch([r["text"] for r in rows], num_threads=threads)
            buffers = {"train": [], "val": []}
            for row, ids in zip(rows, tokens):
                split = "val" if is_validation(row["id"]) else "train"
                buffers[split].extend(ids)
                buffers[split].append(encoder.eot_token)
                docs[split] += 1
            for split, file in (("train", train), ("val", val)):
                data = np.asarray(buffers[split], dtype="<u2")
                file.write(data)
                hashes[split].update(data)
                counts[split] += len(data)

    meta = {
        "source": source.name,
        "source_bytes": source.stat().st_size,
        "rows": parquet.metadata.num_rows,
        "documents": docs,
        "tokens": counts,
        "sha256": {s: h.hexdigest() for s, h in hashes.items()},
    }
    (temp / "metadata.json").write_text(json.dumps(meta, indent=2))
    temp.rename(output)
    print(source.name, "documents", docs, "tokens", counts, flush=True)


class LocalBlocks(TorchDataset):
    """Shuffle blocks within each file, so RAM only needs to cache one file at a time."""

    def __init__(self, root, split, length=1024, seed=123):
        self.length = length
        self.files, self.order, self.fingerprints = [], [], []
        self.offsets = [0]
        for path in sorted(Path(root).glob("*/metadata.json")):
            if path.parent.name.endswith(".partial"):
                continue
            meta = json.loads(path.read_text())
            file = path.parent / f"{split}.bin"
            count = meta["tokens"][split]
            if file.stat().st_size != 2 * count:
                raise ValueError(f"Truncated token file: {file}")
            self.fingerprints.append(meta["sha256"][split])
            n = (count - 1) // length  # one extra token for the last target
            if n <= 0:
                continue
            self.files.append(np.memmap(file, dtype="<u2", mode="r"))
            rng = np.random.default_rng(seed + len(self.files))
            self.order.append(rng.permutation(n))
            self.offsets.append(self.offsets[-1] + n)
        if not self.files:
            raise ValueError(f"No {split} blocks in {root}. Run fineweb_dataloader.py first.")

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        shard = bisect_right(self.offsets, i) - 1
        start = self.order[shard][i - self.offsets[shard]] * self.length
        block = torch.from_numpy(self.files[shard][start : start + self.length + 1].astype(np.int64))
        return block[:-1], block[1:]


def document_spans(tokens, eot):
    """Fingerprint whole documents without retokenizing or loading a full shard into RAM."""
    start = 0
    view = memoryview(tokens)
    chunk = 4_000_000
    for offset in range(0, len(tokens), chunk):
        ends = np.flatnonzero(tokens[offset : offset + chunk] == eot) + offset
        for end in ends.tolist():
            yield start, end, hashlib.sha256(view[start:end]).digest()
            start = end + 1
    if start != len(tokens):
        raise ValueError("Missing final document boundary")


def held_out_indices(train, val, eot):
    """Different FineWeb IDs can have identical text. Exclude affected validation blocks only."""
    unseen = {digest for file in val.files for _, _, digest in document_spans(file, eot)}
    for file in train.files:
        unseen.difference_update(digest for _, _, digest in document_spans(file, eot))

    keep = []
    for file, order in zip(val.files, val.order, strict=True):
        valid = np.ones(len(order), dtype=bool)
        for start, end, digest in document_spans(file, eot):
            if digest not in unseen:
                # Include the previous block if its last target is the first token of this document.
                valid[max(0, start - 1) // val.length : end // val.length + 1] = False
        keep.append(valid[order])
    indices = np.flatnonzero(np.concatenate(keep))
    if not len(indices):
        raise ValueError("No validation blocks left after removing training duplicates")
    print(f"Excluded {len(val) - len(indices)} of {len(val)} validation blocks with duplicate content")
    return indices.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn FineWeb Parquet files into local GPT-2 tokens.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download the pinned public sample-10BT")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    raw = args.data / "raw"
    if args.download:
        from huggingface_hub import snapshot_download

        snapshot_download(
            "HuggingFaceFW/fineweb",
            repo_type="dataset",
            revision=REVISION,
            allow_patterns="sample/10BT/*.parquet",
            local_dir=raw,
            token=False,
        )
    paths = sorted(raw.rglob("*.parquet"))
    if not paths:
        parser.error(f"No Parquet files in {raw}. Use --download or supply local files.")
    tokenizer = tiktoken.get_encoding("gpt2")
    for path in paths:
        prepare_shard(path, args.data, tokenizer, args.threads)
