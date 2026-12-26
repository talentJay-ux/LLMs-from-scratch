"""Extract short English instruction pairs from a pinned Smol-SmolTalk training shard.

    python distill_open.py --cache ./cache --output ./open.jsonl --count 8000

Hugging Face, Smol-Magpie-Ultra (Apache-2.0), generated with Llama-3.1-405B-Instruct.
Only the short Magpie subset is used. We take the first user/assistant exchange
and remove follow-ups. The checks below are heuristics. Audit answers before use.
https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
https://huggingface.co/datasets/HuggingFaceTB/smoltalk
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import tiktoken

DATASET = "HuggingFaceTB/smol-smoltalk"
SUBSET = "smol-magpie-ultra-short"
REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
SHARD = "train-00000-of-00004.parquet"
SHA256 = "498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{SHARD}"

# Keep this pilot focused on text tasks and avoid special tokens, media requests,
# personal contacts, dangerous instructions and topics that need expert review.
EXCLUDE = re.compile(
    r"<\||https?://|www\.|[\w.-]+@[\w.-]+|[\x00-\x08\x0b-\x1f\x7f\ufffd]|\[your |\[insert "
    r"|\b(?:lyrics?|songs?|music|copyright|novel|poem|movie|screenplay|in the style of|verbatim|"
    r"passwords?|malware|exploit\w*|phishing|hack\w*|attack\w*|security|credit cards?|fraud|"
    r"porn\w*|sex\w*|suicid\w*|self.harm|weapons?|bomb\w*|drugs?|violence|murder|"
    r"kill\w*|guns?|terroris\w*|poison\w*|explosiv\w*|assault|abus\w*|firearms?|"
    r"medical|diagnos\w*|dosage|prescriptions?|treatment\w*|illness\w*|health|surgery|"
    r"cancer|symptoms?|pregnan\w*|depress\w*|diseases?|infections?|legal|investment advice|as an ai)\b",
    re.IGNORECASE,
)


def verify(path):
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != SHA256:
            raise ValueError(f"SHA-256 mismatch for {path}")


def get_shard(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / SHARD
    if path.exists():
        verify(path)
        return path
    with TemporaryDirectory(dir=cache) as tmp:
        partial = Path(tmp) / SHARD
        subprocess.run(
            ["curl", "--disable", "-fsSL", "--proto", "=https", "--retry", "3",
             "--connect-timeout", "20", "--max-time", "900", "-o", str(partial), URL],
            check=True,
        )
        verify(partial)
        partial.replace(path)
    return path


def pairs(path, encoder):
    seen = set()
    row_id = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["messages", "source"]):
        for row in batch.to_pylist():
            row_id += 1
            if row["source"] != SUBSET:
                continue
            turns = (row["messages"] or [])[:2]
            if [turn["role"] for turn in turns] != ["user", "assistant"]:
                continue
            prompt, answer = [(turn["content"] or "").strip() for turn in turns]
            key = " ".join(prompt.casefold().split())
            if key in seen or len(prompt) < 10 or len(answer) < 4 or len(prompt) + len(answer) > 4096:
                continue
            if prompt == answer or EXCLUDE.search(prompt) or EXCLUDE.search(answer):
                continue
            if any(sum(c.isascii() for c in text) < 0.95 * len(text) for text in (prompt, answer)):
                continue
            # Leave ample space for the conversation wrapper, separator and EOS.
            if len(encoder.encode_ordinary(prompt)) > 160 or len(encoder.encode_ordinary(answer)) > 224:
                continue
            seen.add(key)
            yield {"source": "open", "prompt": prompt, "answer": answer,
                   "subset": SUBSET, "revision": REVISION, "row": row_id}


def prepare(cache, output, count, encoder):
    if count <= 0:
        raise ValueError("count must be positive")
    path = get_shard(cache)
    if output.resolve() == path.resolve():
        raise ValueError("output cannot replace the source shard")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        partial = Path(tmp) / "open.jsonl"
        with partial.open("w", encoding="utf-8", newline="\n") as stream:
            for n, example in enumerate(pairs(path, encoder), start=1):
                print(json.dumps(example, ensure_ascii=False), file=stream)
                if n == count:
                    break
            else:
                raise ValueError(f"Not enough eligible pairs for {count} examples")
        partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", default=8000, type=int)
    args = parser.parse_args()
    prepare(args.cache, args.output, args.count, tiktoken.get_encoding("gpt2"))
    print(f"Wrote {args.count} examples to {args.output} from {DATASET} at {REVISION}")
