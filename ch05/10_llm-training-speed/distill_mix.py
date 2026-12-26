"""Prepare disjoint, deterministic 70/20/10 splits by example count."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import tiktoken
from distill_open import REVISION, SHA256, SUBSET
from distill_tasks import program_rows, teacher_requests
from distill_teacher import student_prompt


def normalize(text):
    return " ".join(text.casefold().split())


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def check_teacher(rows, count, seed):
    # Regenerate the answer key from scratch before using the local cache.
    keys = {q["key"]: q for q in teacher_requests(3 * count, seed)}
    if len(rows) != count or len({r["model"] for r in rows}) != 1:
        raise ValueError(f"Expected {count} accepted answers from a single teacher")
    for row in rows:
        q = keys.pop(row["key"], None)
        explanation, _, final = row["answer"].rpartition("\nFinal: ")
        if (not q or row["source"] != "teacher" or row["prompt"] != student_prompt(q)
                or row["task"] != q["task"] or row["expected"] != q["expected"]
                or final != q["expected"] or not explanation.strip()):
            raise ValueError("Mismatched, incorrect or duplicate teacher example")


def split_rows(open_rows, teachers, train_size, val_size, seed):
    if min(train_size, val_size) <= 0 or train_size % 10 or val_size % 10:
        raise ValueError("Use positive multiples of ten for both split sizes")
    unit = (train_size + val_size) // 10
    check_teacher(teachers, unit, seed)
    generated = program_rows(unit * 2, seed)
    seen = {normalize(r["prompt"]) for r in generated + teachers}
    if len(seen) != unit * 3:
        raise ValueError("Duplicate generated questions")
    rng = random.Random(seed)
    chosen, answers = [], set()
    # Select without replacement. Discard duplicate open questions and responses.
    for row in rng.sample(open_rows, len(open_rows)):
        if row["source"] != "open" or row["revision"] != REVISION or row["subset"] != SUBSET:
            raise ValueError("Unexpected open data source")
        prompt, answer = normalize(row["prompt"]), normalize(row["answer"])
        if not prompt or not answer or prompt in seen or answer in answers:
            continue
        seen.add(prompt)
        answers.add(answer)
        chosen.append(row)
        if len(chosen) == unit * 7:
            break
    if len(chosen) < unit * 7:
        raise ValueError("Insufficient unique open data")
    train, val = [], []
    for group in (chosen, generated, teachers):
        rows = rng.sample(group, len(group))
        n = len(rows) * train_size // (train_size + val_size)
        train.extend(rows[:n])
        val.extend(rows[n:])
    rng.shuffle(train)
    rng.shuffle(val)
    return {"train": train, "val": val}


def describe(rows, encoder):
    examples, inputs, targets = Counter(), Counter(), Counter()
    for row in rows:
        src = row["source"]
        prefix = encoder.encode_ordinary(f"Question: {row['prompt']}\nAnswer:")
        answer = encoder.encode_ordinary(" " + row["answer"])
        length = len(prefix) + len(answer)
        if not answer or length > 1024:
            raise ValueError("Empty answer or overlong example")
        examples[src] += 1
        inputs[src] += length
        targets[src] += len(answer) + 1  # Include the end-of-text target.
    return {"examples": examples, "input_tokens": inputs, "answer_tokens": targets}


def publish(splits, output, seed, encoder):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        ready = Path(tmp) / "ready"
        ready.mkdir()
        manifest = {"seed": seed, "open_revision": REVISION, "shard_sha256": SHA256}
        for name, rows in splits.items():
            path = ready / f"{name}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=stream)
            summary = describe(rows, encoder)
            summary["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest[name] = summary
        (ready / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        ready.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-data", type=Path, required=True)
    parser.add_argument("--teacher-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=889)
    args = parser.parse_args()
    rows = split_rows(read_rows(args.open_data), read_rows(args.teacher_data), args.train_size, args.val_size, args.seed)
    print(json.dumps(publish(rows, args.output, args.seed, tiktoken.get_encoding("gpt2")), indent=2))
