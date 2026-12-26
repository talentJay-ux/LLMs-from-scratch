"""Offline sequence distillation from a frozen modern base checkpoint.

    python distill_train.py --checkpoint base/step-30000.pt --data mixed --run student --fused

The data directory contains train.jsonl and val.jsonl with prompt, answer and source.
Epoch zero measures the base. best.pt keeps the lowest validation loss among fine-tuned
epochs. Check beats_baseline before preferring that student over the original weights.
"""

import argparse
import hashlib
import importlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import NamedTuple

import tiktoken
import torch
from progress_probes import run_probes
from torch.nn.utils.rnn import pad_sequence

pretrain = importlib.import_module("03_train_from_scratch")
IGNORE = -100


class Example(NamedTuple):
    source: str
    inputs: torch.Tensor
    labels: torch.Tensor
    expected: str | None = None
    task: str | None = None


def load_pairs(path, tokenizer, context_length, seen):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            item = json.loads(line)
            prompt, answer, source = item["prompt"], item["answer"], item["source"]
            if source not in ("open", "program", "teacher") or not prompt.strip() or not answer.strip():
                raise ValueError(f"Invalid example at {path}:{number}")
            key = " ".join(prompt.casefold().split())
            if key in seen:
                raise ValueError(f"Duplicate prompt at {path}:{number}")
            seen.add(key)
            prefix = tokenizer.encode_ordinary(f"Question: {prompt}\nAnswer:")
            target = tokenizer.encode_ordinary(" " + answer) + [tokenizer.eot_token]
            # Shift exactly once. The final prompt position predicts the first answer token.
            if len(prefix) + len(target) - 1 > context_length:
                raise ValueError(f"Example exceeds context at {path}:{number}")
            x = torch.tensor(prefix + target[:-1])
            y = torch.tensor([IGNORE] * (len(prefix) - 1) + target)
            expected = item.get("expected") if source == "teacher" else None
            if expected is not None and (not isinstance(expected, str) or not re.fullmatch(r"[1-9][0-9]*", expected)):
                raise ValueError(f"Invalid answer key at {path}:{number}")
            rows.append(Example(source, x, y, expected, item.get("task")))
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows


def batches(rows, batch_size):
    # Right padding cannot influence earlier tokens in a causal decoder.
    ordered = sorted(rows, key=lambda r: len(r.inputs))
    for i in range(0, len(ordered), batch_size):
        chunk = ordered[i:i + batch_size]
        x = pad_sequence([r.inputs for r in chunk], batch_first=True)
        y = pad_sequence([r.labels for r in chunk], batch_first=True, padding_value=IGNORE)
        yield x, y, int((y != IGNORE).sum()), chunk


def train_epoch(model, rows, optimizer, device, batch_size, epoch):
    model.train()
    shuffled = random.Random(123 + epoch).sample(rows, len(rows))
    # Accumulate eight length-bucketed microbatches per update, including a short tail.
    group_size = 8 * batch_size
    total_loss = tokens = 0
    start = time.perf_counter()
    for i in range(0, len(rows), group_size):
        group = list(batches(shuffled[i:i + group_size], batch_size))
        count = sum(n for _, _, n, _ in group)
        optimizer.zero_grad(set_to_none=True)
        for x, y, n, _ in group:
            loss, logits = pretrain.forward_loss(model, (x, y), device)
            del logits
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite distillation loss")
            (loss * (n / count)).backward()
            total_loss += value * n
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        tokens += count
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {"train_loss": total_loss / tokens, "answer_tokens": tokens, "train_seconds": time.perf_counter() - start}


def final_number(text):
    """Accept a single explicit final integer, never a number in the explanation."""
    match = re.search(r"(?<!\S)Final:[ \t]*([0-9]+)\.?\s*\Z", text)
    return int(match[1]) if match and text.count("Final:") == 1 else None


def teacher_numbers(model, rows, tokenizer, device, batch_size, context_length):
    """Decode without teacher forcing. Stop each response separately at EOS."""
    correct = formatted = 0
    size = min(4, batch_size)
    for start in range(0, len(rows), size):
        group = rows[start:start + size]
        # The first non-masked label is predicted by the last token of "Answer:".
        prefixes = [r.inputs[:int((r.labels == IGNORE).sum()) + 1].tolist() for r in group]
        answers = [[] for _ in group]
        active = list(range(len(group)))
        for _ in range(80):
            contexts = [torch.tensor((prefixes[i] + answers[i])[-context_length:]) for i in active]
            ids = pad_sequence(contexts, batch_first=True).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids)
            last = [len(x) - 1 for x in contexts]
            tokens = logits[list(range(len(active))), last, :tokenizer.n_vocab].argmax(-1).tolist()
            del logits
            remaining = []
            for i, token in zip(active, tokens, strict=True):
                if token != tokenizer.eot_token:
                    answers[i].append(token)
                    remaining.append(i)
            active = remaining
            if not active:
                break
        for row, answer in zip(group, answers, strict=True):
            number = final_number(tokenizer.decode(answer))
            formatted += number is not None
            correct += number == int(row.expected)
    return {"correct": correct, "formatted": formatted, "total": len(rows)}


@torch.inference_mode()
def evaluate(model, rows, tokenizer, device, batch_size, context_length=1024):
    model.eval()
    by_source, skills = {}, {}
    total_loss = total_tokens = 0
    for source in sorted({r.source for r in rows}):
        subset = [r for r in rows if r.source == source]
        loss_sum = tokens = correct = 0
        for x, y, n, chunk in batches(subset, batch_size):
            loss, logits = pretrain.forward_loss(model, (x, y), device)
            loss_sum += loss.item() * n
            tokens += n
            # Matching every greedy prediction through EOS implies an exact free-running match.
            pred = logits[..., :tokenizer.n_vocab].argmax(-1).cpu()
            matches = ((pred == y) | (y == IGNORE)).all(dim=1).tolist()
            correct += sum(matches)
            if source == "program":
                for row, hit in zip(chunk, matches, strict=True):
                    if row.task:
                        counts = skills.setdefault(row.task, {"total": 0, "correct": 0})
                        counts["total"] += 1
                        counts["correct"] += int(hit)
            del logits
        by_source[source] = {
            "loss": loss_sum / tokens, "tokens": tokens, "correct": correct,
            "total": len(subset), "exact_match": correct / len(subset),
        }
        total_loss += loss_sum
        total_tokens += tokens
    if not math.isfinite(total_loss):
        raise FloatingPointError("Non-finite validation loss")
    report = {"val_loss": total_loss / total_tokens, "by_source": by_source, "probes": run_probes(model, tokenizer, device)}
    report["program_tasks"] = skills
    questions = [r for r in rows if r.source == "teacher" and r.expected is not None]
    if questions:
        report["teacher_numbers"] = teacher_numbers(model, questions, tokenizer, device, batch_size, min(1024, context_length))
    return report


def verify_mix(data):
    """Validate the files named by a published manifest before any optimizer step."""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for split in ("train", "val"):
        path = data / f"{split}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[split]["sha256"]:
            raise ValueError(f"Changed {split} data")
    return manifest


def main(args):
    if min(args.batch_size, args.epochs) <= 0 or not (0 < args.lr < math.inf):
        raise ValueError("Batch size, epochs and learning rate must be positive and finite")
    if args.run.exists():
        raise FileExistsError("Choose a fresh student run directory")
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use BF16-capable CUDA or CPU")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint["state"]
    cfg = state["schedule"]["config"]
    if cfg.get("architecture") != "modern":
        raise ValueError("Expected a modern pretraining checkpoint")
    if args.expect_step is not None and state["step"] != args.expect_step:
        raise ValueError(f"Expected checkpoint step {args.expect_step}, got {state['step']}")
    manifest = verify_mix(args.data) if (args.data / "manifest.json").exists() else None
    tokenizer = tiktoken.get_encoding("gpt2")
    seen = set()
    train, val = [load_pairs(args.data / name, tokenizer, cfg["context_length"], seen) for name in ("train.jsonl", "val.jsonl")]
    model = pretrain.build_model(cfg, fused=args.fused, fused_output=args.fused)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.to(device)
    optimizer = pretrain.make_optimizer(model, device)
    for group in optimizer.param_groups:
        group["lr"] = args.lr

    args.run.mkdir(parents=True)
    if manifest is not None:
        (args.run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    best = math.inf
    with (args.run / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(args.epochs + 1):
            report = {"epoch": epoch, "source_step": state["step"], "lr": args.lr}
            if epoch:
                report.update(train_epoch(model, train, optimizer, device, args.batch_size, epoch))
            report.update(evaluate(model, val, tokenizer, device, args.batch_size, cfg["context_length"]))
            if epoch == 0:
                baseline = report["val_loss"]
            report["beats_baseline"] = report["val_loss"] < baseline
            if epoch and report["val_loss"] < best:
                best = report["val_loss"]
                tmp = args.run / "best.tmp"
                torch.save({
                    "model": model.state_dict(), "config": cfg, "epoch": epoch, "val_loss": best,
                    "source_step": state["step"], "beats_baseline": report["beats_baseline"],
                    # Preserve the base token count and architecture for progress_probes.py.
                    "state": {"step": state["step"], "schedule": state["schedule"]},
                }, tmp)
                tmp.replace(args.run / "best.pt")
            print(json.dumps(report, allow_nan=False), file=log, flush=True)
            print(f"Epoch {epoch} | val loss {report['val_loss']:.5f} | {report['by_source']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--expect-step", type=int, help="Refuse to train from any other base step")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--fused", action="store_true", help="Use Liger kernels and chunked linear cross entropy on CUDA")
    main(parser.parse_args())
