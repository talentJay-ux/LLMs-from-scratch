"""Fixed completion probes for comparing checkpoints, not a held-out benchmark.

python progress_probes.py runs/gpt/step-*.pt --device cuda
"""

import argparse
import importlib
import json
from pathlib import Path

import torch


def _sequence(start, step):
    numbers = list(range(start, start + 6 * step, step))
    return ", ".join(map(str, numbers[:3])) + ",", " " + ", ".join(map(str, numbers[3:]))


PROBES = {
    "count": [_sequence(start, 1) for start in (1, 4, 7, 10, 13, 29, 46, 97)],
    "skip_count": [_sequence(start, step) for step in (2, 3, 5) for start in (1, 6, 21, 34)],
    "addition": [(f"1 + 2 = 3\n3 + 4 = 7\n{x} + {y} =", f" {x + y}") for x in (2, 5, 8, 11) for y in (1, 4, 9)],
    "copy": [
        (f"red blue green | red blue green\n{words} |", " " + words)
        for words in ("dog cat sun", "rain tree hat", "book bird page", "fish car rock", "pen hill toy", "tea hot pot")
    ],
}


@torch.inference_mode()
def run_probes(model, tokenizer, device):
    """Count only fully correct greedy answers. Show each example up to its first error."""
    rows = []
    for task, cases in PROBES.items():
        for prompt, answer in cases:
            prefix = tokenizer.encode(prompt)
            target = tokenizer.encode(answer)
            rows.append((task, prompt, answer, prefix, target))

    # Right padding cannot affect earlier predictions in a causal model.
    width = max(len(prefix) + len(target) - 1 for _, _, _, prefix, target in rows)
    inputs = [prefix + target[:-1] for _, _, _, prefix, target in rows]
    batch = torch.tensor([ids + [0] * (width - len(ids)) for ids in inputs], device=device)
    was_training = model.training
    model.eval()
    try:
        predictions = model(batch)[..., : tokenizer.n_vocab].argmax(-1).tolist()
    finally:
        model.train(was_training)

    result = {}
    for (task, prompt, answer, prefix, target), tokens in zip(rows, predictions, strict=True):
        # After a mistake the next prediction uses the correct prefix again.
        # Only the prefix through that mistake is a genuine greedy completion.
        greedy = []
        for index, expected in enumerate(target, start=len(prefix) - 1):
            greedy.append(tokens[index])
            if tokens[index] != expected:
                break
        if task not in result:
            result[task] = {
                "correct": 0,
                "total": len(PROBES[task]),
                "example": {"prompt": prompt, "expected": answer, "greedy": tokenizer.decode(greedy)},
            }
        result[task]["correct"] += int(greedy == target)
    for scores in result.values():
        scores["accuracy"] = scores["correct"] / scores["total"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    train = importlib.import_module("03_train_from_scratch")
    tokenizer = train.tiktoken.get_encoding("gpt2")
    for path in args.checkpoints:
        checkpoint = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        state = checkpoint["state"]
        schedule = state["schedule"]
        model = train.build_model(schedule["config"])
        model.load_state_dict(checkpoint["model"])
        probes = run_probes(model.to(args.device), tokenizer, args.device)
        print(json.dumps({"checkpoint": str(path), "tokens": state["step"] * schedule["tokens_per_step"], "probes": probes}), flush=True)
        del model, checkpoint


if __name__ == "__main__":
    main()
