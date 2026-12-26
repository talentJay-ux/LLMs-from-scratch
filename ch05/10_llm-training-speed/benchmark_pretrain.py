"""Time full BF16 training updates, including data loading, in a fresh process per variant.

    python benchmark_pretrain.py --variant modern --fused --fused-output --data ~/fineweb --batch-size 8 --warmup 2 --steps 5
"""

import argparse
import importlib
import json
import time
from pathlib import Path
from statistics import median

import torch
from fineweb_dataloader import LocalBlocks
from torch.utils.data import DataLoader

train = importlib.import_module("03_train_from_scratch")
TOKENS_PER_STEP = 131072


def main(args):
    config = train.MODEL_CONFIGS[args.variant]
    length = config["context_length"]
    if min(args.batch_size, args.steps, args.warmup) <= 0:
        raise ValueError("Batch size, timed steps and warmup steps must be positive")
    accum, remainder = divmod(TOKENS_PER_STEP, args.batch_size * length)
    if remainder:
        raise ValueError("Batch size times context length must divide tokens per update")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Benchmark requires a BF16-capable CUDA GPU")

    torch.manual_seed(123)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    data = LocalBlocks(args.data, "train", length)
    count = (args.warmup + args.steps) * args.batch_size * accum
    if len(data) < count:
        raise ValueError(f"Need {count} training blocks, found {len(data)}")
    batches = iter(DataLoader(data, sampler=range(count), batch_size=args.batch_size, pin_memory=True))
    model = train.build_model(config, fused=args.fused, fused_output=args.fused_output).to(device)
    optimizer = train.make_optimizer(model, device)

    rates = []
    for step in range(1, args.warmup + args.steps + 1):
        lr = train.calculate_learning_rate(step, 30000, 375_000_000 // TOKENS_PER_STEP, 3e-4)
        torch.cuda.synchronize()
        if step == args.warmup + 1:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss, norm, _ = train.train_step(model, batches, optimizer, device, lr, accum)
        torch.cuda.synchronize()
        if step > args.warmup:
            rates.append(round(TOKENS_PER_STEP / (time.perf_counter() - start)))

    print(json.dumps({
        "variant": args.variant, "fused": args.fused, "fused_output": args.fused_output,
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters()), "batch_size": args.batch_size,
        "tokens_per_step": TOKENS_PER_STEP, "warmup": args.warmup, "steps": args.steps,
        "median_tps": median(rates), "tps": rates, "last_loss": loss, "last_grad_norm": norm,
        "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=train.MODEL_CONFIGS)
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--fused-output", action="store_true")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    main(parser.parse_args())
