# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch


"""Single-GPU GPT pretraining from random weights on local FineWeb blocks.

    python 03_train_from_scratch.py --data ~/fineweb --run ~/run1 --batch-size 8 --stop-after 100
    python 03_train_from_scratch.py --data ~/fineweb --run ~/run1 --batch-size 8 --resume

To move to an H100, copy the same prepared data and latest.pt, then change
--batch-size to 64. Gradient accumulation preserves tokens per optimizer step.
"""

import argparse
import json
import math
import time
from pathlib import Path

import tiktoken
import torch
from fineweb_dataloader import LocalBlocks, held_out_indices
from modern_gpt import LOOP_CONFIG, MODERN_CONFIG, ModernGPT
from progress_probes import run_probes
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


class PyTorchMultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()

        assert d_out % num_heads == 0, "d_out is indivisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.d_out = d_out

        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.proj = nn.Linear(d_out, d_out)
        self.dropout = dropout

    def forward(self, x):
        batch_size, num_tokens, _embed_dim = x.shape

        # (b, num_tokens, embed_dim) --> (b, num_tokens, 3 * embed_dim)
        qkv = self.qkv(x)

        # (b, num_tokens, 3 * embed_dim) --> (b, num_tokens, 3, num_heads, head_dim)
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)

        # (b, num_tokens, 3, num_heads, head_dim) --> (3, b, num_heads, num_tokens, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        # (3, b, num_heads, num_tokens, head_dim) -> 3 times (b, num_heads, num_tokens, head_dim)
        queries, keys, values = qkv

        use_dropout = 0. if not self.training else self.dropout

        context_vec = nn.functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=None, dropout_p=use_dropout, is_causal=True)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.transpose(1, 2).contiguous().view(batch_size, num_tokens, self.d_out)

        context_vec = self.proj(context_vec)

        return context_vec


#####################################
# Chapter 4
#####################################


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = PyTorchMultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        _batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


# The book's input embedding and output head are separate (163,081,728 parameters).
GPT_CONFIG = {
    "vocab_size": 50304,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


MODEL_CONFIGS = {"gpt": GPT_CONFIG, "modern": MODERN_CONFIG, "loop": LOOP_CONFIG}


def build_model(config, fused=False, fused_output=False):
    if config.get("architecture") in ("modern", "loop"):
        return ModernGPT(config, fused=fused, fused_output=fused_output)
    if "architecture" in config:
        raise ValueError("Unknown architecture")
    if fused or fused_output:
        raise ValueError("Use --model modern or loop with --fused")
    return GPTModel(config)


def make_optimizer(model, device):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        group = no_decay if p.ndim == 1 or "emb" in name else decay
        group.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=0.0,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )


def calculate_learning_rate(step, total_steps, warmup_steps, peak_lr):
    """One-based optimizer steps. A short pilot stops early on the full trajectory."""
    if step <= warmup_steps:
        return peak_lr * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
    return peak_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def forward_loss(model, batch, device):
    x, y = (t.to(device, non_blocking=True) for t in batch)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if model.training and getattr(model, "fused", False):
            return model(x, targets=y), None
        logits = model(x)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
    return loss, logits


def train_step(model, batches, optimizer, device, lr, accum):
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    load_time = 0.0
    for _ in range(accum):
        start = time.perf_counter()
        batch = next(batches)
        load_time += time.perf_counter() - start
        loss, logits = forward_loss(model, batch, device)
        del logits
        (loss / accum).backward()
        total_loss += loss.detach()
    norm = clip_grad_norm_(model.parameters(), 1.0)
    loss, norm = (total_loss / accum).item(), norm.item()
    if not (math.isfinite(loss) and math.isfinite(norm)):
        raise FloatingPointError(f"Non-finite loss or gradient before update: {loss=}, {norm=}")
    optimizer.step()
    return loss, norm, load_time


@torch.no_grad()
def evaluate_model(model, loader, device):
    """Use the same validation tokens at every step, irrespective of micro-batch size."""
    model.eval()
    total, count = 0.0, 0
    probes = []
    for batch in loader:
        loss, logits = forward_loss(model, batch, device)
        total += loss.item() * len(batch[0])
        count += len(batch[0])
        # Sample positions, not the entire [batch, sequence, vocabulary] in FP32.
        probes.append(logits[:, ::64].contiguous())
        del logits
    scores = torch.cat(probes).flatten(0, 1).float()
    log_p = scores.log_softmax(dim=-1)
    entropy = -(log_p.exp() * log_p).sum(-1).mean().item()
    pred = scores.argmax(-1)
    freq = pred.bincount()
    model.train()
    return {"val_loss": total / count, "entropy": entropy, "top1_share": freq.max().item() / pred.numel(), "top1_id": freq.argmax().item()}


@torch.no_grad()
def generate_sample(model, tokenizer, device, temperature):
    model.eval()
    prompt = tokenizer.encode("Every effort moves you")
    ids = torch.tensor([prompt], device=device)
    # Sampling must not change the training RNG.
    rng = torch.Generator(device=device).manual_seed(123)
    for _ in range(50):
        scores = model(ids)[:, -1, : tokenizer.n_vocab]  # ignore padding in the output head
        if temperature:
            values, indices = scores.topk(50)
            choice = torch.multinomial((values / temperature).softmax(-1), 1, generator=rng)
            token = indices.gather(1, choice)
        else:
            token = scores.argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, token), dim=1)
    model.train()
    return tokenizer.decode(ids[0].tolist())


def check_collapse(state, metrics):
    """Distinguish an isolated spike from deteriorating loss AND repeated predictions."""
    val, share = metrics["val_loss"], metrics["top1_share"]
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Non-finite validation metrics")
    # Three regressions against the best of the previous 20 evaluations
    # warrant a diagnostic snapshot, even without repetitive output.
    recent = state.get("recent_vals", [state["best_val"]])
    state["val_warnings"] = state.get("val_warnings", 0) + 1 if val > 1.05 * min(recent) else 0
    state["recent_vals"] = (recent + [val])[-20:]
    bad = val > 1.2 * state["best_val"] and share > max(0.35, 2 * state["min_share"])
    state["bad_evals"] = state["bad_evals"] + 1 if bad else 0
    state["best_val"] = min(val, state["best_val"])
    state["min_share"] = min(share, state["min_share"])
    return state["bad_evals"] >= 3


def save_checkpoint(path, model, optimizer, state):
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "state": state,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        },
        temp,
    )
    temp.replace(path)


def main(args, config=None):
    if config is None:
        config = MODEL_CONFIGS[args.model]
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This example uses CUDA BF16. Run on a BF16-capable GPU or CPU.")
        torch.set_float32_matmul_precision("high")
    length = config["context_length"]
    per_batch = args.batch_size * length
    if min(args.batch_size, args.tokens_per_step, args.warmup_tokens, args.peak_lr) <= 0:
        raise ValueError("Batch size, token budgets and peak learning rate must be positive")
    if args.tokens_per_step % per_batch:
        raise ValueError("tokens-per-step must be divisible by batch-size * context length")
    accum = args.tokens_per_step // per_batch
    warmup = max(1, args.warmup_tokens // args.tokens_per_step)
    stop = args.steps if args.stop_after is None else args.stop_after
    if not (0 < warmup < args.steps and 0 < stop <= args.steps):
        raise ValueError("Keep the full schedule longer than warmup. Use --stop-after for a pilot.")

    train = LocalBlocks(args.data, "train", length)
    val = LocalBlocks(args.data, "val", length)
    schedule = {"config": config, "steps": args.steps, "peak_lr": args.peak_lr, "warmup": warmup, "tokens_per_step": args.tokens_per_step}
    files = list(zip(train.fingerprints, val.fingerprints, strict=True))
    state = {"schedule": schedule, "files": files, "step": 0, "best_val": math.inf, "min_share": 1.0, "bad_evals": 0, "losses": []}
    args.run.mkdir(exist_ok=True, parents=True)
    latest = args.run / "latest.pt"
    fused = getattr(args, "fused", False)
    fused_output = getattr(args, "fused_output", False)
    model = build_model(config, fused=fused, fused_output=fused_output).to(device)
    optimizer = make_optimizer(model, device)
    if args.resume:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        state = checkpoint["state"]
        if state["schedule"] != schedule or files[: len(state["files"])] != state["files"]:
            raise ValueError("Checkpoint schedule or dataset changed")
        state["files"] = files  # later shards may have finished converting during the pilot
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        del checkpoint
        if state["step"] > stop:
            raise ValueError("Checkpoint is already past the requested stop")
    elif latest.exists() or (args.run / "metrics.jsonl").exists():
        raise FileExistsError("Run exists. Use --resume or choose another --run directory.")

    log_path = args.run / "metrics.jsonl"
    blocks_per_step = accum * args.batch_size
    first, end = state["step"] * blocks_per_step, stop * blocks_per_step
    if end > len(train):
        raise ValueError(f"Need {end} blocks, found {len(train)}. Prepare more shards or use --stop-after.")
    tokenizer = tiktoken.get_encoding("gpt2")
    eval_ids = held_out_indices(train, val, tokenizer.eot_token)[:64]
    if args.resume and state.get("eval_ids", list(range(64))) != eval_ids:
        print("New shards revealed duplicate validation blocks. Resetting the validation alarm baseline.")
        state.update(best_val=math.inf, min_share=1., bad_evals=0, recent_vals=[math.inf], val_warnings=0)
    state["eval_ids"] = eval_ids
    val_loader = DataLoader(val, batch_size=min(4, args.batch_size), sampler=eval_ids)
    # A crash may leave logs ahead of the last atomic checkpoint.
    if args.resume and log_path.exists():
        with log_path.open("r+b") as log:
            while entry := log.readline():
                if json.loads(entry)["step"] == state["step"]:
                    log.truncate()
                    break
    batches = iter(DataLoader(train, batch_size=args.batch_size, sampler=range(first, end), pin_memory=device.type == "cuda"))
    print(
        f"{config.get('architecture', 'gpt')} | {fused=} {fused_output=} | "
        f"{device} | {sum(p.numel() for p in model.parameters()):,} parameters | "
        f"{args.batch_size} x {length} x {accum} = {args.tokens_per_step:,} tokens/update | "
        f"warmup {warmup}, steps {state['step'] + 1}..{stop}/{args.steps}",
        flush=True,
    )
    net = torch.compile(model) if args.compile else model
    with SummaryWriter(str(args.run), flush_secs=10, purge_step=state["step"] + 1) as writer, log_path.open("a") as log:
        for step in range(state["step"] + 1, stop + 1):
            lr = calculate_learning_rate(step, args.steps, warmup, args.peak_lr)
            t0 = time.perf_counter()
            try:
                loss, norm, wait = train_step(net, batches, optimizer, device, lr, accum)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                state["step"] = step
                window = state["losses"]
                spike = len(window) == 100 and loss > 1.5 * sum(window) / len(window)
                window.append(loss)
                state["losses"] = window[-100:]
                stats = {
                    "step": step,
                    "tokens": step * args.tokens_per_step,
                    "lr": lr,
                    "loss": loss,
                    "grad_norm": norm,
                    "tps": round(args.tokens_per_step / elapsed),
                    "load_ms": round(1000 * wait, 2),
                    "spike": int(spike),
                }
                if device.type == "cuda":
                    stats["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
                    stats["reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
                if step == 1 or step % 50 == 0 or step == stop:
                    metrics = evaluate_model(model, val_loader, device)
                    stats.update(metrics)
                    if check_collapse(state, metrics):
                        raise FloatingPointError(f"Possible collapse after three bad evaluations: {metrics}")
                    stats["val_warnings"] = state["val_warnings"]
                    if state["val_warnings"] == 3:
                        print(f"Warning at step {step}: validation loss up over 5% for three evaluations")
                        save_checkpoint(args.run / f"warning-{step}.pt", model, optimizer, state)
            except FloatingPointError as error:
                # Do not replace the last good checkpoint with a broken model.
                diagnostic = {"step": step, "first_block": (step - 1) * blocks_per_step, "reason": str(error)}
                (args.run / "failure.json").write_text(json.dumps(diagnostic))
                raise
            if spike:
                # These block numbers replay the exact offending batch without logging full documents.
                stats["first_block"] = (step - 1) * blocks_per_step
            for key, value in stats.items():
                writer.add_scalar(key, value, step)
            if step % 500 == 0 or step == stop:
                stats["probes"] = run_probes(model, tokenizer, device)
                for task, scores in stats["probes"].items():
                    writer.add_scalar(f"probes/{task}", scores["accuracy"], step)
                for name, temp in (("greedy", 0.0), ("top_k", 0.8)):
                    stats[name] = generate_sample(model, tokenizer, device, temp)
                    writer.add_text(name, stats[name], step)
                if not state["bad_evals"]:
                    save_checkpoint(latest, model, optimizer, state)
                    # latest.pt is atomically replaced, so a hard link keeps these weights frozen.
                    archive = args.run / f"step-{step}.pt"
                    if step % 2500 == 0 and not archive.exists():
                        archive.hardlink_to(latest)
            print(json.dumps(stats), file=log, flush=True)
            if step % 10 == 0 or spike or "val_loss" in stats:
                print(
                    f"Step {step} | loss {loss:.4f} | lr {lr:.3g} | norm {norm:.3f} | "
                    f"{stats['tps']:,} tok/s | val {stats.get('val_loss', '-')}",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tokens-per-step", type=int, default=131072)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--warmup-tokens", type=int, default=375_000_000)
    parser.add_argument("--peak-lr", type=float, default=3e-4)
    parser.add_argument("--stop-after", type=int, help="Stop at this update without shortening the LR curve")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", choices=MODEL_CONFIGS, default="gpt")
    parser.add_argument("--fused", action="store_true", help="Use Liger CUDA kernels with modern or loop")
    parser.add_argument("--fused-output", action="store_true", help="Fuse the output projection with cross entropy in chunks")
    parser.add_argument("--compile", action="store_true")
    main(parser.parse_args())
