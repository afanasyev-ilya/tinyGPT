import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch

from model import ModelConfig, TinyGPT


def autocast(device, dtype):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "bf16" else nullcontext()


def get_batch(data, batch_size, block_size, generator):
    starts = torch.randint(len(data) - block_size, (batch_size,),
                           device=data.device, generator=generator)
    offsets = torch.arange(block_size, device=data.device)
    positions = starts[:, None] + offsets
    return data[positions], data[positions + 1]


@torch.no_grad()
def estimate_loss(model, splits, args):
    model.eval()
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    result = {}
    for name, data in splits.items():
        losses = []
        for _ in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size, generator)
            with autocast(args.device, args.dtype):
                _, loss = model(x, y)
            losses.append(loss.detach())
        result[name] = torch.stack(losses).mean().item()
    model.train()
    return result


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description="Train character-level tinyGPT with LatentMoE or standard MoE")
    parser.add_argument("--mode", choices=("latent", "standard"), default="latent")
    parser.add_argument("--latent-dim", type=int, help="Defaults to n_embd // 2")
    parser.add_argument("--expert-hidden", type=int, help="Defaults to n_embd")
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "input.txt")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--sample-tokens", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = Path(__file__).resolve().parent / "runs" / args.mode
    for name in ("iters", "eval_interval", "eval_iters", "batch_size", "block_size"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if args.learning_rate <= 0 or args.grad_clip <= 0 or args.weight_decay < 0 or args.sample_tokens < 0:
        parser.error("Invalid optimizer or sampling arguments")
    args.device = torch.device(args.device)
    if args.dtype == "bf16" and (args.device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--dtype bf16 requires a CUDA GPU with BF16 support")
    if args.device.type == "cuda" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU with CUDA_VISIBLE_DEVICES=<index or UUID>")
    if (args.out_dir / "metrics.jsonl").exists():
        parser.error("out-dir already contains a run; choose a new --out-dir")
    torch.manual_seed(args.seed)
    text = args.data.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long, device=args.device)
    boundary = int(0.9 * len(data))
    splits = {"train": data[:boundary], "val": data[boundary:]}
    if min(map(len, splits.values())) <= args.block_size:
        parser.error("Each 90/10 data split must be longer than block-size")
    config = ModelConfig(
        vocab_size=len(chars), block_size=args.block_size, n_embd=args.n_embd,
        n_heads=args.n_heads, n_layers=args.n_layers, dropout=args.dropout,
        mode=args.mode, n_experts=args.n_experts, top_k=args.top_k,
        latent_dim=args.n_embd // 2 if args.latent_dim is None else args.latent_dim,
        expert_hidden=args.n_embd if args.expert_hidden is None else args.expert_hidden,
    )
    model = TinyGPT(config).to(args.device)
    # Начинаем dropout с одного seed в обоих режимах. Для батчей свой генератор.
    torch.manual_seed(args.seed + 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    train_generator = torch.Generator(device=args.device).manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": asdict(config), "args": {k: str(v) if isinstance(v, (Path, torch.device)) else v
                                           for k, v in vars(args).items()},
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(args.device) if args.device.type == "cuda" else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "routed_expert_parameters": sum(p.numel() for b in model.blocks for p in b.moe.experts.parameters()),
        "projection_parameters": sum(p.numel() for b in model.blocks
                                     for layer in (b.moe.down, b.moe.up) for p in layer.parameters()),
    }
    (args.out_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    if args.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    training_seconds = 0.0
    last_eval_step = 0
    last_training_seconds = 0.0
    started = time.perf_counter()
    with (args.out_dir / "metrics.jsonl").open("w", buffering=1) as metrics:
        for step in range(args.iters + 1):
            if step % args.eval_interval == 0 or step == args.iters:
                losses = estimate_loss(model, splits, args)
                if not all(math.isfinite(v) for v in losses.values()):
                    raise FloatingPointError(f"Nonfinite evaluation loss at step {step}: {losses}")
                interval_steps = step - last_eval_step
                interval_seconds = training_seconds - last_training_seconds
                row = {"step": step, **losses, "training_seconds": training_seconds,
                       "elapsed_seconds": time.perf_counter() - started,
                       "tokens_per_second": interval_steps * args.batch_size * args.block_size / interval_seconds
                       if interval_seconds else 0.0,
                       "peak_allocated_mib": torch.cuda.max_memory_allocated(args.device) / 2**20
                       if args.device.type == "cuda" else None,
                       "peak_reserved_mib": torch.cuda.max_memory_reserved(args.device) / 2**20
                       if args.device.type == "cuda" else None}
                metrics.write(json.dumps(row) + "\n")
                print(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f}, "
                      f"{row['tokens_per_second']:.0f} tok/s, peak {row['peak_allocated_mib']} MiB", flush=True)
                torch.save({"config": asdict(config), "model": model.state_dict(),
                            "chars": chars, "step": step, "metrics": row}, args.out_dir / "checkpoint.pt")
                last_eval_step = step
                last_training_seconds = training_seconds
            if step == args.iters:
                break
            synchronize(args.device)
            before = time.perf_counter()
            x, y = get_batch(splits["train"], args.batch_size, args.block_size, train_generator)
            optimizer.zero_grad(set_to_none=True)
            with autocast(args.device, args.dtype):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            for block in model.blocks:
                block.moe.router.update_bias()
            synchronize(args.device)
            training_seconds += time.perf_counter() - before
    torch.manual_seed(args.seed + 2)
    with autocast(args.device, args.dtype):
        tokens = model.generate(torch.zeros((1, 1), device=args.device, dtype=torch.long), args.sample_tokens)
    sample = "".join(chars[i] for i in tokens[0].tolist())
    (args.out_dir / "sample.txt").write_text(sample, encoding="utf-8")
    print(sample, flush=True)
    print(f"Saved {args.out_dir / 'checkpoint.pt'}", flush=True)


if __name__ == "__main__":
    main()
