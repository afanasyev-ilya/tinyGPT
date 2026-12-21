import argparse
import json
from pathlib import Path
import shutil


MATCHED_ARGS = (
    "seed", "dtype", "iters", "eval_interval", "eval_iters", "batch_size",
    "block_size", "n_embd", "n_heads", "n_layers", "dropout", "learning_rate",
    "weight_decay", "grad_clip", "sample_tokens",
)


def read_run(path):
    metadata = json.loads((path / "config.json").read_text())
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    if not rows or rows[-1]["step"] != metadata["args"]["iters"]:
        raise ValueError(f"Incomplete run: {path}")
    return metadata, rows


def plot_loss(full_rows, standard_rows, output, metadata):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name, rows, color in (("Standard residuals", standard_rows, "#2878b5"),
                              ("Full AttnRes", full_rows, "#e07a22")):
        steps = [row["step"] for row in rows]
        axes[0].plot(steps, [row["train"] for row in rows], "--", color=color, label=f"{name}: train")
        axes[0].plot(steps, [row["val"] for row in rows], color=color, label=f"{name}: val")
        axes[1].plot(steps, [row["val"] for row in rows], color=color, label=name)
    axes[0].set_title("Train and validation loss")
    axes[1].set_title("Validation loss after step 1000")
    axes[1].set_xlim(1000, max(full_rows[-1]["step"], standard_rows[-1]["step"]))
    later_values = [r["val"] for r in full_rows + standard_rows if r["step"] >= 1000]
    axes[1].set_ylim(min(later_values) - .025, max(later_values) + .025)
    for ax in axes:
        ax.set_xlabel("Optimizer steps")
        ax.set_ylabel("Cross-entropy (nats / character)")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"tinyGPT / seed {metadata['args']['seed']} / one {metadata['gpu']} / "
                 f"{metadata['args']['dtype'].upper()} autocast")
    fig.savefig(output / "loss.png", dpi=160)
    fig.savefig(output / "loss.svg")
    svg = output / "loss.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare matched full / standard residual training runs")
    parser.add_argument("--full-run", type=Path, required=True)
    parser.add_argument("--standard-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Also create loss PNG/SVG; requires matplotlib")
    args = parser.parse_args()
    full_meta, full_rows = read_run(args.full_run)
    standard_meta, standard_rows = read_run(args.standard_run)
    for key in MATCHED_ARGS:
        if full_meta["args"][key] != standard_meta["args"][key]:
            raise ValueError(f"Unmatched training argument: {key}")
    for key in ("data_sha256", "torch_version", "gpu", "cuda_visible_devices"):
        if full_meta[key] != standard_meta[key]:
            raise ValueError(f"Unmatched environment/data: {key}")
    attention_backend = full_meta["config"].get("attention_backend", "manual")
    if attention_backend != standard_meta["config"].get("attention_backend", "manual"):
        raise ValueError("Cannot compare historical SDPA and current manual attention runs")
    if full_meta["config"].get("residual_mode", "full") != "full":
        raise ValueError("--full-run is not a Full AttnRes run")
    if standard_meta["config"]["residual_mode"] != "standard":
        raise ValueError("--standard-run is not a standard residual run")
    if [r["step"] for r in full_rows] != [r["step"] for r in standard_rows]:
        raise ValueError("Evaluation steps differ")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comparison = {"matched_args": {key: full_meta["args"][key] for key in MATCHED_ARGS},
                  "data_sha256": full_meta["data_sha256"], "torch_version": full_meta["torch_version"],
                  "gpu": full_meta["gpu"], "cuda_visible_devices": full_meta["cuda_visible_devices"],
                  "attention_backend": attention_backend}
    for name, folder, metadata, rows in (("full", args.full_run, full_meta, full_rows),
                                          ("standard", args.standard_run, standard_meta, standard_rows)):
        last = rows[-1]
        best = min(rows, key=lambda row: row["val"])
        comparison[name] = {"parameters": metadata["parameters"], "final_train_loss": last["train"],
                            "final_val_loss": last["val"], "best_val_loss": best["val"],
                            "best_val_step": best["step"], "training_seconds": last["training_seconds"],
                            "elapsed_seconds": last["elapsed_seconds"],
                            "peak_allocated_mib": last["peak_allocated_mib"],
                            "peak_reserved_mib": last["peak_reserved_mib"]}
        for source, target in (("config.json", f"{name}_config.json"),
                                ("metrics.jsonl", f"{name}_metrics.jsonl"),
                                ("sample.txt", f"{name}_sample.txt")):
            shutil.copyfile(folder / source, args.out_dir / target)
    full, standard = comparison["full"], comparison["standard"]
    comparison["full_vs_standard"] = {
        "final_val_loss_delta": full["final_val_loss"] - standard["final_val_loss"],
        "training_time_ratio": full["training_seconds"] / standard["training_seconds"],
        "peak_allocated_ratio": full["peak_allocated_mib"] / standard["peak_allocated_mib"]
        if standard["peak_allocated_mib"] else None,
    }
    (args.out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    if args.plot:
        plot_loss(full_rows, standard_rows, args.out_dir, full_meta)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
