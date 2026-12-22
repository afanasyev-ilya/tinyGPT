"""Compare standard MoE, LatentMoE and LatentMoE with twice as many experts."""

import argparse
import json
from pathlib import Path
from statistics import mean


VARIANTS = {"standard": ("standard", 4, 2), "latent": ("latent", 4, 2), "expanded": ("latent", 8, 4)}


def read_run(folder, variant, seed):
    run = json.loads((folder / "config.json").read_text())
    config = run["config"]
    if (config["mode"], config["n_experts"], config["top_k"]) != VARIANTS[variant]:
        raise ValueError(f"Unexpected MoE configuration in {folder}")
    if run["args"]["seed"] != seed or config["latent_dim"] * 2 != config["n_embd"]:
        raise ValueError(f"Unexpected seed or latent width in {folder}")
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    if not rows or rows[-1]["step"] != run["args"]["iters"]:
        raise ValueError(f"Incomplete training in {folder}")
    # The file hash identifies the corpus without recording a local home directory.
    run["args"]["data"] = Path(run["args"]["data"]).name
    return {**run, "metrics": rows}


def settings(run):
    ignored = {"mode", "n_experts", "top_k", "seed", "out_dir", "data"}
    args = {k: v for k, v in run["args"].items() if k not in ignored}
    env = [run[k] for k in ("data_sha256", "torch_version", "gpu", "cuda_visible_devices")]
    return args, env, [row["step"] for row in run["metrics"]]


def plot(groups, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for label, runs in groups.items():
        config = runs[0]["config"]
        width = config["n_embd"] if label == "standard" else config["latent_dim"]
        name = f"{label}  ·  width {width}, top {config['top_k']}/{config['n_experts']}"
        steps = [row["step"] for row in runs[0]["metrics"][1:]]
        for ax, key in zip(axes, ("train", "val")):
            curves = [[row[key] for row in run["metrics"][1:]] for run in runs]
            avg = list(map(mean, zip(*curves)))
            line, = ax.plot(steps, avg, marker="o", ms=4, lw=2, label=f"{name}  ·  {avg[-1]:.4f}")
            for curve in curves:
                ax.plot(steps, curve, color=line.get_color(), lw=1, alpha=0.2)
            ax.set_title("Training loss" if key == "train" else "Validation loss")
            ax.set_xlabel("Optimizer step")
            ax.set_ylabel("Nats per character")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=9)
    fig.suptitle(f"tinyGPT on Shakespeare   /   mean of {len(groups['standard'])} seeds")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory containing standard-SEED, latent-SEED, expanded-SEED")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Requires matplotlib")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    groups = {}
    reference = None
    for variant in VARIANTS:
        groups[variant] = []
        for seed in args.seeds:
            folder = args.runs / f"{variant}-{seed}"
            run = read_run(folder, variant, seed)
            if reference is None:
                reference = settings(run)
            if settings(run) != reference:
                parser.error(f"Unmatched training settings in {folder}")
            groups[variant].append(run)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for variant, runs in groups.items():
        rows = [run["metrics"][-1] for run in runs]
        print(variant, runs[0]["parameters"], "parameters")
        for key in ("train", "val", "training_seconds", "peak_allocated_mib"):
            if rows[0][key] is not None:
                print(f"  {key}: {mean(row[key] for row in rows):.4f}")
        (args.out_dir / f"{variant}.json").write_text(json.dumps(runs, indent=2) + "\n")
    if args.plot:
        plot(groups, args.out_dir / "loss.png")


if __name__ == "__main__":
    main()
