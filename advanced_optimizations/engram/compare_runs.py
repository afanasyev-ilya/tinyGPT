"""Compare paired standard/Engram runs. Run from the engram folder."""

import argparse
import json
from pathlib import Path
from statistics import mean


def read_run(folder):
    config = json.loads((folder / "config.json").read_text())
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    if not rows or rows[-1]["step"] != config["args"]["iters"]:
        raise ValueError(f"Incomplete run in {folder}")
    return {**config, "metrics": rows}


def comparison_settings(run):
    # Match data and device as well as training settings. Only mode and seed vary.
    args = {k: v for k, v in run["args"].items() if k not in ("mode", "seed", "out_dir", "data")}
    env = [run[k] for k in ("data_sha256", "torch_version", "gpu", "cuda_visible_devices")]
    return args, env, [row["step"] for row in run["metrics"]]


def plot(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for mode, color in (("standard", "#176691"), ("engram", "#c55018")):
        group = [run for run in runs if run["config"]["mode"] == mode]
        steps = [row["step"] for row in group[0]["metrics"]][1:]
        for ax, key in zip(axes, ("train", "val")):
            curves = [[row[key] for row in run["metrics"][1:]] for run in group]
            for curve in curves:
                ax.plot(steps, curve, color=color, lw=1, alpha=0.25)
            avg = list(map(mean, zip(*curves)))
            ax.plot(steps, avg, color=color, marker="o", ms=4, lw=2,
                    label=f"{mode.title()}  ·  {avg[-1]:.4f}")
            ax.set_title("Training loss" if key == "train" else "Validation loss")
            ax.set_xlabel("Optimizer step")
            ax.set_ylabel("Nats per character")
            ax.grid(alpha=0.2)
            ax.legend(title="Mean at final step")
    count = len(runs) // 2
    note = f"{count} paired seeds   /   thin lines show individual runs" if count > 1 else "one paired seed"
    fig.suptitle(f"tinyGPT on Shakespeare   /   {note}")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/b200"))
    parser.add_argument("--plot", action="store_true", help="Requires matplotlib")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    runs = []
    for seed in args.seeds:
        for mode in ("standard", "engram"):
            folder = args.runs / f"{mode}-b200-{seed}"
            run = read_run(folder)
            if run["config"]["mode"] != mode or run["args"]["seed"] != seed:
                parser.error(f"Unexpected mode or seed in {folder}")
            if runs and comparison_settings(run) != comparison_settings(runs[0]):
                parser.error(f"Unmatched settings in {folder}")
            runs.append(run)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mode in ("standard", "engram"):
        group = [run for run in runs if run["config"]["mode"] == mode]
        curves = [run["metrics"] for run in group]
        averages = [{"step": rows[0]["step"],
                     **{key: mean(row[key] for row in rows)
                        for key in ("train", "val", "training_seconds", "peak_allocated_mib")}}
                    for rows in zip(*curves)]
        summary[mode] = {"parameters": group[0]["parameters"], "mean": averages,
                         "best_mean_val": min(averages, key=lambda row: row["val"])}
        print(mode, averages[-1])
        (args.out_dir / f"{mode}.json").write_text(json.dumps(group, indent=2) + "\n")
    (args.out_dir / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.plot:
        plot(runs, args.out_dir / "loss.png")


if __name__ == "__main__":
    main()
