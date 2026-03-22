"""
plot.py — Renders training plots from JSON data dumps.

Handles two JSON formats produced by train.py:
  1. {"title": "...", "data": {"label": [val, ...]}}  — line plots
     Grid-search files are automatically split into per-group subplots
     using the "group|..." prefix convention in label names.
  2. [{"label": "...", "best_val_bpc": float, ...}]   — summary bar chart
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ── Helpers ───────────────────────────────────────────────────────────────────

def _group_prefix(label: str) -> str:
    """Return the part before the first '|', or 'other' if no '|' present."""
    return label.split("|")[0] if "|" in label else "other"


def _color_cycle(n: int):
    """Return n visually distinct colours from the tab20 colormap."""
    cmap = cm.get_cmap("tab20", max(n, 1))
    return [cmap(i) for i in range(n)]


# ── Plot types ────────────────────────────────────────────────────────────────

def plot_grouped_lines(data: dict, title: str, save_path: Path):
    """
    One subplot per label-prefix group (arch|, heads|, lr|, ...).
    Falls back to a single axes when all labels share the same prefix or
    there is only one group.
    """
    groups = defaultdict(dict)
    for label, values in data.items():
        groups[_group_prefix(label)][label] = values

    n_groups = len(groups)
    if n_groups == 1:
        _plot_single_group(list(groups.values())[0], title, save_path)
        return

    fig, axes = plt.subplots(n_groups, 1, figsize=(11, 4 * n_groups), sharex=False)
    if n_groups == 1:
        axes = [axes]

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

    for ax, (group_name, group_data) in zip(axes, groups.items()):
        colours    = _color_cycle(len(group_data))
        best_label = min(group_data, key=lambda k: min(group_data[k]))

        for (label, values), colour in zip(group_data.items(), colours):
            epochs     = range(1, len(values) + 1)
            is_best    = label == best_label
            short      = label[len(group_name) + 1:] or label
            if is_best:
                short += "  \u2605"
            ax.plot(epochs, values, color=colour,
                    lw=2.2 if is_best else 1.4,
                    alpha=1.0 if is_best else 0.75,
                    linestyle="-" if is_best else "--",
                    label=short)

        ax.set_title(f"Group: {group_name}", fontsize=10, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BPC")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f" \u2713 Rendered (grouped): {save_path.name}")


def _plot_single_group(data: dict, title: str, save_path: Path):
    """Simple multi-line plot for a single group or small data dict."""
    fig, ax    = plt.subplots(figsize=(10, 5))
    colours    = _color_cycle(len(data))
    best_label = min(data, key=lambda k: min(data[k]))

    for (label, values), colour in zip(data.items(), colours):
        is_best = label == best_label
        ax.plot(range(1, len(values) + 1), values, color=colour,
                lw=2.2 if is_best else 1.4,
                linestyle="-" if is_best else "--",
                label=label + ("  \u2605" if is_best else ""))

    ax.set(title=title, xlabel="Epoch", ylabel="BPC")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f" \u2713 Rendered: {save_path.name}")


def plot_summary_bar(records: list, save_path: Path):
    """
    Horizontal bar chart for grid_search_summary.json.
    Records are [{label, best_val_bpc, ...}], sorted ascending by BPC.
    """
    records = sorted(records, key=lambda r: r["best_val_bpc"])
    labels  = [r["label"] for r in records]
    bpcs    = [r["best_val_bpc"] for r in records]
    n       = len(labels)

    colours    = ["#5b8dd9"] * n
    colours[0] = "#f1c40f"   # gold for best (lowest BPC)

    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.45)))
    bars    = ax.barh(range(n), bpcs, color=colours, edgecolor="white", height=0.7)

    for bar, bpc in zip(bars, bpcs):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{bpc:.4f}", va="center", ha="left", fontsize=8)

    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Best Validation BPC (lower is better)")
    ax.set_title("Grid Search Summary \u2014 Ranked", fontweight="bold")

    margin = (max(bpcs) - min(bpcs)) * 0.5 or 0.05
    ax.set_xlim(min(bpcs) - margin, max(bpcs) + margin * 3)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f" \u2713 Rendered (summary bar): {save_path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Generate plots from JSON data dumps.")
    p.add_argument("--plot_dir", type=Path, required=True,
                   help="Directory containing the .json plot data files")
    args = p.parse_args()

    if not args.plot_dir.exists():
        print(f"Error: Directory '{args.plot_dir}' does not exist.")
        return

    json_files = sorted(args.plot_dir.glob("*.json"))
    if not json_files:
        print(f"No .json files found in {args.plot_dir}")
        return

    print(f"Found {len(json_files)} data file(s). Generating plots...")

    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as f:
            payload = json.load(f)

        save_path = json_file.with_suffix(".png")

        # Format 2: summary list
        if isinstance(payload, list):
            plot_summary_bar(payload, save_path)
            continue

        # Format 1: {title, data} line plot
        title = payload.get("title", "Training Plot")
        data  = payload.get("data", {})
        if not data:
            print(f" \u26a0 Skipping {json_file.name}: empty 'data' field.")
            continue

        plot_grouped_lines(data, title, save_path)


if __name__ == "__main__":
    main()