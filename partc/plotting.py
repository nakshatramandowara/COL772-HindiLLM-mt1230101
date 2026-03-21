"""
plot.py — Renders training plots from JSON data dumps.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_lines(data: dict, title: str, save_path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for label, values in data.items():
        # Assumes x-axis represents epochs (1 to N)
        ax.plot(range(1, len(values) + 1), values, marker="o", label=label)
        
    ax.set(title=title, xlabel="Epoch", ylabel="BPC")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f" ✓ Rendered: {save_path.name}")

def main():
    p = argparse.ArgumentParser(description="Generate plots from JSON data dumps.")
    p.add_argument("--plot_dir", type=Path, required=True, help="Directory containing the .json plot data")
    args = p.parse_args()

    if not args.plot_dir.exists():
        print(f"Error: Directory '{args.plot_dir}' does not exist.")
        return

    json_files = list(args.plot_dir.glob("*.json"))
    if not json_files:
        print(f"No .json files found in {args.plot_dir}")
        return

    print(f"Found {len(json_files)} data files. Generating plots...")
    
    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as f:
            payload = json.load(f)

        title = payload.get("title", "Training Plot")
        data = payload.get("data", {})
        
        # Swap the extension from .json back to .png for saving the image
        save_path = json_file.with_suffix(".png")
        
        plot_lines(data, title, save_path)

if __name__ == "__main__":
    main()