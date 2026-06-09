#!/usr/bin/env python3
"""Visualize training logs from BEVFusion fine-tuning runs.

Parses .log.json files from run directories and plots:
- Training loss vs epoch
- Validation mAP and NDS vs epoch
- Helps diagnose overfitting (val metrics degrade while loss improves)

Usage:
  python tools/visualize_training_logs.py runs/run-3e2f3710
  python tools/visualize_training_logs.py runs/run-abc123 runs/run-def456 -o comparison.png

  For plots, install matplotlib: pip install matplotlib
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def _parse_json_line(line: str) -> Optional[dict]:
    """Parse a JSON line, handling NaN/Infinity."""
    if not line.strip():
        return None
    try:
        # MMCV logs use Python literal NaN/Infinity - JSON doesn't support them
        line = line.replace("NaN", "null").replace("Infinity", "null").replace("-Infinity", "null")
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def load_log_json(log_path: str) -> List[dict]:
    """Load all JSON objects from a .log.json file."""
    records = []
    with open(log_path) as f:
        for line in f:
            obj = _parse_json_line(line)
            if obj and isinstance(obj, dict):
                records.append(obj)
    return records


def extract_metrics(records: List[dict]) -> Tuple[dict, dict, dict]:
    """Extract per-epoch train loss and validation metrics.

    Returns:
        train_epochs: {epoch: [loss_values]} - one value per logged iter
        val_metrics: {epoch: {metric: value}} - mAP, NDS, etc.
        train_loss_per_epoch: {epoch: mean_loss} - for plotting
    """
    train_epochs = {}
    val_metrics = {}
    train_loss_per_epoch = {}

    for r in records:
        mode = r.get("mode")
        epoch = r.get("epoch")
        if epoch is None:
            continue

        if mode == "train":
            loss = r.get("loss")
            if loss is not None and not (isinstance(loss, float) and math.isnan(loss)):
                train_epochs.setdefault(epoch, []).append(loss)
        elif mode == "val":
            val_metrics[epoch] = {}
            for k, v in r.items():
                if k in ("object/map", "object/nds") or (k.startswith("object/") and ("ap_dist" in k or "err" in k)):
                    if v is not None:
                        try:
                            if isinstance(v, float) and math.isnan(v):
                                continue
                        except (TypeError, ValueError):
                            pass
                        val_metrics[epoch][k] = v

    for epoch, losses in train_epochs.items():
        if losses:
            train_loss_per_epoch[epoch] = np.mean(losses)

    return train_epochs, val_metrics, train_loss_per_epoch


def plot_run(
    run_dir: str,
    label: Optional[str] = None,
    ax_loss=None,
    ax_val=None,
    color=None,
):
    """Plot metrics from a single run directory."""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    log_files = list(run_path.glob("*.log.json"))
    if not log_files:
        raise FileNotFoundError(f"No .log.json file in {run_dir}")

    log_path = log_files[0]
    records = load_log_json(str(log_path))
    _, val_metrics, train_loss_per_epoch = extract_metrics(records)

    epochs = sorted(train_loss_per_epoch.keys())
    losses = [train_loss_per_epoch[e] for e in epochs]
    map_vals = [val_metrics.get(e, {}).get("object/map") for e in epochs]
    nds_vals = [val_metrics.get(e, {}).get("object/nds") for e in epochs]

    # Filter out None/NaN for validation
    map_vals = [float(x) if x is not None and not (isinstance(x, float) and math.isnan(x)) else None for x in map_vals]
    nds_vals = [float(x) if x is not None and not (isinstance(x, float) and math.isnan(x)) else None for x in nds_vals]

    display_label = label or run_path.name

    try:
        import matplotlib.pyplot as plt

        if ax_loss is None:
            fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(12, 5))
            fig.suptitle(f"Training logs: {display_label}", fontsize=12)

        ax_loss.plot(epochs, losses, "o-", label=display_label, color=color)
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Training Loss")
        ax_loss.set_title("Training Loss")
        ax_loss.legend()
        ax_loss.grid(True, alpha=0.3)

        valid_epochs = [e for e, m in zip(epochs, map_vals) if m is not None]
        valid_map = [m for m in map_vals if m is not None]
        valid_nds = [n for e, n in zip(epochs, nds_vals) if n is not None]

        if valid_epochs:
            ax_val.plot(valid_epochs, valid_map, "s-", label=f"{display_label} mAP", color=color)
            if valid_nds:
                ax_val_twin = ax_val.twinx()
                ax_val_twin.plot(valid_epochs, valid_nds, "^-", alpha=0.7, label=f"{display_label} NDS", color=color, linestyle="--")
                ax_val_twin.set_ylabel("NDS")
                ax_val_twin.legend(loc="upper right")
        ax_val.set_xlabel("Epoch")
        ax_val.set_ylabel("mAP")
        ax_val.set_title("Validation mAP (and NDS)")
        ax_val.legend(loc="upper left")
        ax_val.grid(True, alpha=0.3)
        ax_val.set_ylim(0, 1)

        return ax_loss, ax_val, epochs, losses, map_vals, nds_vals
    except ImportError:
        print("matplotlib not installed. Install with: pip install matplotlib")
        print("\nEpoch | Loss   | mAP    | NDS")
        print("-" * 40)
        for e, l, m, n in zip(epochs, losses, map_vals, nds_vals):
            m_str = f"{m:.4f}" if m is not None else "N/A"
            n_str = f"{n:.4f}" if n is not None else "N/A"
            print(f"{e:5} | {l:.4f} | {m_str} | {n_str}")
        return None, None, epochs, losses, map_vals, nds_vals


def main():
    parser = argparse.ArgumentParser(
        description="Visualize BEVFusion training logs (loss, mAP, NDS) to diagnose overfitting."
    )
    parser.add_argument(
        "run_dirs",
        nargs="+",
        help="One or more run directories (e.g. runs/run-3e2f3710)",
    )
    parser.add_argument("-o", "--output", help="Save figure to this path")
    parser.add_argument("--no-plot", action="store_true", help="Only print table, no plot")
    args = parser.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        has_mpl = True
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(args.run_dirs), 1)))
    except ImportError:
        has_mpl = False
        colors = [None] * len(args.run_dirs)

    ax_loss, ax_val = None, None

    for i, run_dir in enumerate(args.run_dirs):
        try:
            ax_loss, ax_val, epochs, losses, map_vals, nds_vals = plot_run(
                run_dir,
                label=Path(run_dir).name,
                ax_loss=ax_loss,
                ax_val=ax_val,
                color=colors[i] if has_mpl else None,
            )
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            continue

        # Print best epoch and check for overfitting
        valid = [(e, m) for e, m in zip(epochs, map_vals) if m is not None]
        if valid:
            best_epoch, best_map = max(valid, key=lambda x: x[1])
            last_epoch, last_map = max(valid, key=lambda x: x[0])
            print(f"{run_dir}: best mAP {best_map:.4f} at epoch {best_epoch}")
            if best_epoch < last_epoch and best_map > last_map + 0.01:
                print(
                    f"  -> Overfitting detected: val mAP dropped from {best_map:.3f} (ep{best_epoch}) "
                    f"to {last_map:.3f} (ep{last_epoch}). Use earlier checkpoint or reduce epochs/LR."
                )

    if has_mpl and ax_loss is not None and not args.no_plot:
        plt.tight_layout()
        if args.output:
            plt.savefig(args.output, dpi=150, bbox_inches="tight")
            print(f"Saved to {args.output}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
