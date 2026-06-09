#!/usr/bin/env python3
"""
Batch fog-augment float32 LiDAR .bin files (nuScenes LIDAR_TOP layout: x,y,z,intensity,ring).

The repo's native `fog_simulation.py` only walks fixed SeeingThroughFog folder names.
This script applies the same `simulate_fog(...)` pipeline to any directory tree.

Requires precomputed integral tables under:
    <LiDAR_fog_sim>/integral_lookup_tables/original/*.pickle
(as shipped with the LiDAR_fog_sim repo; generate with generate_integral_lookup_table.py if missing).

Example:
    python foggify_bin_folder.py \\
        --input /scratch/Nuscenes/example_work/lidar \\
        --output /scratch/Nuscenes/example_work/lidar_foggy \\
        --alpha 0.06

# Nested layout (mirror tree under output)
python foggify_bin_folder.py \
  --input /scratch/Nuscenes/example_work/lidar \
  --output /scratch/Nuscenes/example_work/lidar_foggy \
  --recursive \
  --alpha 0.06 \
  --n-cpus 8
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

# Ensure imports work when run from any cwd
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_simulation import (  # noqa: E402
    ParameterSet,
    get_available_alphas,
    simulate_fog,
)


def _collect_bin_files(input_root: Path, recursive: bool) -> List[Path]:
    if recursive:
        return sorted(input_root.rglob("*.bin"))
    return sorted(input_root.glob("*.bin"))


def _process_one(job: Tuple[str, str, int, float, float, int, bool, bool, str, bool]) -> None:
    (
        src,
        dst,
        n_features,
        alpha,
        gamma,
        noise,
        hard,
        soft,
        noise_variant,
        gain,
    ) = job
    p = ParameterSet(alpha=alpha, gamma=gamma)
    raw = np.fromfile(src, dtype=np.float32)
    if raw.size % n_features != 0:
        raise ValueError(
            f"{src}: byte length {raw.nbytes} not divisible by "
            f"{n_features} floats (expected nuScenes-style .bin)"
        )
    pc = raw.reshape((-1, n_features))
    pc, _, _ = simulate_fog(
        p,
        pc,
        noise,
        gain=gain,
        noise_variant=noise_variant,
        hard=hard,
        soft=soft,
    )
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    pc.astype(np.float32).tofile(dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fog-augment nuScenes-style .bin LiDAR scans")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Root folder with .bin files")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output root (mirrors relative paths)")
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Recurse into subfolders (default: only top-level *.bin)",
    )
    parser.add_argument(
        "--n-features",
        "-f",
        type=int,
        default=5,
        help="Float32 features per point (nuScenes LIDAR_TOP = 5)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.06,
        help="Target attenuation; snapped to nearest available integral table",
    )
    parser.add_argument("--gamma", type=float, default=0.000001, help="ParameterSet gamma (see fog_simulation.py)")
    parser.add_argument("--noise", type=int, default=10, help="Noise strength passed to simulate_fog")
    parser.add_argument("--noise-variant", type=str, default="v1", choices=["v1", "v2", "v3", "v4"])
    parser.add_argument("--gain", action="store_true", help="Normalize intensities after soft fog")
    parser.add_argument("--no-hard", action="store_true", help="Disable hard-target attenuation")
    parser.add_argument("--no-soft", action="store_true", help="Disable soft (multiple-return) fog")
    parser.add_argument("--n-cpus", "-c", type=int, default=mp.cpu_count())
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-alphas", action="store_true", help="Print available integral alphas and exit")
    args = parser.parse_args()

    if args.list_alphas:
        print("Available alpha values (from integral_lookup_tables/original):")
        for a in get_available_alphas():
            print(f"  {a}")
        return

    input_root = args.input.resolve()
    output_root = args.output.resolve()
    if not input_root.is_dir():
        raise SystemExit(f"Input is not a directory: {input_root}")

    hard = not args.no_hard
    soft = not args.no_soft
    if not hard and not soft:
        raise SystemExit("At least one of hard/soft fog must be enabled.")

    raw_files = _collect_bin_files(input_root, args.recursive)
    # Symlinks are listed by rglob but may be broken (target missing) — np.fromfile then fails.
    files = [p for p in raw_files if p.is_file()]
    n_skip_broken = len(raw_files) - len(files)
    if n_skip_broken:
        print(
            f"Skipping {n_skip_broken} paths that are not readable files "
            f"(broken symlinks or missing targets). Fix links or copy .pcd.bin into this tree.",
            flush=True,
        )
    if not files:
        raise SystemExit(
            f"No readable .bin files under {input_root}"
            f"{' (recursive)' if args.recursive else ''}. "
            f"If you use symlinks, ensure they resolve to existing nuScenes LIDAR_TOP scans."
        )

    jobs: List[Tuple[str, str, int, float, float, int, bool, bool, str, bool]] = []
    for src in files:
        rel = src.relative_to(input_root)
        dst = output_root / rel
        if dst.is_file() and not args.overwrite:
            continue
        jobs.append(
            (
                str(src),
                str(dst),
                args.n_features,
                args.alpha,
                args.gamma,
                args.noise,
                hard,
                soft,
                args.noise_variant,
                args.gain,
            )
        )

    if not jobs:
        print("Nothing to do (all outputs exist; pass --overwrite to replace).")
        return

    alphas = get_available_alphas()
    nearest = min(alphas, key=lambda x: abs(x - args.alpha))
    if nearest != args.alpha:
        print(f"Note: alpha {args.alpha} -> nearest table {nearest}")

    print(f"Input:  {input_root}")
    print(f"Output: {output_root}")
    print(
        f"Scans:  {len(jobs)} to process "
        f"(skipped {len(files) - len(jobs)} existing outputs; "
        f"{n_skip_broken} broken/missing inputs ignored above)"
    )

    with mp.Pool(args.n_cpus) as pool:
        list(tqdm(pool.imap(_process_one, jobs, chunksize=4), total=len(jobs)))

    print("Done.")


if __name__ == "__main__":
    main()
