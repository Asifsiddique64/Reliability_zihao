#!/usr/bin/env python3
"""
Custom batch LiDAR corruption (nuScenes .bin: x,y,z,intensity,ring) with
strong confidence-drop controls and near-range protection.

This script is intentionally independent from integral lookup tables.
It is inspired by CARLA-style exponential transmittance + visibility loss:
  - intensity attenuation that increases with range
  - distance-aware point dropout (more aggressive far away)
  - range jitter (optionally outward-biased to avoid ego crowding)

Key design goal:
  avoid unrealistic "near-ego fog crowding" while still enabling large model
  confidence drops at high severity.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm


def _collect_bin_files(input_root: Path, recursive: bool) -> List[Path]:
    if recursive:
        return sorted(input_root.rglob("*.bin"))
    return sorted(input_root.glob("*.bin"))


def _apply_custom_corruption(
    pc: np.ndarray,
    alpha: float,
    near_protect: float,
    att_scale: float,
    drop_scale: float,
    min_keep_prob: float,
    jitter_scale: float,
    jitter_std: float,
    max_jitter: float,
    outward_only: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    # pc columns: x,y,z,intensity,ring(…)
    xyz = pc[:, :3]
    r = np.linalg.norm(xyz, axis=1) + 1e-9

    # Normalize severity from alpha; allow alpha > 0.2 without table caps.
    sev = max(alpha, 0.0)

    # 1) Intensity attenuation (Beer-Lambert style)
    # Stronger than stock hard fog to force confidence drop at high sev.
    effective_beta = att_scale * sev
    trans = np.exp(-2.0 * effective_beta * r)
    out = pc.copy()
    out[:, 3] = np.clip(out[:, 3] * trans, 0.0, 255.0)

    # 2) Distance-aware dropout with near protection
    far = np.maximum(r - near_protect, 0.0)
    keep_prob = np.exp(-drop_scale * sev * far)
    keep_prob = np.clip(keep_prob, min_keep_prob, 1.0)
    keep_prob[r <= near_protect] = 1.0
    keep_mask = rng.random(len(r)) <= keep_prob
    out = out[keep_mask]
    if len(out) == 0:
        return out

    # 3) Range jitter (for remaining points), increasing with distance
    xyz = out[:, :3]
    r = np.linalg.norm(xyz, axis=1) + 1e-9
    far = np.maximum(r - near_protect, 0.0)

    # Jitter magnitude in meters, distance-aware.
    base = jitter_scale * sev * far
    noise = rng.normal(loc=base, scale=jitter_std * (1.0 + far), size=len(r))
    if outward_only:
        noise = np.maximum(noise, 0.0)
    noise = np.clip(noise, -max_jitter, max_jitter)
    noise[r <= near_protect] = 0.0

    new_r = np.maximum(r + noise, 0.5)
    scale = (new_r / r)[:, None]
    out[:, :3] = xyz * scale

    # Mild extra attenuation after jitter to mimic denser far fog.
    out[:, 3] = np.clip(out[:, 3] * np.exp(-0.5 * sev * np.maximum(new_r - r, 0.0)), 0.0, 255.0)
    return out


def _process_one(
    job: Tuple[
        str,
        str,
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        bool,
        int,
    ]
) -> None:
    (
        src,
        dst,
        n_features,
        alpha,
        near_protect,
        att_scale,
        drop_scale,
        min_keep_prob,
        jitter_scale,
        jitter_std,
        outward_only,
        seed,
    ) = job
    raw = np.fromfile(src, dtype=np.float32)
    if raw.size % n_features != 0:
        raise ValueError(
            f"{src}: byte length {raw.nbytes} not divisible by {n_features} floats"
        )
    pc = raw.reshape((-1, n_features))
    # deterministic per-file seed
    file_seed = (abs(hash(src)) + seed) % (2**32 - 1)
    rng = np.random.default_rng(file_seed)
    out = _apply_custom_corruption(
        pc=pc,
        alpha=alpha,
        near_protect=near_protect,
        att_scale=att_scale,
        drop_scale=drop_scale,
        min_keep_prob=min_keep_prob,
        jitter_scale=jitter_scale,
        jitter_std=jitter_std,
        max_jitter=12.0,
        outward_only=outward_only,
        rng=rng,
    )
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.astype(np.float32).tofile(dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom strong LiDAR fog corruption")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input root with .bin files")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output root")
    parser.add_argument("--recursive", "-r", action="store_true", help="Recurse into subfolders")
    parser.add_argument("--n-features", "-f", type=int, default=5, help="Floats per point (nuScenes: 5)")
    parser.add_argument("--alpha", type=float, default=0.2, help="Severity scalar (not table-capped)")
    parser.add_argument("--near-protect", type=float, default=8.0, help="Meters kept mostly intact")
    parser.add_argument("--att-scale", type=float, default=3.0, help="Intensity attenuation strength")
    parser.add_argument("--drop-scale", type=float, default=0.12, help="Distance dropout strength")
    parser.add_argument("--min-keep-prob", type=float, default=0.02, help="Lower bound on keep probability")
    parser.add_argument("--jitter-scale", type=float, default=0.06, help="Distance jitter strength")
    parser.add_argument("--jitter-std", type=float, default=0.03, help="Jitter stochasticity")
    parser.add_argument("--allow-inward", action="store_true", help="Allow inward jitter (can crowd ego)")
    parser.add_argument("--n-cpus", "-c", type=int, default=mp.cpu_count())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_root = args.input.resolve()
    output_root = args.output.resolve()
    if not input_root.is_dir():
        raise SystemExit(f"Input is not a directory: {input_root}")

    raw_files = _collect_bin_files(input_root, args.recursive)
    files = [p for p in raw_files if p.is_file()]
    if not files:
        raise SystemExit(f"No readable .bin files under {input_root}")

    jobs = []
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
                args.near_protect,
                args.att_scale,
                args.drop_scale,
                args.min_keep_prob,
                args.jitter_scale,
                args.jitter_std,
                (not args.allow_inward),
                args.seed,
            )
        )

    if not jobs:
        print("Nothing to do (all outputs exist; pass --overwrite to replace).")
        return

    print(f"Input:  {input_root}")
    print(f"Output: {output_root}")
    print(f"Scans:  {len(jobs)} (skipped {len(files) - len(jobs)} existing)")
    print(
        "Params:",
        f"alpha={args.alpha}",
        f"near_protect={args.near_protect}",
        f"att_scale={args.att_scale}",
        f"drop_scale={args.drop_scale}",
        f"jitter_scale={args.jitter_scale}",
        f"jitter_std={args.jitter_std}",
        f"outward_only={not args.allow_inward}",
    )

    with mp.Pool(args.n_cpus) as pool:
        list(tqdm(pool.imap(_process_one, jobs, chunksize=4), total=len(jobs)))

    print("Done.")


if __name__ == "__main__":
    main()
