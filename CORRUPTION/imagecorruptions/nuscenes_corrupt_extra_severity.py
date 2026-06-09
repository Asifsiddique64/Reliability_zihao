#!/usr/bin/env python3
"""
Apply stronger-than-severity-5 corruptions for low illumination and impulse noise.

Standard imagecorruptions severity tops out at 5. This script:
  - low_illumination: apply the existing day-to-night proxy at severity 5, then
    darken further with extra gamma + brightness scaling.
  - impulse_noise: apply impulse_noise at severity 5, then add extra Gaussian noise.

Output layout matches nuscenes_corrupt_cameras.py, with an extra suffix on the folder:
  <output>/<corruption>/severity_5_extra<N>/...
  With --all-cameras:
  <output>/<corruption>/severity_5_extra<N>/camera/<CAM_NAME>/<filename>

Examples:

  nuScenes mini (local camera folders):
    python nuscenes_corrupt_extra_severity.py \\
      --input /scratch/nuscenes_mini/samples \\
      --output /scratch/Modified_datasets/nuscenes_mini_corrupt/camera \\
      --recursive \\
      --corruptions low_illumination impulse_noise \\
      --extra-level 2 \\
      -j 16

  Full val set, all 6 cameras (reads every camera view from the NuScenes PKL):
    python nuscenes_corrupt_extra_severity.py \\
      --input /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/main \\
      --output /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/corrupt/camera_new \\
      --all-cameras \\
      --nuscenes-pkl /scratch/Nuscenes/nuscenes_infos_val.pkl \\
      --nuscenes-root /scratch/Nuscenes \\
      --corruptions low_illumination --extra-level 3 -j 8
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from imagecorruptions import corrupt
from tqdm import tqdm

from nuscenes_corrupt_cameras import (
    _iter_image_files,
    _read_rgb,
    _write_rgb,
    apply_low_illumination,
)

NUSCENES_CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

BASE_SEVERITY = 5

# Incremental darkening applied after low_illumination severity 5 (already gamma 2.35).
# Kept subtle at extra 1; ramp up gradually for levels 2–3.
EXTRA_DARK_GAMMA = {1: 1.10, 2: 1.25, 3: 1.45}
EXTRA_DARK_BRIGHTNESS = {1: 0.88, 2: 0.75, 3: 0.60}

# Extra Gaussian noise sigma (0..1 scale) added after impulse_noise severity 5.
EXTRA_GAUSSIAN_SIGMA = {1: 0.12, 2: 0.20, 3: 0.30}


def apply_extra_darkening(
    rgb: np.ndarray,
    extra_level: int,
    gamma_override: Optional[float] = None,
    brightness_override: Optional[float] = None,
) -> np.ndarray:
    level = int(np.clip(extra_level, 1, 3))
    gamma = float(gamma_override if gamma_override is not None else EXTRA_DARK_GAMMA[level])
    brightness = float(
        brightness_override if brightness_override is not None else EXTRA_DARK_BRIGHTNESS[level]
    )

    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    x = (x * brightness) ** gamma
    return (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_extra_gaussian_noise(
    rgb: np.ndarray,
    extra_level: int,
    sigma_override: Optional[float] = None,
) -> np.ndarray:
    level = int(np.clip(extra_level, 1, 3))
    sigma = float(sigma_override if sigma_override is not None else EXTRA_GAUSSIAN_SIGMA[level])

    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    x = x + np.random.normal(loc=0.0, scale=sigma, size=x.shape).astype(np.float32)
    return (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def process_one(
    in_file: Path,
    input_root: Path,
    output_root: Path,
    corruption_name: str,
    extra_level: int,
    gamma_override: Optional[float],
    brightness_override: Optional[float],
    sigma_override: Optional[float],
) -> Tuple[str, bool, Optional[str]]:
    rel = in_file.relative_to(input_root)
    out_dir = output_root / corruption_name / f"severity_{BASE_SEVERITY}_extra{extra_level}"
    out_file = out_dir / rel
    try:
        rgb = _read_rgb(in_file)
        if corruption_name == "low_illumination":
            rgb = apply_low_illumination(rgb, BASE_SEVERITY)
            out_rgb = apply_extra_darkening(
                rgb,
                extra_level,
                gamma_override=gamma_override,
                brightness_override=brightness_override,
            )
        elif corruption_name == "impulse_noise":
            rgb = corrupt(rgb, corruption_name="impulse_noise", severity=BASE_SEVERITY)
            out_rgb = apply_extra_gaussian_noise(
                rgb,
                extra_level,
                sigma_override=sigma_override,
            )
        else:
            raise ValueError(f"Unsupported corruption: {corruption_name}")

        _write_rgb(out_file, out_rgb)
        return (str(in_file), True, None)
    except Exception as exc:
        return (str(in_file), False, str(exc))


def _process_one_job(
    job: Tuple[Path, Path, Path, str, int, Optional[float], Optional[float], Optional[float]],
) -> Tuple[str, bool, Optional[str]]:
    (
        in_file,
        input_root,
        output_root,
        corruption_name,
        extra_level,
        gamma_override,
        brightness_override,
        sigma_override,
    ) = job
    return process_one(
        in_file,
        input_root,
        output_root,
        corruption_name,
        extra_level,
        gamma_override,
        brightness_override,
        sigma_override,
    )


def process_one_abs_out(
    in_file: Path,
    output_root: Path,
    corruption_name: str,
    extra_level: int,
    gamma_override: Optional[float],
    brightness_override: Optional[float],
    sigma_override: Optional[float],
    rel_out: Path,
) -> Tuple[str, bool, Optional[str]]:
    """Like process_one but with an explicit relative output path (for --all-cameras)."""
    out_file = output_root / corruption_name / f"severity_{BASE_SEVERITY}_extra{extra_level}" / rel_out
    try:
        rgb = _read_rgb(in_file)
        if corruption_name == "low_illumination":
            rgb = apply_low_illumination(rgb, BASE_SEVERITY)
            out_rgb = apply_extra_darkening(
                rgb, extra_level,
                gamma_override=gamma_override,
                brightness_override=brightness_override,
            )
        elif corruption_name == "impulse_noise":
            rgb = corrupt(rgb, corruption_name="impulse_noise", severity=BASE_SEVERITY)
            out_rgb = apply_extra_gaussian_noise(rgb, extra_level, sigma_override=sigma_override)
        else:
            raise ValueError(f"Unsupported corruption: {corruption_name}")
        _write_rgb(out_file, out_rgb)
        return (str(in_file), True, None)
    except Exception as exc:
        return (str(in_file), False, str(exc))


def _process_one_job_abs(
    job: Tuple[Path, Path, str, int, Optional[float], Optional[float], Optional[float], Path],
) -> Tuple[str, bool, Optional[str]]:
    in_file, output_root, corruption_name, extra_level, gamma_override, brightness_override, sigma_override, rel_out = job
    return process_one_abs_out(
        in_file, output_root, corruption_name, extra_level,
        gamma_override, brightness_override, sigma_override, rel_out,
    )


def resolve_corruption_names(names: List[str]) -> List[str]:
    allowed = {"low_illumination", "impulse_noise"}
    aliases = {
        "low-illumination": "low_illumination",
        "lowillumination": "low_illumination",
        "day-to-night": "low_illumination",
        "impulse-noise": "impulse_noise",
    }
    resolved: List[str] = []
    for raw in names:
        key = aliases.get(raw.strip().lower(), raw.strip().lower())
        if key not in allowed:
            raise SystemExit(
                f"Unknown corruption '{raw}'. Supported: {sorted(allowed)} "
                f"(aliases: {sorted(aliases)})"
            )
        resolved.append(key)
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Apply low_illumination / impulse_noise at severity 5, then add extra "
            "darkening or Gaussian noise beyond the library maximum."
        )
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input image root")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output root")
    parser.add_argument(
        "--corruptions",
        "-c",
        nargs="+",
        default=["low_illumination", "impulse_noise"],
        help="One or both of: low_illumination impulse_noise",
    )
    parser.add_argument(
        "--extra-level",
        "-e",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Extra strength beyond severity 5 (1=subtle, 3=strongest)",
    )
    parser.add_argument(
        "--dark-gamma",
        type=float,
        default=None,
        help="Override extra gamma for low_illumination (applied after severity 5)",
    )
    parser.add_argument(
        "--dark-brightness",
        type=float,
        default=None,
        help="Override extra brightness scale for low_illumination in (0, 1]",
    )
    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=None,
        help="Override extra Gaussian sigma for impulse_noise (0..1 scale, after severity 5)",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Recurse into CAM_* subfolders (recommended for nuScenes mini)",
    )
    parser.add_argument(
        "--all-cameras",
        action="store_true",
        help=(
            "Read all 6 NuScenes camera views from --nuscenes-pkl for each CAM_FRONT "
            "image found under --input. Output: <corruption>/severity_5_extra<N>/camera/<CAM>/<file>. "
            "Requires --nuscenes-pkl."
        ),
    )
    parser.add_argument(
        "--nuscenes-pkl",
        type=Path,
        default=None,
        help="Path to nuscenes_infos_val.pkl (required with --all-cameras)",
    )
    parser.add_argument(
        "--nuscenes-root",
        type=Path,
        default=Path("/scratch/Nuscenes"),
        help="NuScenes dataset root for resolving image paths (default: /scratch/Nuscenes)",
    )
    parser.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = parser.parse_args()

    if args.dark_brightness is not None and not (0.0 < args.dark_brightness <= 1.0):
        sys.exit("--dark-brightness must be in (0, 1]")
    if args.gaussian_sigma is not None and args.gaussian_sigma < 0.0:
        sys.exit("--gaussian-sigma must be >= 0")
    if args.all_cameras and args.nuscenes_pkl is None:
        sys.exit("--all-cameras requires --nuscenes-pkl")

    input_root = args.input.resolve()
    output_root = args.output.resolve()
    if not input_root.is_dir():
        sys.exit(f"Not a directory: {input_root}")

    names = resolve_corruption_names(args.corruptions)

    use_abs_jobs = False
    jobs_std: List[Tuple] = []
    jobs_abs: List[Tuple] = []

    if args.all_cameras:
        nusc_root = args.nuscenes_root.resolve()
        pkl_path = args.nuscenes_pkl.resolve()
        if not pkl_path.is_file():
            sys.exit(f"Missing {pkl_path}")
        with open(pkl_path, "rb") as fp:
            infos = pickle.load(fp)["infos"]
        print(f"Building CAM_FRONT basename index ({len(infos)} PKL rows)...", flush=True)
        basename_to_idx: Dict[str, int] = {}
        for idx, inf in enumerate(infos):
            name = Path(inf["cams"]["CAM_FRONT"]["data_path"]).name
            if name not in basename_to_idx:
                basename_to_idx[name] = idx
        print(f"  {len(basename_to_idx)} unique CAM_FRONT basenames (ready).", flush=True)

        # Find CAM_FRONT jpgs under --input
        cam_front = input_root / "camera" / "CAM_FRONT"
        if cam_front.is_dir():
            front_files = sorted(p for p in cam_front.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        else:
            front_files = [p for p in _iter_image_files(input_root, recursive=True) if "CAM_FRONT" in p.parts]
        if not front_files:
            sys.exit(f"No CAM_FRONT images found under {input_root}.")

        for corruption_name in names:
            for fp in front_files:
                idx = basename_to_idx.get(fp.name, -1)
                if idx < 0:
                    sys.exit(f"No sample with CAM_FRONT basename {fp.name!r} in {pkl_path}.")
                inf = infos[idx]
                for cam in NUSCENES_CAMERAS:
                    data_path = inf["cams"][cam]["data_path"]
                    src = Path(data_path)
                    if not src.is_file():
                        src = (nusc_root / str(data_path).lstrip("/")).resolve()
                    if not src.is_file():
                        sys.exit(f"Missing file for {cam}: {src}")
                    rel_out = Path(f"camera/{cam}/{src.name}")
                    jobs_abs.append((
                        src, output_root, corruption_name, args.extra_level,
                        args.dark_gamma, args.dark_brightness, args.gaussian_sigma, rel_out,
                    ))
        use_abs_jobs = True
        print(f"All-cameras mode: {len(front_files)} samples × {len(NUSCENES_CAMERAS)} cams × {len(names)} corruptions = {len(jobs_abs)} jobs")
    else:
        files = _iter_image_files(input_root, args.recursive)
        if not files:
            sys.exit(f"No images under {input_root}. Use --recursive for nested CAM_* folders.")
        jobs_std = [
            (in_file, input_root, output_root, corruption_name,
             args.extra_level, args.dark_gamma, args.dark_brightness, args.gaussian_sigma)
            for corruption_name in names
            for in_file in files
        ]
        print(f"Images: {len(files)}  Corruptions: {len(names)}  Jobs: {len(jobs_std)}")

    for cname in names:
        print(f"  {cname}: severity {BASE_SEVERITY}_extra{args.extra_level}")

    errors: List[str] = []
    if use_abs_jobs:
        with Pool(args.j) as pool:
            for path_s, ok, err in tqdm(
                pool.imap_unordered(_process_one_job_abs, jobs_abs, chunksize=8),
                total=len(jobs_abs),
                desc="extra corrupt",
            ):
                if not ok:
                    errors.append(f"{path_s}: {err}")
    else:
        with Pool(args.j) as pool:
            for path_s, ok, err in tqdm(
                pool.imap_unordered(_process_one_job, jobs_std, chunksize=4),
                total=len(jobs_std),
                desc="extra corrupt",
            ):
                if not ok:
                    errors.append(f"{path_s}: {err}")

    print(f"Done. Wrote under {output_root}/<corruption>/severity_{BASE_SEVERITY}_extra{args.extra_level}/...")
    if errors:
        print(f"{len(errors)} failures (showing up to 10):")
        for line in errors[:10]:
            print(line)
        sys.exit(1)


if __name__ == "__main__":
    main()
