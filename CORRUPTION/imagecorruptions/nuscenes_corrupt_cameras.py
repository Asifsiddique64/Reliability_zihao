#!/usr/bin/env python3
"""
Batch corrupt NuScenes-style camera folders using bethgelab/imagecorruptions.

Maps common assignment choices to library functions:
  - Foggy           -> fog
  - Impulse noise   -> impulse_noise
  - Motion blur     -> motion_blur
  - Snow            -> snow
  - Rain (proxy)    -> spatter  (no true rain in imagecorruptions; spatter = liquid/mud-like)
  - Stylization (proxy) -> frost and/or glass_blur (texture-like; NOT neural artistic style)
  - Camera tilt / misalignment -> small in-plane rotation (OpenCV), not from imagecorruptions

Example:
  cd /path/to/imagecorruptions
  pip install -e .

  python nuscenes_corrupt_cameras.py \\
    --input /scratch/Nuscenes/example_work/camera \\
    --output /scratch/Nuscenes/example_work/camera_corrupted \\
    --corruptions fog impulse_noise motion_blur snow spatter frost glass_blur \\
    --tilt \\
    --severity 3 \\
    -j 8
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
from imagecorruptions import corrupt, corruption_dict
from tqdm import tqdm

ALIAS_MAP = {
    "rain": "spatter",
    "artistic": "glass_blur",
    "stylize": "glass_blur",
    "stylization": "glass_blur",
    "texture": "frost",
    "low-illumination": "low_illumination",
    "low_illumination": "low_illumination",
    "lowillumination": "low_illumination",
    "day-to-night": "low_illumination",
}

# Degrees per severity for mild extrinsic-style misalignment (subtle ghosting risk when fused)
TILT_DEG_PER_SEVERITY = {1: 0.25, 2: 0.5, 3: 1.0, 4: 1.5, 5: 2.5}

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})

# Custom corruptions not provided by `imagecorruptions`.
CUSTOM_CORRUPTIONS = frozenset({"low_illumination", "tilt"})


def _iter_image_files(root: Path, recursive: bool) -> List[Path]:
    if recursive:
        out = []
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                out.append(p)
        return sorted(out)
    return sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed: {path}")


def apply_tilt(rgb: np.ndarray, severity: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    angle = TILT_DEG_PER_SEVERITY[int(np.clip(severity, 1, 5))]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        rgb, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


def apply_low_illumination(rgb: np.ndarray, severity: int) -> np.ndarray:
    """
    Day-to-night proxy:
      - gamma darkening
      - slight bluish tint
      - mild noise (sensor degradation proxy)
    """
    s = int(np.clip(severity, 1, 5))
    gamma_by_s = {1: 1.15, 2: 1.35, 3: 1.65, 4: 2.0, 5: 2.35}
    tint = np.array([0.95, 0.98, 1.08], dtype=np.float32)  # RGB
    noise_sigma_by_s = {1: 0.004, 2: 0.007, 3: 0.01, 4: 0.015, 5: 0.02}

    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    x = x ** gamma_by_s[s]
    x = x * tint[None, None, :]
    x = x + np.random.normal(loc=0.0, scale=noise_sigma_by_s[s], size=x.shape).astype(np.float32)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def process_one(
    in_file: Path,
    input_root: Path,
    output_root: Path,
    corruption_name: str,
    severity: int,
    apply_tilt_first: bool,
) -> Tuple[str, bool, Optional[str]]:
    rel = in_file.relative_to(input_root)
    out_dir = output_root / corruption_name / f"severity_{severity}"
    out_file = out_dir / rel
    try:
        rgb = _read_rgb(in_file)
        if corruption_name == "tilt":
            out_rgb = apply_tilt(rgb, severity)
        elif corruption_name == "low_illumination":
            out_rgb = apply_low_illumination(rgb, severity)
        else:
            if apply_tilt_first:
                rgb = apply_tilt(rgb, severity)
            out_rgb = corrupt(
                rgb,
                corruption_name=corruption_name,
                severity=severity,
            )
        _write_rgb(out_file, out_rgb)
        return (str(in_file), True, None)
    except Exception as e:
        return (str(in_file), False, str(e))


def _process_one_job(job: Tuple[Path, Path, Path, str, int, bool]) -> Tuple[str, bool, Optional[str]]:
    """Helper so multiprocessing can stream results via imap_unordered."""
    in_file, input_root, output_root, corruption_name, severity, tilt_flag = job
    return process_one(in_file, input_root, output_root, corruption_name, severity, tilt_flag)


def resolve_corruption_names(names: Iterable[str]) -> List[str]:
    resolved: List[str] = []
    for raw in names:
        key = raw.strip().lower()
        key = ALIAS_MAP.get(key, key)
        if key not in corruption_dict and key not in CUSTOM_CORRUPTIONS:
            avail = ", ".join(sorted(corruption_dict.keys()))
            extra = f"Custom: {sorted(CUSTOM_CORRUPTIONS)}"
            raise SystemExit(
                f"Unknown corruption '{raw}'. Valid: {avail}\nAliases: {ALIAS_MAP}\n{extra}"
            )
        resolved.append(key)
    return resolved


def main() -> None:
    p = argparse.ArgumentParser(description="Corrupt NuScenes camera images with imagecorruptions (+ optional tilt)")
    p.add_argument("--input", "-i", type=Path, required=True, help="e.g. .../example_work/camera")
    p.add_argument("--output", "-o", type=Path, required=True, help="Root output folder")
    p.add_argument(
        "--corruptions",
        "-c",
        nargs="+",
        default=[
            "fog",
            "impulse_noise",
            "motion_blur",
            "snow",
            "spatter",
            "frost",
            "glass_blur",
        ],
        help="imagecorruptions names (use 'spatter' as rain-like; 'frost'/'glass_blur' as texture proxies)",
    )
    p.add_argument("--severity", "-s", type=int, default=3, help="1=mild, 5=strong (integer 1..5)")
    p.add_argument(
        "--tilt",
        action="store_true",
        help="Apply small in-plane rotation before each corruption (simulates slight camera roll/yaw error).",
    )
    p.add_argument(
        "--tilt-only",
        action="store_true",
        help="Only apply geometric tilt (saved under corruption folder name 'tilt').",
    )
    p.add_argument("--recursive", "-r", action="store_true", help="Recurse into CAM_* subfolders (recommended)")
    p.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = p.parse_args()
    if args.severity not in (1, 2, 3, 4, 5):
        sys.exit("--severity must be 1..5")

    input_root = args.input.resolve()
    output_root = args.output.resolve()
    if not input_root.is_dir():
        sys.exit(f"Not a directory: {input_root}")

    names = resolve_corruption_names(args.corruptions)
    if args.tilt_only:
        names = ["tilt"]

    files = _iter_image_files(input_root, args.recursive)
    if not files:
        sys.exit(f"No images under {input_root}. Use --recursive for nested CAM_* folders.")

    jobs: List[Tuple[Path, Path, Path, str, int, bool]] = []
    for cname in names:
        tilt_flag = args.tilt and cname != "tilt"
        for f in files:
            jobs.append((f, input_root, output_root, cname, args.severity, tilt_flag))

    errors: List[str] = []
    with Pool(args.j) as pool:
        for path_s, ok, err in tqdm(
            pool.imap_unordered(_process_one_job, jobs, chunksize=4),
            total=len(jobs),
            desc="corrupt",
        ):
            if not ok:
                errors.append(f"{path_s}: {err}")

    print(f"Done. Wrote under {output_root}/<corruption>/severity_{args.severity}/...")
    if errors:
        print(f"{len(errors)} failures (showing up to 10):")
        for line in errors[:10]:
            print(line)
        sys.exit(1)


if __name__ == "__main__":
    main()
