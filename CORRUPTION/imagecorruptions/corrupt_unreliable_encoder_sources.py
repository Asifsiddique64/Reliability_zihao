#!/usr/bin/env python3
"""
Apply image corruptions to the corrupt-source camera images only (disjoint from clean).

Typical layout (separate corrupt_source folder, sibling to clean/):
  train_encoder_20k/
    clean/                 # 10k clean (do not corrupt)
    corrupt_source/        # ~14k sources for corruption — point --input here
      camera/CAM_FRONT/*.jpg
    lidar/

Pre-split layout (easiest): ``train_encoder_24k/corrupt_0`` … ``corrupt_6`` each with ~2k
camera images — use ``--pre-split-root`` (corrupt_k → k-th corruption in ``-c`` order).

Default mapping (encoder training protocol):
  - fog, frost, glass_blur, impulse_noise, motion_blur, snow  -> severity 3
  - low_illumination                                         -> severity 5

Each corruption writes to:
  <output>/<corruption_name>/severity_<S>/  + same relative path as under --input

Example — corrupt_source with nested camera/CAM_FRONT (after: pip install -e .):
  python corrupt_unreliable_encoder_sources.py \\
    --input /scratch/Modified_datasets/unreliable_dataset/train_encoder_20k/corrupt_source \\
    --output /scratch/Modified_datasets/unreliable_dataset/train_encoder_20k/camera_corrupted \\
    --recursive -j 8

Example — 14k sources split into 7 disjoint sets of 2k (one corruption type each; no image twice):
  python corrupt_unreliable_encoder_sources.py -i .../corrupt_source -o .../camera_corrupted \\
    --recursive --partition-per-class 2000 --seed 42 -j 8

Requires exactly 7×2000=14000 images. Order of -c fog frost ... assigns chunk0→fog, chunk1→frost, ...

Pre-split example (corrupt_0→fog, corrupt_1→frost, …):
  python corrupt_unreliable_encoder_sources.py \\
    --pre-split-root /scratch/.../unreliable_dataset/train_encoder_24k \\
    -o .../camera_corrupted -j 8

All six cameras (6× more outputs): same as above plus PKL lookup for sibling views:
  python corrupt_unreliable_encoder_sources.py \\
    --pre-split-root .../train_encoder_24k -o .../camera_corrupted \\
    --all-cameras --nuscenes-pkl /scratch/Nuscenes/nuscenes_infos_train.pkl \\
    --nuscenes-root /scratch/Nuscenes --expect-per-folder 2000 -j 8

Requires CAM_FRONT copies under each corrupt_k/camera/CAM_FRONT/; other views are read from nuScenes.

If your jpgs sit directly under corrupt_source/ (no subdirs), omit --recursive.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow `python /path/to/corrupt_unreliable_encoder_sources.py` from any cwd
_CORRUPTION_DIR = Path(__file__).resolve().parent
if str(_CORRUPTION_DIR) not in sys.path:
    sys.path.insert(0, str(_CORRUPTION_DIR))

import numpy as np
from tqdm import tqdm

from imagecorruptions import corrupt

from nuscenes_corrupt_cameras import (
    _iter_image_files,
    _process_one_job,
    _read_rgb,
    _write_rgb,
    apply_low_illumination,
    apply_tilt,
    resolve_corruption_names,
)

NUSCENES_CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

# Default severities for unreliable-encoder 7 corruption types
DEFAULT_SEVERITY_BY_CORRUPTION: Dict[str, int] = {
    "fog": 3,
    "frost": 3,
    "glass_blur": 3,
    "impulse_noise": 3,
    "motion_blur": 3,
    "snow": 3,
    "low_illumination": 5,
}


def process_one_abs_out(
    in_file: Path,
    output_root: Path,
    corruption_name: str,
    severity: int,
    apply_tilt_first: bool,
    rel_out: Path,
) -> Tuple[str, bool, Optional[str]]:
    """Like nuscenes_corrupt_cameras.process_one but input can be anywhere; output rel is explicit."""
    out_file = output_root / corruption_name / f"severity_{severity}" / rel_out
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


def _process_one_job_abs(
    job: Tuple[Path, Path, str, int, bool, Path],
) -> Tuple[str, bool, Optional[str]]:
    in_file, output_root, corruption_name, severity, tilt_flag, rel_out = job
    return process_one_abs_out(
        in_file, output_root, corruption_name, severity, tilt_flag, rel_out
    )


def _resolve_nusc_path(data_path: str, nusc_root: Path) -> Path:
    p = Path(data_path)
    if p.is_file():
        return p.resolve()
    cand = (nusc_root / str(data_path).replace("\\", "/").lstrip("/")).resolve()
    if cand.is_file():
        return cand
    return p.resolve()


def _build_cam_front_basename_to_index(infos: List[dict]) -> Dict[str, int]:
    """O(len(infos)) once; lookups O(1). Linear scan per file was ~O(14k × 28k) and looked hung."""
    m: Dict[str, int] = {}
    for idx, inf in enumerate(infos):
        name = Path(inf["cams"]["CAM_FRONT"]["data_path"]).name
        if name not in m:
            m[name] = idx
    return m


def _check_disjoint_cam_front_slots(
    slot_to_basenames: Dict[int, set],
    allow_overlap: bool,
) -> None:
    """Encoder protocol: corrupt_0..corrupt_6 must use disjoint sample sets (no shared basenames)."""
    slots = sorted(slot_to_basenames.keys())
    overlaps: List[Tuple[int, int, int, str]] = []
    for a in range(len(slots)):
        for b in range(a + 1, len(slots)):
            i, j = slots[a], slots[b]
            inter = slot_to_basenames[i] & slot_to_basenames[j]
            if inter:
                overlaps.append((i, j, len(inter), next(iter(inter))))
    if not overlaps:
        return
    if allow_overlap:
        for i, j, n, ex in overlaps:
            print(
                f"WARNING: corrupt_{i} and corrupt_{j} share {n} CAM_FRONT basenames (e.g. {ex!r}).",
                flush=True,
            )
        return
    i, j, n, ex = overlaps[0]
    raise SystemExit(
        f"corrupt_{i} and corrupt_{j} share {n} CAM_FRONT file(s) (e.g. {ex!r}). "
        f"Each corrupt_k must list a different ~2k disjoint samples (fog only uses corrupt_0, "
        f"frost only corrupt_1, …). Re-split your train_encoder_* folders or pass "
        f"--allow-overlapping-slots only if you intend overlaps."
    )


def _iter_cam_front_jpg(corrupt_slot: Path) -> List[Path]:
    cam_front = corrupt_slot / "camera" / "CAM_FRONT"
    if cam_front.is_dir():
        out: List[Path] = []
        for ext in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
            out.extend(cam_front.glob(ext))
        return sorted(out)
    return sorted(
        p
        for p in _iter_image_files(corrupt_slot, recursive=True)
        if "CAM_FRONT" in p.parts
    )


def _partition_files_disjoint(
    files: List[Path],
    n_classes: int,
    n_per_class: int,
    seed: int,
) -> List[List[Path]]:
    """Shuffle then split into n_classes disjoint chunks of n_per_class paths (no overlap)."""
    need = n_classes * n_per_class
    if len(files) != need:
        raise ValueError(
            f"Need exactly {need} images ({n_classes}×{n_per_class}), got {len(files)}"
        )
    files_sorted = sorted(files)
    rng = np.random.default_rng(seed)
    order = rng.permutation(need)
    shuffled = [files_sorted[int(i)] for i in order]
    return [shuffled[i * n_per_class : (i + 1) * n_per_class] for i in range(n_classes)]


def _parse_severity_overrides(pairs: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for raw in pairs:
        if "=" not in raw:
            raise SystemExit(f"Expected name=severity, got: {raw}")
        name, sev_s = raw.split("=", 1)
        name = name.strip()
        sev = int(sev_s.strip())
        if sev not in (1, 2, 3, 4, 5):
            raise SystemExit(f"Severity must be 1..5, got {sev} for {name}")
        resolved = resolve_corruption_names([name])
        out[resolved[0]] = sev
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description="Corrupt 14k encoder-source images with per-corruption severity (7 types)"
    )
    p.add_argument(
        "--input",
        "-i",
        type=Path,
        default=None,
        help="Root folder with corrupt-source images (single pool). Not used with --pre-split-root.",
    )
    p.add_argument(
        "--pre-split-root",
        type=Path,
        default=None,
        help=(
            "Encoder root containing corrupt_0, corrupt_1, … (same count as corruptions). "
            "All images under corrupt_k/ get corruption k only (e.g. train_encoder_24k). "
            "Uses recursive search under each corrupt_k/."
        ),
    )
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Root output folder (corruption_name/severity_S/...)",
    )
    p.add_argument(
        "--corruptions",
        "-c",
        nargs="+",
        default=list(DEFAULT_SEVERITY_BY_CORRUPTION.keys()),
        help="Subset/order of corruptions (default: 7 encoder types)",
    )
    p.add_argument(
        "--severity",
        type=int,
        default=None,
        help="If set, use this severity for all corruptions (overrides defaults and --severity-map)",
    )
    p.add_argument(
        "--severity-map",
        nargs="*",
        default=[],
        metavar="name=severity",
        help="Override defaults, e.g. fog=3 low_illumination=5",
    )
    p.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Find images under subfolders (e.g. corrupt_source/camera/CAM_FRONT/)",
    )
    p.add_argument(
        "--tilt",
        action="store_true",
        help="Apply small in-plane rotation before each imagecorruptions corruption (not for low_illumination).",
    )
    p.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument(
        "--partition-per-class",
        type=int,
        default=None,
        metavar="N",
        help=(
            "If set (e.g. 2000): use exactly len(corruptions)*N source images; shuffle with "
            "--seed; split into disjoint chunks of N; apply corruption i only to chunk i. "
            "No source image is corrupted twice. Default: off (every image gets every corruption)."
        ),
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for --partition-per-class shuffle (default: 42)",
    )
    p.add_argument(
        "--partition-manifest",
        type=Path,
        default=None,
        help="Write CSV mapping each source file to its corruption (default: <output>/partition_manifest.csv when partitioning)",
    )
    p.add_argument(
        "--expect-per-folder",
        type=int,
        default=None,
        metavar="N",
        help=(
            "With --pre-split-root: require N samples per slot. "
            "With --all-cameras: N CAM_FRONT images under corrupt_k/camera/CAM_FRONT. "
            "Without --all-cameras: total image files under corrupt_k/."
        ),
    )
    p.add_argument(
        "--all-cameras",
        action="store_true",
        help=(
            "Expand CAM_FRONT source samples to all 6 camera views via --nuscenes-pkl. "
            "Works with --pre-split-root (slot mode) and --input (single pool mode)."
        ),
    )
    p.add_argument(
        "--nuscenes-pkl",
        type=Path,
        default=None,
        help="nuscenes_infos_train.pkl (required for --all-cameras)",
    )
    p.add_argument(
        "--nuscenes-root",
        type=Path,
        default=None,
        help="nuScenes dataset root (default: infer from PKL paths or use /scratch/Nuscenes)",
    )
    p.add_argument(
        "--allow-overlapping-slots",
        action="store_true",
        help=(
            "Allow the same CAM_FRONT basename to appear in multiple corrupt_* folders "
            "(default: error; disjoint sets are required for correct fog→corrupt_0, frost→corrupt_1, …)."
        ),
    )
    args = p.parse_args()

    output_root = args.output.resolve()

    if args.all_cameras and args.nuscenes_pkl is None:
        sys.exit("--all-cameras requires --nuscenes-pkl")

    if args.pre_split_root is not None and args.partition_per_class is not None:
        sys.exit("Use either --pre-split-root or --partition-per-class, not both.")
    if args.pre_split_root is None and args.input is None:
        sys.exit("Provide --input (single folder) or --pre-split-root (corrupt_0..corrupt_K-1).")

    names = resolve_corruption_names(args.corruptions)
    sev_map = dict(DEFAULT_SEVERITY_BY_CORRUPTION)
    sev_map.update(_parse_severity_overrides(args.severity_map))

    for n in names:
        if n not in sev_map:
            sev_map[n] = 3

    jobs: List[Tuple] = []
    files: List[Path] = []
    use_abs_jobs = False

    if args.pre_split_root is not None:
        input_root = args.pre_split_root.resolve()
        if not input_root.is_dir():
            sys.exit(f"Not a directory: {input_root}")
        manifest_rows: List[dict] = []

        print(
            "Slot → corruption (only images under that folder get this corruption):",
            flush=True,
        )
        for k, cname in enumerate(names):
            sev = args.severity if args.severity is not None else sev_map[cname]
            print(f"  corrupt_{k}/  →  {cname}  (severity {sev})", flush=True)
        print(
            "Order is the list passed to -c (default: fog frost glass_blur impulse_noise motion_blur snow low_illumination).",
            flush=True,
        )

        if args.all_cameras:
            nusc_root = args.nuscenes_root
            if nusc_root is None:
                nusc_root = Path("/scratch/Nuscenes")
            nusc_root = nusc_root.resolve()
            pkl_path = args.nuscenes_pkl.resolve()
            if not pkl_path.is_file():
                sys.exit(f"Missing {pkl_path}")
            with open(pkl_path, "rb") as fp:
                infos = pickle.load(fp)["infos"]
            print(
                f"Building CAM_FRONT basename index ({len(infos)} PKL rows)...",
                flush=True,
            )
            basename_to_idx = _build_cam_front_basename_to_index(infos)
            print(
                f"  {len(basename_to_idx)} unique CAM_FRONT basenames (ready).",
                flush=True,
            )

            slot_front: Dict[int, List[Path]] = {}
            slot_bases: Dict[int, set] = {}
            for k, cname in enumerate(names):
                sub = input_root / f"corrupt_{k}"
                if not sub.is_dir():
                    sys.exit(f"Missing folder for corruption {k} ({cname}): {sub}")
                front_files = _iter_cam_front_jpg(sub)
                if not front_files:
                    sys.exit(f"No CAM_FRONT images under {sub}/camera/CAM_FRONT/")
                if args.expect_per_folder is not None and len(front_files) != args.expect_per_folder:
                    sys.exit(
                        f"corrupt_{k}: expected {args.expect_per_folder} CAM_FRONT images, "
                        f"got {len(front_files)}"
                    )
                slot_front[k] = front_files
                slot_bases[k] = {f.name for f in front_files}

            _check_disjoint_cam_front_slots(slot_bases, args.allow_overlapping_slots)

            for k, cname in enumerate(names):
                front_files = slot_front[k]
                sev = args.severity if args.severity is not None else sev_map[cname]
                if sev not in (1, 2, 3, 4, 5):
                    sys.exit(f"Invalid severity {sev} for {cname}")
                tilt_flag = args.tilt and cname not in ("tilt", "low_illumination")
                for fp in front_files:
                    idx = basename_to_idx.get(fp.name, -1)
                    if idx < 0:
                        sys.exit(
                            f"No nuScenes train sample with CAM_FRONT basename {fp.name!r} "
                            f"in {pkl_path} (needed for --all-cameras)."
                        )
                    inf = infos[idx]
                    token = inf.get("token", "")
                    for cam in NUSCENES_CAMERAS:
                        src = _resolve_nusc_path(inf["cams"][cam]["data_path"], nusc_root)
                        if not src.is_file():
                            sys.exit(f"Missing file for {cam}: {src}")
                        rel_out = Path(f"corrupt_{k}/camera/{cam}/{src.name}")
                        manifest_rows.append(
                            {
                                "corruption": cname,
                                "severity": sev,
                                "relpath_out": str(
                                    Path(cname) / f"severity_{sev}" / rel_out
                                ),
                                "source_slot": f"corrupt_{k}",
                                "camera": cam,
                                "sample_token": token,
                            }
                        )
                        jobs.append(
                            (src, output_root, cname, sev, tilt_flag, rel_out)
                        )
                        files.append(src)
            use_abs_jobs = True
            man_path = output_root / "pre_split_manifest_all_cameras.csv"
            man_path.parent.mkdir(parents=True, exist_ok=True)
            with open(man_path, "w", newline="") as fp:
                w = csv.DictWriter(
                    fp,
                    fieldnames=[
                        "corruption",
                        "severity",
                        "relpath_out",
                        "source_slot",
                        "camera",
                        "sample_token",
                    ],
                )
                w.writeheader()
                w.writerows(manifest_rows)
            print("--all-cameras: corrupt_k → corruption; each CAM_FRONT row expands to 6 views")
            for k, cname in enumerate(names):
                n_k = len(
                    [
                        r
                        for r in manifest_rows
                        if r["source_slot"] == f"corrupt_{k}" and r["camera"] == "CAM_FRONT"
                    ]
                )
                n_out = len(
                    [r for r in manifest_rows if r["source_slot"] == f"corrupt_{k}"]
                )
                print(f"  corrupt_{k} → {cname}: {n_k} samples × 6 cams = {n_out} outputs")
            print(f"Wrote {man_path}")
        else:
            for k, cname in enumerate(names):
                sub = input_root / f"corrupt_{k}"
                if not sub.is_dir():
                    sys.exit(f"Missing folder for corruption {k} ({cname}): {sub}")
                chunk = _iter_image_files(sub, recursive=True)
                if not chunk:
                    sys.exit(f"No images under {sub}")
                if args.expect_per_folder is not None and len(chunk) != args.expect_per_folder:
                    sys.exit(
                        f"corrupt_{k}: expected {args.expect_per_folder} images, got {len(chunk)}"
                    )
                sev = args.severity if args.severity is not None else sev_map[cname]
                if sev not in (1, 2, 3, 4, 5):
                    sys.exit(f"Invalid severity {sev} for {cname}")
                tilt_flag = args.tilt and cname not in ("tilt", "low_illumination")
                for f in chunk:
                    files.append(f)
                    rel = str(f.relative_to(input_root))
                    manifest_rows.append(
                        {
                            "corruption": cname,
                            "severity": sev,
                            "relpath": rel,
                            "source_slot": f"corrupt_{k}",
                        }
                    )
                    jobs.append((f, input_root, output_root, cname, sev, tilt_flag))
            man_path = output_root / "pre_split_manifest.csv"
            man_path.parent.mkdir(parents=True, exist_ok=True)
            with open(man_path, "w", newline="") as fp:
                w = csv.DictWriter(
                    fp,
                    fieldnames=["corruption", "severity", "relpath", "source_slot"],
                )
                w.writeheader()
                w.writerows(manifest_rows)
            print("Pre-split: corrupt_k → corruption order in -c")
            for k, cname in enumerate(names):
                n_k = len(
                    [r for r in manifest_rows if r["source_slot"] == f"corrupt_{k}"]
                )
                print(f"  corrupt_{k} → {cname}: {n_k} images")
            print(f"Wrote {man_path}")
    else:
        input_root = args.input.resolve()
        if not input_root.is_dir():
            sys.exit(f"Not a directory: {input_root}")

        if args.all_cameras:
            nusc_root = args.nuscenes_root
            if nusc_root is None:
                nusc_root = Path("/scratch/Nuscenes")
            nusc_root = nusc_root.resolve()
            pkl_path = args.nuscenes_pkl.resolve()
            if not pkl_path.is_file():
                sys.exit(f"Missing {pkl_path}")
            with open(pkl_path, "rb") as fp:
                infos = pickle.load(fp)["infos"]
            print(
                f"Building CAM_FRONT basename index ({len(infos)} PKL rows)...",
                flush=True,
            )
            basename_to_idx = _build_cam_front_basename_to_index(infos)
            print(
                f"  {len(basename_to_idx)} unique CAM_FRONT basenames (ready).",
                flush=True,
            )

            front_files = _iter_cam_front_jpg(input_root)
            if not front_files:
                sys.exit(
                    f"No CAM_FRONT images found under {input_root}. "
                    f"Expected camera/CAM_FRONT/*.jpg or nested CAM_FRONT paths."
                )

            manifest_rows = []
            for cname in names:
                sev = args.severity if args.severity is not None else sev_map[cname]
                if sev not in (1, 2, 3, 4, 5):
                    sys.exit(f"Invalid severity {sev} for {cname}")
                tilt_flag = args.tilt and cname not in ("tilt", "low_illumination")
                for fp in front_files:
                    idx = basename_to_idx.get(fp.name, -1)
                    if idx < 0:
                        sys.exit(
                            f"No sample with CAM_FRONT basename {fp.name!r} in {pkl_path}."
                        )
                    inf = infos[idx]
                    token = inf.get("token", "")
                    for cam in NUSCENES_CAMERAS:
                        src = _resolve_nusc_path(inf["cams"][cam]["data_path"], nusc_root)
                        if not src.is_file():
                            sys.exit(f"Missing file for {cam}: {src}")
                        rel_out = Path(f"camera/{cam}/{src.name}")
                        manifest_rows.append(
                            {
                                "corruption": cname,
                                "severity": sev,
                                "relpath_out": str(
                                    Path(cname) / f"severity_{sev}" / rel_out
                                ),
                                "camera": cam,
                                "sample_token": token,
                            }
                        )
                        jobs.append((src, output_root, cname, sev, tilt_flag, rel_out))
                        files.append(src)

            use_abs_jobs = True
            man_path = output_root / "single_pool_manifest_all_cameras.csv"
            man_path.parent.mkdir(parents=True, exist_ok=True)
            with open(man_path, "w", newline="") as fp:
                w = csv.DictWriter(
                    fp,
                    fieldnames=[
                        "corruption",
                        "severity",
                        "relpath_out",
                        "camera",
                        "sample_token",
                    ],
                )
                w.writeheader()
                w.writerows(manifest_rows)
            print(
                "Single-pool all-cameras: every source CAM_FRONT sample gets every corruption and all 6 views.",
                flush=True,
            )
            print(f"Wrote {man_path}")
        else:
            files = _iter_image_files(input_root, args.recursive)
            if not files:
                sys.exit(
                    f"No images under {input_root}. If files are under camera/CAM_FRONT/, add --recursive."
                )

            partition_mode = args.partition_per_class is not None
            if partition_mode:
                n_per = args.partition_per_class
                try:
                    chunks = _partition_files_disjoint(files, len(names), n_per, args.seed)
                except ValueError as e:
                    sys.exit(str(e))
                manifest_rows = []
                for i, cname in enumerate(names):
                    sev = args.severity if args.severity is not None else sev_map[cname]
                    if sev not in (1, 2, 3, 4, 5):
                        sys.exit(f"Invalid severity {sev} for {cname}")
                    tilt_flag = args.tilt and cname not in ("tilt", "low_illumination")
                    for f in chunks[i]:
                        rel = str(f.relative_to(input_root))
                        manifest_rows.append(
                            {
                                "corruption": cname,
                                "severity": sev,
                                "relpath": rel,
                            }
                        )
                        jobs.append((f, input_root, output_root, cname, sev, tilt_flag))

                man_path = args.partition_manifest or (output_root / "partition_manifest.csv")
                man_path.parent.mkdir(parents=True, exist_ok=True)
                with open(man_path, "w", newline="") as fp:
                    w = csv.DictWriter(fp, fieldnames=["corruption", "severity", "relpath"])
                    w.writeheader()
                    w.writerows(manifest_rows)
                print(f"Partition: {n_per} images × {len(names)} types = {len(files)} sources (disjoint).")
                print(f"Wrote {man_path}")
            else:
                for cname in names:
                    sev = args.severity if args.severity is not None else sev_map[cname]
                    if sev not in (1, 2, 3, 4, 5):
                        sys.exit(f"Invalid severity {sev} for {cname}")
                    tilt_flag = args.tilt and cname not in ("tilt", "low_illumination")
                    for f in files:
                        jobs.append((f, input_root, output_root, cname, sev, tilt_flag))

    if use_abs_jobs:
        print(f"Total output images (jobs): {len(jobs)}")
    else:
        print(f"Images: {len(files)}  Corruptions: {len(names)}  Jobs: {len(jobs)}")
    for cname in names:
        sev = args.severity if args.severity is not None else sev_map[cname]
        print(f"  {cname}: severity {sev}")

    worker = _process_one_job_abs if use_abs_jobs else _process_one_job
    # Larger chunksize for many small jobs reduces IPC overhead (esp. --all-cameras).
    chk = 8 if use_abs_jobs else 2

    errors: List[str] = []
    with Pool(args.j) as pool:
        for path_s, ok, err in tqdm(
            pool.imap_unordered(worker, jobs, chunksize=chk),
            total=len(jobs),
            desc="corrupt",
        ):
            if not ok:
                errors.append(f"{path_s}: {err}")

    print(f"Done. Outputs under {output_root}/<corruption>/severity_<S>/...")
    if errors:
        print(f"{len(errors)} failures (showing up to 15):")
        for line in errors[:15]:
            print(line)
        sys.exit(1)


if __name__ == "__main__":
    main()
