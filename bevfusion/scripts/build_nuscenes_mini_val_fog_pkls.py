#!/usr/bin/env python3
"""Build nuscenes_infos_val_fog_sev{k}.pkl by rewriting LiDAR paths to fog-augmented trees.

Expects directory layout under data/nuscenes_mini/:
  samples/LIDAR_TOP_fog_sev{k}/*.bin
  sweeps/LIDAR_TOP_fog_sev{k}/*.bin
mirroring filenames under samples/LIDAR_TOP and sweeps/LIDAR_TOP.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path


def rewrite_info(info: dict, k: int) -> dict:
    suf = f"_fog_sev{k}"

    def _rp(p: str) -> str:
        if "/samples/LIDAR_TOP/" in p:
            return p.replace("/samples/LIDAR_TOP/", f"/samples/LIDAR_TOP{suf}/")
        if "/sweeps/LIDAR_TOP/" in p:
            return p.replace("/sweeps/LIDAR_TOP/", f"/sweeps/LIDAR_TOP{suf}/")
        raise ValueError(f"Unexpected lidar path (no LIDAR_TOP segment): {p}")

    out = dict(info)
    out["lidar_path"] = _rp(info["lidar_path"])
    sweeps = info.get("sweeps") or []
    new_sw = []
    for sw in sweeps:
        s = dict(sw)
        s["data_path"] = _rp(sw["data_path"])
        new_sw.append(s)
    out["sweeps"] = new_sw
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mini-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "nuscenes_mini",
        help="Path to nuscenes_mini (contains nuscenes_infos_val.pkl)",
    )
    ap.add_argument(
        "--severities",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Severity indices (output files val_fog_sev{k}.pkl)",
    )
    args = ap.parse_args()
    mini = args.mini_root.resolve()
    src_pkl = mini / "nuscenes_infos_val.pkl"
    with open(src_pkl, "rb") as f:
        data = pickle.load(f)

    for k in args.severities:
        infos = [rewrite_info(info, k) for info in data["infos"]]
        out = {"infos": infos, "metadata": data.get("metadata", {})}
        dst = mini / f"nuscenes_infos_val_fog_sev{k}.pkl"
        with open(dst, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Wrote {dst} ({len(infos)} frames)")


if __name__ == "__main__":
    main()
