#!/usr/bin/env bash
# Fog-augment only LiDAR bins referenced by nuscenes_infos_val.pkl (keyframes + sweeps),
# using LiDAR_fog_sim foggify_bin_folder.py. Writes parallel trees:
#   data/nuscenes_mini/samples/LIDAR_TOP_fog_sev{k}/
#   data/nuscenes_mini/sweeps/LIDAR_TOP_fog_sev{k}/
#
# Requires: conda env foggy_lidar (or set CONDA_ENV) with LiDAR_fog_sim deps.
# Severity table: scripts/mini_fog_severity_ladder.yaml (alpha, noise per tier).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEV_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MINI="${BEV_ROOT}/data/nuscenes_mini"
FOG_REPO="${FOG_REPO:-/home/asif64/CORRUPTION/LiDAR_fog_sim}"
CONDA_ENV="${CONDA_ENV:-foggy_lidar}"
LADDER="${SCRIPT_DIR}/mini_fog_severity_ladder.yaml"

if [[ ! -d "$FOG_REPO" ]]; then
  echo "Set FOG_REPO to LiDAR_fog_sim clone (has foggify_bin_folder.py)." >&2
  exit 1
fi

STAGE="$(mktemp -d /tmp/nuscenes_mini_val_lidar_fog_stage.XXXXXX)"
cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT

python3 << PY
import pickle, os, sys
from pathlib import Path

bev = Path("${BEV_ROOT}")
mini = Path("${MINI}")
stage = Path("${STAGE}")
val = pickle.load(open(mini / "nuscenes_infos_val.pkl", "rb"))
paths = set()
for info in val["infos"]:
    for lp in [info["lidar_path"]] + [s["data_path"] for s in (info.get("sweeps") or [])]:
        if lp.startswith("./"):
            lp = lp[2:]
        paths.add(bev / lp)

samples = sorted(p for p in paths if f"{os.sep}samples{os.sep}LIDAR_TOP{os.sep}" in str(p))
sweeps = sorted(p for p in paths if f"{os.sep}sweeps{os.sep}LIDAR_TOP{os.sep}" in str(p))
assert len(paths) == len(samples) + len(sweeps), (len(paths), len(samples), len(sweeps))

sd = stage / "samples" / "LIDAR_TOP"
wd = stage / "sweeps" / "LIDAR_TOP"
sd.mkdir(parents=True, exist_ok=True)
wd.mkdir(parents=True, exist_ok=True)
for p in samples:
    os.symlink(p.resolve(), sd / p.name)
for p in sweeps:
    os.symlink(p.resolve(), wd / p.name)
print(f"Staged {len(samples)} keyframe bins + {len(sweeps)} sweep bins under {stage}")
PY

# Parse ladder (minimal yaml — no pyyaml required if we use grep/sed; use python)
while read -r K ALPHA NOISE; do
  [[ -z "${K:-}" ]] && continue
  OUT_S="${MINI}/samples/LIDAR_TOP_fog_sev${K}"
  OUT_W="${MINI}/sweeps/LIDAR_TOP_fog_sev${K}"
  mkdir -p "$OUT_S" "$OUT_W"
  echo "=== Fog sev${K} alpha=${ALPHA} noise=${NOISE} ==="
  conda run -n "${CONDA_ENV}" python "${FOG_REPO}/foggify_bin_folder.py" \
    --input "${STAGE}/samples/LIDAR_TOP" --output "$OUT_S" \
    --alpha "$ALPHA" --noise "$NOISE" --n-features 5 --overwrite
  conda run -n "${CONDA_ENV}" python "${FOG_REPO}/foggify_bin_folder.py" \
    --input "${STAGE}/sweeps/LIDAR_TOP" --output "$OUT_W" \
    --alpha "$ALPHA" --noise "$NOISE" --n-features 5 --overwrite
done < <(python3 - "$LADDER" << 'PY'
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text()
ids = [int(x) for x in re.findall(r"(?m)^\s*-\s*id:\s*(\d+)\s*$", text)]
alphas = [float(x) for x in re.findall(r"(?m)^\s*alpha:\s*([0-9.]+)\s*$", text)]
noises = [int(x) for x in re.findall(r"(?m)^\s*noise:\s*(\d+)\s*$", text)]
if len(ids) != len(alphas) or len(ids) != len(noises):
    sys.exit(f"ladder yaml: mismatched counts id={len(ids)} alpha={len(alphas)} noise={len(noises)}")
for i, a, n in zip(ids, alphas, noises):
    print(i, a, n)
PY
)

python3 "${SCRIPT_DIR}/build_nuscenes_mini_val_fog_pkls.py" --mini-root "$MINI"
echo "Done. Val fog pkls: ${MINI}/nuscenes_infos_val_fog_sev{1,2,3}.pkl"
