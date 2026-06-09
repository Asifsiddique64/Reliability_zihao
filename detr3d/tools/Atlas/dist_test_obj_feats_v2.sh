#!/usr/bin/env bash
# Distributed wrapper around tools/Atlas/test_obj_feats_v2.py.
#
# Same interface as tools/dist_test.sh, but runs inference with the
# feature-aligned model (Detr3D_V2 / Detr3DHeadV2 / NMSFreeCoderV2) so the saved
# results pkl contains object-level features lined up 1:1 with each detection.
#
# Usage:
#   bash tools/Atlas/dist_test_obj_feats_v2.sh CONFIG CHECKPOINT GPUS [extra args...]
#
# Example (custom data dir + custom ann pkl, 2 GPUs):
#   bash tools/Atlas/dist_test_obj_feats_v2.sh \
#       projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \
#       pretrained/detr3d_vovnet.pth 2 \
#       --out tools/Atlas/Results/results_detr3d_vovnet_feat.pkl \
#       --cfg-options data_root=/scratch/Nuscenes \
#         data.test.data_root=/scratch/Nuscenes \
#         data.test.ann_file=/scratch/Nuscenes/nuscenes_infos_10k.pkl \
#         data.samples_per_gpu=1 data.workers_per_gpu=8

CONFIG=$1
CHECKPOINT=$2
GPUS=$3
PORT=${PORT:-29500}

# tools/Atlas/dist_test_obj_feats_v2.sh -> repo root is two levels up.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PYTHONPATH="$REPO_ROOT":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    "$SCRIPT_DIR/test_obj_feats_v2.py" $CONFIG $CHECKPOINT --launcher pytorch ${@:4}
