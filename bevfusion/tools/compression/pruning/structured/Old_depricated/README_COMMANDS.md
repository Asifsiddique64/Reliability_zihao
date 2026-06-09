# Structured pruning + training from random init

Commands for: **random init → structured pruning → training**.

Config used below:
```text
CONFIG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml
```

---

## 1. Random init (if not done yet)

```bash
cd /workspace/home/asif64/BEVFUSION/bevfusion

python tools/random_initialization.py $CONFIG --out pretrained/bevfusion-random.pt
```

Creates:
- `pretrained/bevfusion-random.pt` (full model)
- `pretrained/bevfusion-random_state_dict.pth` (state_dict for test/load_checkpoint)

---

## 2. Structured pruning (camera + decoder, ~25% and ~50% smaller)

**Option A – Notebook (default uses random init)**

1. Open `tools/compression/pruning/structured/structured_full.ipynb`.
2. In the first code cell, `CKPT_PATH` is set to `pretrained/bevfusion-random_state_dict.pth` (for pruning from random init). To prune from pretrained instead, set it to `pretrained/bevfusion-det.pth`.
3. Run All cells.

**Option B – From repo root**

```bash
cd /workspace/home/asif64/BEVFUSION/bevfusion
jupyter nbconvert --to notebook --execute tools/compression/pruning/structured/structured_full.ipynb \
  --ExecutePreprocessor.timeout=600 \
  --output structured_full_executed.ipynb
```

Outputs in `pretrained/`:
- `tp_global_25pct_full_model.pt`  (for training)
- `tp_global_50pct_full_model.pt`  (for training)
- `tp_global_25pct_state_dict.pth`
- `tp_global_50pct_state_dict.pth`

**Why does `tp_cam_*.pth` work with test.py but `tp_global_*_state_dict.pth` gives no detections?**  
`structured.ipynb` (tp_cam) prunes **only the camera backbone**; the decoder and the rest of the model are unchanged. So when test.py builds the unpruned model and loads the .pth, only the camera backbone has shape mismatches (internal layers); the decoder, head, and fuser load correctly, so you still get detections.  
`structured_full.ipynb` (tp_global) prunes **camera and decoder**. So when you load that .pth into the unpruned model, both camera and decoder internals have shape mismatches and are skipped; too much of the model is missing, so you get no detections. So it’s not a bug in pruning—tp_global’s .pth is not compatible with loading into the unpruned model. For tp_global, use the **.pt** full model for inference (e.g. load it in a small script that runs evaluation, or use it for training with finetune_structured.py).

---

## 3. Training the pruned model

**25% pruned (8 GPUs, full data):**

```bash
torchpack dist-run -np 8 python tools/compression/pruning/structured/finetune_structured.py \
  configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
  pretrained/tp_global_25pct_full_model.pt \
  --optimizer.lr 2.0e-5 \
  --max_epochs 20
```

**50% pruned:**

```bash
torchpack dist-run -np 8 python tools/compression/pruning/structured/finetune_structured.py \
  configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
  pretrained/tp_global_50pct_full_model.pt \
  --optimizer.lr 2.0e-5 \
  --max_epochs 20
```

**Useful options**

- Fewer GPUs, e.g. 2: use `-np 2`.
- Faster val: add `--val-mini` (NuScenes mini for validation only).
- Less training data: e.g. `--train-data-fraction 0.25` (1/4 of train).
- Freeze camera: `--freeze-camera` (only train decoder + heads).
- Reduce batch size if OOM: `--samples-per-gpu 2` (or 4).

Example (2 GPUs, mini val, 1/4 data, 8 epochs):

```bash
torchpack dist-run -np 2 python tools/compression/pruning/structured/finetune_structured.py \
  configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
  pretrained/tp_global_25pct_full_model.pt \
  --optimizer.lr 2.0e-5 \
  --max_epochs 8 \
  --val-mini \
  --train-data-fraction 0.25
```

Checkpoints and logs go to `runs/run-<id>/` (e.g. `latest.pth`, `epoch_*.pth`).
