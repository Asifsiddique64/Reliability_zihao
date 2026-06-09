# Getting 25% and 50% overall reduction with structured pruning

## Recommendation: use **camera-only** pruning

For **25%** and **50%** overall parameter reduction that **work with the normal test pipeline**, use **camera-only** pruning:

- **Script:** `prune_structured_camera_only.py`
- **Notebook (same idea):** `structured.ipynb` with ratios tuned for 25% / 50% total

Camera backbone is ~67% of the model. We prune only its internal channels and **keep the last Conv2d unpruned** so the multi-scale output shapes (192, 384, 768) stay the same. The rest of the model (neck, decoder, head) then sees the same interface and evaluation works.

### Run camera-only pruning (25% and 50% targets)

From repo root:

```bash
python tools/compression/pruning/structured/prune_structured_camera_only.py \
  configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
  pretrained/bevfusion-det.pth \
  --out-dir pretrained \
  --global-targets 0.25 0.50
```

Outputs (in `--out-dir`):

- `tp_cam_only_25pct_full_model.pt` / `tp_cam_only_25pct_state_dict.pth`
- `tp_cam_only_50pct_full_model.pt` / `tp_cam_only_50pct_state_dict.pth`

Use the **.pt** full model with your test/eval pipeline (e.g. `eval_pruned.py` or a test script that loads the full model from `.pt`).

---

## Why **decoder + head** pruning breaks evaluation

The scripts/notebooks that prune **camera + decoder + head’s first conv** (`prune_structured.py`, `structured_full.ipynb`, `structured_full_updated.ipynb`) produce models that fail at evaluation. Reason:

1. They prune a chain: **decoder backbone → neck → head’s `shared_conv`**.
2. Pruning reduces the **output channels** of `shared_conv` (e.g. from 128 to ~50).
3. The rest of the TransFusion head is fixed: **heatmap_head**, **decoder** layers, and **prediction_heads** all assume **hidden_channel = 128**. So when `shared_conv` outputs fewer channels, the next layers get the wrong size and the forward pass / evaluation breaks.

So:

- **Camera-only** (last conv of backbone fixed) → interface unchanged → **evaluation works**.
- **Camera + decoder + head_conv** → head’s internal channel size changes → **evaluation breaks**.

To get 25% and 50% overall reduction in a way that still evaluates correctly, use **camera-only** pruning (e.g. `prune_structured_camera_only.py`) and **do not** use the full (camera+decoder) pruning for evaluation until the head is adapted to variable channel counts.

---

## What about pruning other parts (LiDAR encoder, fuser, etc.)?

### LiDAR encoder

The LiDAR backbone in BEVFusion is a **sparse 3D encoder** (e.g. `SparseEncoder` in `mmdet3d/models/backbones/sparse_encoder.py`). It uses **spconv** (SparseConv3d, SubMConv3d, SparseConvTensor), not standard `nn.Conv2d` / dense tensors.

- **torch-pruning** (and most channel-pruning tools) is built for **dense** modules: they trace a forward pass with dense example tensors and prune `nn.Conv2d` / `nn.Linear` by channel. Sparse convs use different types and execution paths, so they are not supported out of the box.
- To prune the LiDAR encoder you would need either:
  - A **sparse-aware** pruning method (e.g. channel pruning for spconv with custom dependency graph and importance), or
  - A library that supports spconv, or
  - Converting sparse → dense for pruning then back (often impractical).

So we **do not** prune the LiDAR encoder in the current scripts.

### Decoder, neck, fuser, head

- **Decoder backbone + neck + head’s first conv**: Pruning this chain changes the **channel size** going into the rest of the TransFusion head. The head (heatmap_head, decoder layers, prediction_heads) is fixed to **hidden_channel=128**. Changing that breaks the forward pass, so we don’t prune this chain without head changes.
- **Fuser** (ConvFuser): One `nn.Conv2d` that maps concatenated camera+Lidar BEV features to 256 channels. It’s dense and small; pruning it would change the decoder’s input size and again require consistent changes downstream.
- **Camera neck**: In principle the camera neck could be pruned with the same “keep last layer / output shape fixed” idea as the camera backbone, for a bit of extra reduction. It’s not in the current camera-only script; adding it would mean more bookkeeping (e.g. which layers to ignore) and a smaller gain than the backbone.

### Summary of what we prune today

| Component           | Pruned? | Reason |
|--------------------|--------|--------|
| Camera backbone    | Yes    | Dense (Swin); we keep last conv so interface unchanged. |
| Camera neck        | No     | Could be added with “output fixed”; not in current script. |
| LiDAR encoder      | No     | Sparse (spconv); torch-pruning doesn’t support it. |
| Fuser              | No     | Single conv; changing it changes decoder input. |
| Decoder + head_conv| No     | Changing channels breaks head (fixed 128-d). |

So **only the camera backbone** is pruned in the working pipeline. To get more reduction without changing the head or adding sparse support, the next step would be **camera neck** pruning with fixed output channels (and possibly a separate effort for sparse LiDAR pruning).
