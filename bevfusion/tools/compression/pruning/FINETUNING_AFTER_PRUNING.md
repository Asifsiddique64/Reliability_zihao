# Fine-Tuning After Pruning — Why It Often Fails and What to Do

If you prune a BEVFusion checkpoint (L1/L2) and then fine-tune with `tools/train.py --load_from pruned.pth`, accuracy may not improve and can drop below the pruned model. Below are the main reasons and concrete fixes.

---

## 1. **Learning rate is too high (most common)**

After pruning, only **non-zero weights** are effectively updated (pruned weights stay 0 because their gradients are usually 0). The same LR used for full training (e.g. `1e-4` or `2e-4`) is far too large for this smaller set of weights and quickly degrades the solution.

**Fix:**

- Use a **much smaller LR** for fine-tuning, e.g. **`1e-5`** to **`5e-5`** (one order of magnitude lower than training-from-scratch).
- Override in the command line, e.g.:
  ```bash
  torchpack dist-run -np 8 python tools/train.py configs/.../convfuser.yaml \
    --load_from path/to/pruned_20pct.pth \
    --optimizer.lr 2.0e-5
  ```
- Prefer a **short**, gentle schedule (e.g. constant or 1-cycle) rather than the default CosineAnnealing that may start too high.

---

## 2. **Checkpoint not actually loading (DDP key mismatch)** — fixed in codebase

Training uses **DistributedDataParallel**. The model’s state dict keys look like `module.encoders.camera....` while a checkpoint saved from `test.py` or a single-GPU script has keys like `encoders.camera....`. If the loader does not handle this, **nothing gets loaded** and you train from `init_weights()`. You may see "unexpected key in source state_dict: fuser.0.weight" — that indicates this mismatch.

**Fix applied in codebase:** `mmdet3d/apis/train.py` now uses `revise_keys=[(r'^', 'module.')]` when loading with `load_from`, so checkpoint keys (e.g. `fuser.0.weight`) get the `module.` prefix and match the DDP model. If you saw "unexpected key in source state_dict: fuser.0.weight", this fix resolves it.

**Verify:** Run evaluation at epoch 0 and compare to `tools/test.py ... pruned.pth`; if they match, the checkpoint is loading.

---

## 3. **Training the whole network disturbs the pruned solution**

Updating the entire pruned model with even a moderate LR can destroy the remaining useful weights. The representation is already capacity-limited; full-network fine-tuning is brittle.

**Fix:**

- **Freeze encoders** (camera + lidar) and only train the **decoder + detection head** for a few epochs (e.g. 5–10).
- In config, set `requires_grad: false` for the encoder parameters you want to freeze, or use a custom script to set `param.requires_grad = False` for those modules before building the optimizer.

---

## 4. **Too many epochs or wrong schedule**

- Fine-tuning for **20 epochs** (same as full training) with a small LR may overfit or drift.
- Default **CosineAnnealing** (or cyclic) can start at a relatively high LR and damage the pruned weights in the first epochs.

**Fix:**

- Use **fewer epochs** (e.g. **5–10**) and a **small max LR** (e.g. `2e-5`).
- Prefer **constant LR** or **linear warmup + constant** for fine-tuning.

---

## 5. **Weight decay**

Default `weight_decay: 0.01` (AdamW) pushes weights toward zero. For a pruned model, that can further shrink the few remaining non-zero weights and hurt performance.

**Fix:**

- Reduce weight decay for fine-tuning, e.g. `--optimizer.weight_decay 0.001` or `0.0001`.

---

## 6. **Why pruned weights stay zero**

With **unstructured** L1/L2 pruning you set many weights to **exactly 0**. During backprop:

- Gradient for a weight is (upstream_grad × input_activation).
- For 0 weights after ReLU, the corresponding activations are often 0, so the gradient is 0 and the weight **never moves away from 0**.

So you are only updating the **unpruned** weights. Fine-tuning must be tuned for this smaller set of parameters (smaller LR, fewer epochs, optionally freeze encoders).

---

## Suggested fine-tuning recipe (starting point)

1. **Verify load:** Eval the model at epoch 0; it should match `tools/test.py pruned.pth` on the same config.
2. **LR:** `2e-5` or `5e-5` (override `--optimizer.lr`).
3. **Epochs:** 5–10 (override `--max_epochs`).
4. **Schedule:** Constant or short warmup + constant (avoid aggressive cosine/cyclic at the start).
5. **Weight decay:** `0.001` or less.
6. **Freeze encoders** and only train decoder + head if full-model fine-tuning still fails.

Example override line (adjust paths and config):

```bash
torchpack dist-run -np 8 python tools/train.py \
  configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
  --load_from path/to/checkpoint_pruned_20pct.pth \
  --optimizer.lr 2.0e-5 \
  --optimizer.weight_decay 0.001 \
  --max_epochs 8
```

Then compare validation mAP/NDS after 1 epoch (should match pruned) and after 5–8 epochs (should be ≥ pruned if load and LR are correct).
