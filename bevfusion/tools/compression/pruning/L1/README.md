# L1 Unstructured Pruning

Post-training L1 magnitude pruning for BEVFusion checkpoints. Prunes the smallest-weight values (by absolute value) in convolutional and linear layers.

## Overview

**L1 pruning** zeros out weights with the smallest L1 (absolute) magnitude. The idea: small weights contribute less to the output, so setting them to zero reduces compute with minimal accuracy loss.

This implementation works on the checkpoint file itself, without loading the full model or config. It iterates over all `.weight` tensors in the state dict and prunes a chosen fraction of elements per tensor.

---

## Code Flow

```
main()
  │
  ├─► Load checkpoint (torch.load)
  ├─► get_state_dict(checkpoint)  → extract weight tensors
  ├─► l1_prune_state_dict(state_dict, amount)
  │     │
  │     └─► For each .weight tensor:
  │           • Find threshold so that `amount` fraction of elements are below it
  │           • Zero out elements with |weight| ≤ threshold
  │
  ├─► Write updated checkpoint to disk
  └─► Print sparsity stats
```

---

## Key Functions

### `get_state_dict(checkpoint)`

**Purpose:** Get the model weights from the checkpoint.

**Logic:**
- If checkpoint has a `"state_dict"` key (MMCV / PyTorch Lightning style), return that.
- Otherwise treat the checkpoint itself as the state dict (raw `state_dict` format).

**Returns:** Dict mapping parameter names to tensors.

---

### `l1_prune_state_dict(state_dict, amount)`

**Purpose:** Prune each weight tensor in place by L1 magnitude.

**Per-tensor algorithm:**

1. **Filter:** Only process keys ending in `.weight` and with ≥ 2 dimensions (skip biases and scalars).

2. **Flatten & sort:**  
   `param_flat = param.data.abs().flatten()`  
   Flatten absolute values for threshold computation.

3. **Compute threshold:**
   ```python
   k = max(1, int(numel * amount))
   threshold = torch.kthvalue(param_flat, k).values.item()
   ```
   - `k` = number of elements to prune.
   - `torch.kthvalue` gives the k-th smallest value.
   - Elements with `|weight| ≤ threshold` will be pruned.

4. **Apply mask:**  
   `mask = param.data.abs() > threshold`  
   `param.data.mul_(mask.float())`  
   Keep only weights above the threshold; others are zeroed.

5. **Stats:** Count how many elements were pruned and total params.

**Returns:** `(pruned_count, total_params)` for reporting sparsity.

---

## Example

```python
# For a 1M-element weight tensor and amount=0.2:
# k = 200,000
# threshold = 200,000-th smallest |weight|
# ~200,000 smallest weights → 0
# ~800,000 weights kept
```

---

## Command-Line Usage

```bash
python tools/compression/pruning/L1/prune_checkpoint.py <checkpoint.pth> [options]
```

| Argument     | Description                                  | Default                          |
|-------------|-----------------------------------------------|----------------------------------|
| `checkpoint`| Input checkpoint path                         | (required)                       |
| `--amount`  | Fraction of weights to prune per tensor (0–1) | 0.2                              |
| `--out` / `-o` | Output path for pruned checkpoint          | `<checkpoint>_pruned_<amount>pct.pth` |

**Examples:**

```bash
# Prune 30% of weights
python tools/compression/pruning/L1/prune_checkpoint.py model.pth --amount 0.3 -o model_pruned.pth

# Prune 10%, use default output name
python tools/compression/pruning/L1/prune_checkpoint.py runs/epoch_20.pth --amount 0.1
# → saves runs/epoch_20_pruned_10pct.pth
```

---

## Fine-tuning the pruned model

After pruning, fine-tune with **load_from** pointing to the pruned checkpoint (do **not** use `resume_from`):

1. **Re-apply masks**  
   The trainer detects `meta['l1_prune_masks']` in the checkpoint and registers `ApplyPruningMasksHook`. This hook runs after every optimizer step and zeros out pruned weights again, so the sparse structure is preserved. Without it, pruned (zero) weights get updated and accuracy usually **gets worse** instead of better.

2. **Use a smaller learning rate**  
   Use about 1/5–1/10 of your pretrain LR (e.g. if pretrain used `2e-4`, use `4e-5` or `2e-5` for fine-tuning). This avoids destabilizing the remaining weights.

3. **Do not resume optimizer state**  
   Use `load_from: path/to/pruned.pth` only. Do not use `resume_from`, so the optimizer starts fresh (no old momentum from the pre-pruned model).

Example config snippet:

```yaml
load_from: path/to/checkpoint_pruned_30pct.pth
# resume_from: null   # leave unset
optimizer:
  lr: 4.0e-5          # e.g. 1/5 of pretrain LR
```

---

## Notes

- **Unstructured pruning:** Individual weights are pruned, not whole filters/channels. This does not reduce model size or improve inference speed directly; it mainly creates sparsity (zeros) that may be used by sparse runtimes or further quantization.

- **Per-tensor pruning:** Each weight tensor is pruned independently. A global `amount` of 0.2 means about 20% of elements pruned in each layer, not necessarily 20% of the total model.

- **In-place modification:** The state dict is modified in place; the original checkpoint file is not changed.
