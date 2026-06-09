# L2 Unstructured Pruning

Post-training L2 (squared magnitude) pruning for BEVFusion checkpoints. Prunes weights with the smallest L2 norm (w²).

## Overview

**L2 pruning** ranks weights by squared value (w²) and zeros out the smallest. For unstructured element-wise pruning, this yields the same pruning mask as L1—both prioritize the smallest |w|. The L2 variant is provided for API consistency and alternative formulations (e.g. future structured L2 by filter norm).

## Difference from L1

| Metric    | L1              | L2            |
|----------|------------------|---------------|
| Magnitude| \|w\|            | w²            |
| Ranking  | Smallest \|w\| first | Smallest w² first |
| Result   | Same mask as L2 | Same mask as L1 |

For element-wise pruning, L1 and L2 produce identical sparsity patterns.

## Usage

```bash
python tools/compression/pruning/L2/prune_checkpoint.py <checkpoint.pth> [--amount 0.2] [-o output.pth]
```

| Argument | Description | Default |
|----------|-------------|---------|
| `checkpoint` | Input checkpoint path | (required) |
| `--amount` | Fraction to prune (0–1) | 0.2 |
| `--out` / `-o` | Output path | `<checkpoint>_pruned_l2_<amount>pct.pth` |

**Example:**

```bash
python tools/compression/pruning/L2/prune_checkpoint.py model.pth --amount 0.3 -o model_l2_pruned.pth
```
