# Checkpoint size and non-zero parameter comparison

From terminal output (compare_checkpoint_sizes.py).

| Checkpoint | File size | Total params | Non-zero params | Sparsity |
|------------|-----------|--------------|-----------------|----------|
| L2 pruning 0.3 (`l2_pruning_0.3.pth`) | 156.13 MB | 39,597,944 | 27,718,613 | 30.0% |
| L2 pruning 0.5 (`l2_pruning_0.5.pth`) | 156.13 MB | 39,597,944 | 19,798,972 | 50.0% |

**Notes:**
- Same file size (156.13 MB) for both: unstructured pruning only zeros weights; tensors are still stored in full.
- Total params (weight elements) are identical; only the number of non-zero elements changes with pruning amount.
