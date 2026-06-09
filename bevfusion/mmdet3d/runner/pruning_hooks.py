from typing import Dict, Optional, Tuple

import torch
from mmcv.parallel import is_module_wrapper
from mmcv.runner import HOOKS, Hook


def l1_prune_state_dict_inplace(
    state_dict: dict, amount: float
) -> Tuple[int, int]:
    """In-place L1 pruning on a state_dict (Conv/Linear .weight, dim>=2).

    This mirrors tools/compression/pruning/L1/prune_checkpoint.py to ensure
    identical pruning behaviour, but operates directly on an in-memory
    state_dict instead of a checkpoint file.

    Args:
        state_dict: state_dict to prune (modified in place).
        amount: fraction (0–1) of elements to prune per eligible tensor.

    Returns:
        (pruned_count, total_params)
    """
    pruned_count = 0
    total_params = 0

    for key, param in state_dict.items():
        if not key.endswith(".weight"):
            continue
        if param.dim() < 2:
            continue

        param_flat = param.data.abs().flatten()
        numel = param_flat.numel()
        if numel == 0:
            continue

        total_params += numel
        k = max(1, int(numel * amount))
        threshold = torch.kthvalue(param_flat, k).values.item()
        mask = param.data.abs() > threshold
        param.data.mul_(mask.float())
        pruned_count += (numel - mask.sum().item())

    return pruned_count, total_params


@HOOKS.register_module()
class L1PruningHook(Hook):
    """Epoch-wise L1 pruning during training (pruning-aware training).

    At the end of selected epochs, this hook:
      - computes a target sparsity (amount) from a schedule
      - applies L1 pruning with that amount to the current model state_dict

    The pruning is monotonic: once a weight is zeroed, it tends to stay zero.

    Args:
        begin_epoch: First epoch index (0-based) at which pruning is applied.
        end_epoch: Last epoch index (inclusive) for pruning. If None, use a
            constant sparsity from begin_epoch onward.
        target_sparsity: Final per-tensor sparsity (0–1). For a linear
            schedule, sparsity increases from 0 to target_sparsity between
            [begin_epoch, end_epoch].
        interval: Apply pruning every `interval` epochs within the window.
        verbose: Whether to log pruning statistics each time.
    """

    def __init__(
        self,
        begin_epoch: int = 0,
        end_epoch: Optional[int] = None,
        target_sparsity: float = 0.3,
        interval: int = 1,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        self.begin_epoch = begin_epoch
        self.end_epoch = end_epoch
        self.target_sparsity = float(target_sparsity)
        self.interval = int(interval)
        self.verbose = verbose

    def _current_amount(self, epoch: int) -> float:
        """Compute current prune amount for this epoch."""
        if self.end_epoch is None or self.end_epoch <= self.begin_epoch:
            # Constant sparsity from begin_epoch onward.
            return self.target_sparsity

        # Linear ramp from 0 → target_sparsity over [begin_epoch, end_epoch].
        total_span = max(1, self.end_epoch - self.begin_epoch + 1)
        progress = (epoch - self.begin_epoch + 1) / total_span
        progress = max(0.0, min(1.0, progress))
        return self.target_sparsity * progress

    def after_train_epoch(self, runner) -> None:  # type: ignore[override]
        epoch = runner.epoch

        if epoch < self.begin_epoch:
            return
        if self.end_epoch is not None and epoch > self.end_epoch:
            return
        if self.interval > 1 and (epoch - self.begin_epoch) % self.interval != 0:
            return

        amount = self._current_amount(epoch)
        if amount <= 0.0:
            return

        model = runner.model
        if is_module_wrapper(model):
            model = model.module

        state_dict = model.state_dict()
        pruned, total = l1_prune_state_dict_inplace(state_dict, amount=amount)
        model.load_state_dict(state_dict)

        if self.verbose and total > 0:
            sparsity = 100.0 * pruned / total
            msg = (
                f"[L1PruningHook] epoch={epoch}, amount={amount:.3f}: "
                f"pruned {pruned:,} / {total:,} weights "
                f"({sparsity:.1f}% sparsity)."
            )
            if hasattr(runner, "logger"):
                runner.logger.info(msg)
            else:
                print(msg)


def _get_masks_from_checkpoint(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """Load checkpoint and return meta['l1_prune_masks'] or empty dict."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        return {}
    meta = ckpt.get("meta", {})
    return meta.get("l1_prune_masks", {})


def _apply_masks_to_model(model: torch.nn.Module, masks: Dict[str, torch.Tensor]) -> None:
    """Re-apply pruning masks so pruned weights stay zero. Handles DDP 'module.' prefix."""
    if not masks:
        return
    model_core = model.module if is_module_wrapper(model) else model
    state_dict = model_core.state_dict()
    for param_key, param in state_dict.items():
        if not param_key.endswith(".weight") or param.dim() < 2:
            continue
        # Check both "module.xxx" and "xxx" for compatibility with DDP.
        mask_key = param_key
        if mask_key not in masks and param_key.startswith("module."):
            mask_key = param_key.replace("module.", "", 1)
        if mask_key not in masks:
            continue
        mask = masks[mask_key]
        if mask.shape != param.shape:
            continue
        mask = mask.to(device=param.device, dtype=param.dtype)
        param.mul_(mask)


@HOOKS.register_module()
class ApplyPruningMasksHook(Hook):
    """Re-apply L1 pruning masks after every optimizer step when fine-tuning a pruned checkpoint.

    Keeps pruned weights at zero so the sparse structure is preserved. Without this hook,
    the optimizer would update pruned (zero) weights and accuracy typically degrades.

    Args:
        checkpoint_path: Path to the pruned checkpoint that contains meta['l1_prune_masks'].
    """

    def __init__(self, checkpoint_path: str) -> None:
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self._masks: Optional[Dict[str, torch.Tensor]] = None
        self._logged_once = False

    def _get_masks(self) -> Dict[str, torch.Tensor]:
        if self._masks is None:
            self._masks = _get_masks_from_checkpoint(self.checkpoint_path)
        return self._masks

    def after_train_iter(self, runner) -> None:  # type: ignore[override]
        masks = self._get_masks()
        if not masks:
            return
        _apply_masks_to_model(runner.model, masks)
        # One-time log to verify masking is active (count of zeros enforced by masks).
        if not self._logged_once and masks:
            total_masked = sum((m == 0).sum().item() for m in masks.values())
            total_in_masks = sum(m.numel() for m in masks.values())
            msg = (
                f"[ApplyPruningMasksHook] Applied {len(masks)} masks: "
                f"{total_masked:,} / {total_in_masks:,} weights kept at zero (sparsity {100.0 * total_masked / total_in_masks:.1f}%)."
            )
            if hasattr(runner, "logger"):
                runner.logger.info(msg)
            else:
                print(msg)
            self._logged_once = True

