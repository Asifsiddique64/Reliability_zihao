from typing import Any, Dict, List, Optional

from mmdet.datasets.builder import PIPELINES


@PIPELINES.register_module()
class SelectCameraViews:
    """Keep only selected camera views in a multi-camera sample.

    This transform is intended for inference-time input pruning in BEVFusion.
    It filters image tensors and all camera-aligned metadata lists so the model
    sees fewer camera streams (e.g. 6 -> 4 -> 2).
    """

    # Canonical nuScenes camera names (if available in path strings).
    CANONICAL_ORDER = [
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_FRONT_LEFT",
    ]

    META_CAMERA_LIST_KEYS = [
        "image_paths",
        "filename",
        "img",
        "lidar2camera",
        "lidar2image",
        "camera2ego",
        "camera_intrinsics",
        "camera2lidar",
        "img_aug_matrix",
    ]

    def __init__(
        self,
        camera_indices: Optional[List[int]] = None,
        camera_names: Optional[List[str]] = None,
    ) -> None:
        if (camera_indices is None) == (camera_names is None):
            raise ValueError("Provide exactly one of camera_indices or camera_names.")
        self.camera_indices = camera_indices
        self.camera_names = camera_names

    @staticmethod
    def _select_list(values: List[Any], keep_idx: List[int]) -> List[Any]:
        return [values[i] for i in keep_idx if 0 <= i < len(values)]

    def _indices_from_names(self, results: Dict[str, Any], n_views: int) -> List[int]:
        image_paths = results.get("image_paths", [])
        if not image_paths:
            return []
        keep_idx = []
        selected_upper = {name.upper() for name in self.camera_names}
        for i, p in enumerate(image_paths):
            p_upper = str(p).upper()
            if any(name in p_upper for name in selected_upper):
                keep_idx.append(i)
        if keep_idx:
            return keep_idx
        # Fallback to canonical name order if path matching fails.
        name_to_idx = {name: i for i, name in enumerate(self.CANONICAL_ORDER[:n_views])}
        return [name_to_idx[name] for name in self.camera_names if name in name_to_idx]

    def __call__(self, results: Dict[str, Any]) -> Dict[str, Any]:
        n_views = None
        for key in ("img", "image_paths", "camera_intrinsics"):
            if key in results and isinstance(results[key], list):
                n_views = len(results[key])
                break
        if n_views is None:
            return results

        if self.camera_indices is not None:
            keep_idx = [i for i in self.camera_indices if 0 <= i < n_views]
        else:
            keep_idx = self._indices_from_names(results, n_views)

        if not keep_idx:
            raise ValueError(
                "SelectCameraViews produced empty camera set. "
                "Check camera indices/names against current sample."
            )

        for key in self.META_CAMERA_LIST_KEYS:
            if key in results and isinstance(results[key], list):
                results[key] = self._select_list(results[key], keep_idx)

        return results
