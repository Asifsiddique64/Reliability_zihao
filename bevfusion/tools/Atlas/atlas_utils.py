"""
ATLAS utilities: load and query condition-aware BEVFusion detection results.

Supports conditional similarity queries (filtering by confidence, scene, data_id, etc.)
via pandas DataFrame operations.
"""

import pandas as pd
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union


def load_atlas(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Load ATLAS CSV into a pandas DataFrame."""
    return pd.read_csv(csv_path)


def query_atlas(
    df: pd.DataFrame,
    *,
    scene_id: Optional[Union[str, list]] = None,
    data_id: Optional[Union[str, list]] = None,
    min_confidence: Optional[float] = None,
    max_confidence: Optional[float] = None,
    has_prediction: Optional[bool] = None,
    custom_filter: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
) -> pd.DataFrame:
    """
    Query ATLAS DataFrame with conditional filters (similarity/equality).

    Args:
        df: ATLAS DataFrame from load_atlas().
        scene_id: Filter by scene token (str or list of str).
        data_id: Filter by sample token (str or list of str).
        min_confidence: Minimum confidence score.
        max_confidence: Maximum confidence score.
        has_prediction: If True, only rows with non-empty pred_bbox.
        custom_filter: Callable(df) -> boolean Series for custom conditions.

    Returns:
        Filtered DataFrame.

    Example:
        >>> df = load_atlas("atlas_bevfusion_car_5000.csv")
        >>> high_conf = query_atlas(df, min_confidence=0.7)
        >>> with_pred = query_atlas(df, has_prediction=True)
    """
    mask = pd.Series(True, index=df.index)

    if scene_id is not None:
        if isinstance(scene_id, str):
            mask &= df["scene_id"] == scene_id
        else:
            mask &= df["scene_id"].isin(scene_id)

    if data_id is not None:
        if isinstance(data_id, str):
            mask &= df["data_id"] == data_id
        else:
            mask &= df["data_id"].isin(data_id)

    if min_confidence is not None:
        mask &= df["confidence"] >= min_confidence
    if max_confidence is not None:
        mask &= df["confidence"] <= max_confidence

    if has_prediction is not None:
        pred_empty = df["pred_bbox"].fillna("").astype(str).str.strip().isin(["", '""', "nan"])
        if has_prediction:
            mask &= ~pred_empty
        else:
            mask &= pred_empty

    if custom_filter is not None:
        mask &= custom_filter(df)

    return df[mask].copy()


def summarize_atlas(df: pd.DataFrame) -> Dict[str, Any]:
    """Return summary statistics for an ATLAS DataFrame."""
    n_with_pred = (df["pred_bbox"].astype(str).str.strip() != "").sum()
    return {
        "num_rows": len(df),
        "num_scenes": df["scene_id"].nunique() if "scene_id" in df.columns else 0,
        "num_samples": df["data_id"].nunique() if "data_id" in df.columns else 0,
        "num_with_prediction": int(n_with_pred),
        "confidence_stats": df["confidence"].describe().to_dict() if "confidence" in df.columns else {},
    }
