"""Build causal NEPC inputs from rows of an observed sequence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..networks import FeatureNormalization, candidate_inputs


@dataclass(frozen=True)
class WindowBatch:
    """Padded windows, final valid indices, anchor logits, targets, and weights."""

    windows: np.ndarray
    last: np.ndarray
    anchor: np.ndarray
    target: np.ndarray
    weight: np.ndarray

    def __post_init__(self):
        windows = np.asarray(self.windows, dtype=np.float32)
        last = np.asarray(self.last)
        anchor = np.asarray(self.anchor, dtype=np.float32)
        target = np.asarray(self.target, dtype=np.float32)
        weight = np.asarray(self.weight, dtype=np.float32)
        if windows.ndim != 3 or min(windows.shape[1:]) < 1:
            raise ValueError("Windows must have shape (rows, steps, features).")
        if any(array.shape != (len(windows),) for array in (last, anchor, target, weight)):
            raise ValueError("Training metadata must have one value per window.")
        if last.dtype.kind not in "iu" or np.any(last < 0) or np.any(last >= windows.shape[1]):
            raise ValueError("Final valid indices must refer to positions inside the window.")
        if not all(np.isfinite(array).all() for array in (windows, anchor, target, weight)):
            raise ValueError("Training arrays must be finite.")
        if np.any((target < 0) | (target > 1)) or np.any(weight < 0):
            raise ValueError("Targets must lie in [0, 1] and weights must be nonnegative.")
        for name, array in zip(("windows", "last", "anchor", "target", "weight"),
                               (windows, last.astype(np.int64, copy=False), anchor, target, weight)):
            object.__setattr__(self, name, array)

    def __len__(self):
        return len(self.windows)


def signed_utility_targets(utility, *, trajectory_weight):
    """Convert signed utility to binary targets and absolute utility weights.

    Pass a vector of joint utilities or columns for pointwise and trajectory
    utility. Missing utility has zero weight. Each component pair must be
    jointly available or jointly missing.
    """
    if not np.isfinite(trajectory_weight) or trajectory_weight < 0:
        raise ValueError("Trajectory weight must be finite and nonnegative.")
    utility = np.asarray(utility, dtype=np.float64)
    if np.isinf(utility).any():
        raise ValueError("Utility must be finite or NaN when unavailable.")
    if utility.ndim == 2 and utility.shape[1] == 2:
        if not np.array_equal(np.isfinite(utility[:, 0]), np.isfinite(utility[:, 1])):
            raise ValueError("Both utility components must be present in the same rows.")
        weights = np.array([1.0, trajectory_weight]) / (1.0 + trajectory_weight)
        utility = utility @ weights
    elif utility.ndim != 1:
        raise ValueError("Utility must be a vector or a matrix with two columns.")
    utility = np.where(np.isnan(utility), 0.0, utility).astype(np.float32)
    return (utility > 0).astype(np.float32), np.abs(utility)


def windows_from_candidates(features, ids, analytical, frames, target, weight, *, window, rows=None):
    """Build oldest-to-newest windows ending at selected rows of one episode.

    Each predecessor must have the same ID and immediately preceding scan.
    Select rows through an integer index vector or use every row. Unselected
    candidates remain available as context for later training windows.
    """
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("Window length must be a positive integer.")
    inputs, ids, anchor = candidate_inputs(features, ids, analytical)
    frames = np.asarray(frames)
    target = np.asarray(target)
    weight = np.asarray(weight)
    if frames.dtype.kind not in "iu" or np.any(frames < 0):
        raise ValueError("Frame numbers must be nonnegative integers.")
    if any(item.shape != ids.shape for item in (frames, target, weight)):
        raise ValueError("Frame numbers, targets, and weights must align with the candidate rows.")
    order = np.lexsort((frames, ids))
    before, current = order[:-1], order[1:]
    same_id = ids[before] == ids[current]
    if np.any(same_id & (frames[before] == frames[current])):
        raise ValueError("An ID may occur only once per frame.")
    previous = np.full(len(ids), -1, dtype=np.int64)
    adjacent = same_id & (frames[current] - frames[before] == 1)
    previous[current[adjacent]] = before[adjacent]

    rows = np.arange(len(ids)) if rows is None else np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= len(ids)):
        raise ValueError("Selected rows must be a vector of valid integer indices.")
    reverse = np.full((len(rows), window), -1, dtype=np.int64)
    reverse[:, 0] = rows
    for column in range(1, window):
        predecessor = reverse[:, column - 1]
        available = predecessor >= 0
        reverse[available, column] = previous[predecessor[available]]
    lengths = (reverse >= 0).sum(axis=1)
    columns = np.arange(window)[None, :]
    chronological = reverse[np.arange(len(rows))[:, None], np.maximum(lengths[:, None] - 1 - columns, 0)]
    windows = inputs[chronological]
    windows[columns >= lengths[:, None]] = 0.0
    return WindowBatch(windows, lengths - 1, anchor[rows], target[rows], weight[rows])


def concatenate_batches(batches):
    """Combine windows constructed separately for each supplied episode."""
    batches = tuple(batches)
    if not batches or any(batch.windows.shape[1:] != batches[0].windows.shape[1:] for batch in batches):
        raise ValueError("Provide at least one batch and use the same window and feature dimensions.")
    return WindowBatch(*(np.concatenate([getattr(batch, name) for batch in batches])
                         for name in ("windows", "last", "anchor", "target", "weight")))


def fit_normalization(batch, *, minimum_scale, clip):
    """Fit statistics using the final valid observation in each training window."""
    if not len(batch):
        raise ValueError("Normalization requires a nonempty training batch.")
    if not np.isfinite(minimum_scale) or minimum_scale <= 0:
        raise ValueError("The standard deviation floor must be finite and positive.")
    current = batch.windows[np.arange(len(batch)), batch.last]
    mean = current.mean(axis=0, dtype=np.float64)
    scale = np.maximum(current.std(axis=0, dtype=np.float64), minimum_scale)
    return FeatureNormalization(mean, scale, clip)
