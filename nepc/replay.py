"""Collect causal candidate rows from caller-supplied measurement sequences."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CandidateEpisode:
    """Candidate rows before pruning, with scan indices starting at zero."""

    features: np.ndarray
    track_ids: np.ndarray
    analytical_r: np.ndarray
    scan_indices: np.ndarray
    positions: np.ndarray


def replay_episode(
    tracker,
    scans: Iterable[np.ndarray],
    *,
    family: str,
    writeback_strength: float,
    writeback_probability: float,
    rng: np.random.Generator,
) -> CandidateEpisode:
    """Replay one episode with a fresh tracker and a fixed scorer.

    The caller supplies all measurements and write-back settings. An independent
    Bernoulli draw at each scan selects either the requested strength or zero.
    A tracker without a scorer can collect analytic rows with zero write-back.
    """
    if not 0 <= writeback_strength <= 1 or not 0 <= writeback_probability <= 1:
        raise ValueError("Write-back strength and probability must lie in [0, 1].")

    if family == "lmb":
        def step(measurements, strength):
            audit = tracker.step(measurements, writeback=strength, audit=True)["audit"]
            return audit["features"], audit["track_id"], audit["r_analytical"], audit["positions"]
    elif family == "tombp":
        def step(measurements, strength):
            result = tracker.step(measurements, strength)
            return result["features"], result["labels"], result["r"], result["positions"]
    else:
        raise ValueError("The tracker family must be 'lmb' or 'tombp'.")

    frames = []
    for scan_index, measurements in enumerate(scans):
        strength = writeback_strength if rng.random() < writeback_probability else 0.0
        features, track_ids, analytical_r, positions = step(measurements, strength)
        scan_indices = np.full(len(track_ids), scan_index, dtype=np.int64)
        frames.append(CandidateEpisode(features, track_ids, analytical_r, scan_indices, positions))
    if not frames:
        raise ValueError("An episode must contain at least one measurement scan.")

    return CandidateEpisode(
        features=np.concatenate([frame.features for frame in frames]),
        track_ids=np.concatenate([frame.track_ids for frame in frames]),
        analytical_r=np.concatenate([frame.analytical_r for frame in frames]),
        scan_indices=np.concatenate([frame.scan_indices for frame in frames]),
        positions=np.concatenate([frame.positions for frame in frames]),
    )
