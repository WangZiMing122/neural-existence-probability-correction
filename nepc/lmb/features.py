"""Causal LMB features for the sequence correction networks."""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np


BASE_NAMES = (
    "r_analytical", "r_previous_1", "r_previous_2", "innovation_mean",
    "innovation_change", "relative_gate_count", "survival", "normalized_age",
    "normalized_recent_measurement_count", "detection_at_prediction",
    "normalized_speed", "normalized_confident_count",
    "normalized_confident_mean_speed", "normalized_recent_confirmation_count",
    "conditional_association_entropy", "shared_gate_competition",
    "normalized_log_position_spread", "effective_gaussian_count_fraction",
    "normalized_predicted_x", "normalized_predicted_y",
    "normalized_predicted_vx", "normalized_predicted_vy",
)
HISTORY_NAMES = (
    "previous_candidate_valid", "previous_existence_ema", "previous_entropy_ema",
    "previous_competition_ema", "normalized_scans_since_confident",
    "normalized_analytic_log_odds_change",
)
NEIGHBOR_NAMES = (
    "credible_neighbor_valid", "normalized_credible_neighbor_dx",
    "normalized_credible_neighbor_dy", "normalized_credible_neighbor_dvx",
    "normalized_credible_neighbor_dvy", "credible_neighbor_r",
    "credible_neighbor_entropy", "log1p_nearby_credible_count",
)
FEATURE_NAMES = (*BASE_NAMES, *HISTORY_NAMES, *NEIGHBOR_NAMES)


@dataclass(frozen=True, kw_only=True)
class LMBFeatureConfig:
    """Scales, history lengths, and probabilities for the feature representation."""

    measurement_history: int
    confirmation_history: int
    confidence_probability: float
    age_scale: float
    measurement_count_scale: float
    relative_gate_count_cap: float
    speed_scale: float
    track_count_scale: float
    position_spread_scale: float
    log_position_spread_cap: float
    position_scale: float
    existence_memory: int
    association_memory: int
    time_since_confidence_cap: int
    log_odds_change_scale: float
    neighbor_probability: float
    neighbor_distance_scale: float

    def __post_init__(self):
        for name in ("measurement_history", "confirmation_history", "existence_memory",
                     "association_memory", "time_since_confidence_cap"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("confidence_probability", "neighbor_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("age_scale", "measurement_count_scale", "relative_gate_count_cap",
                     "speed_scale", "track_count_scale", "position_spread_scale",
                     "log_position_spread_cap", "position_scale", "log_odds_change_scale",
                     "neighbor_distance_scale"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def _logit(probability):
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(probability) - np.log1p(-probability)


def _neighbors(features, ids, existence, config):
    out = np.zeros((len(ids), len(NEIGHBOR_NAMES)), np.float32)
    credible = np.flatnonzero(existence >= config.neighbor_probability)
    if not len(credible):
        return out
    credible = credible[np.argsort(ids[credible], kind="stable")]
    # Use predictions available before the current update. Stable ordering breaks distance ties.
    position = features[:, 18:20].astype(np.float64) * (
        config.position_scale / config.neighbor_distance_scale
    )
    for start in range(0, len(ids), 256):
        own = np.arange(start, min(start + 256, len(ids)))
        delta = position[credible][None, :, :] - position[own][:, None, :]
        squared = (delta ** 2).sum(axis=2)
        squared[ids[own, None] == ids[credible]] = np.inf
        nearest = np.argmin(squared, axis=1)
        valid = np.isfinite(squared[np.arange(len(own)), nearest])
        out[own, 7] = np.log1p(np.count_nonzero(squared <= 1, axis=1))
        source, neighbor = own[valid], credible[nearest[valid]]
        out[source, 0] = 1
        out[source, 1:3] = position[neighbor] - position[source]
        out[source, 3:5] = features[neighbor, 20:22] - features[source, 20:22]
        out[source, 5] = existence[neighbor]
        out[source, 6] = features[neighbor, 14]
    return out


class LMBSequenceFeatures:
    """Expand one scan of eligible 22-column input into aligned 36-column rows."""

    def __init__(self, config: LMBFeatureConfig):
        self.config = config
        self.reset()

    def reset(self):
        self._ids = np.empty(0, dtype=np.int64)
        self._state = np.empty((0, 5), dtype=np.float64)

    def clear_except(self, allowed):
        keep = np.isin(self._ids, list(allowed))
        self._ids, self._state = self._ids[keep], self._state[keep]

    def step(self, track_ids, base_features, analytical_r):
        features = np.asarray(base_features, dtype=np.float32)
        ids = np.asarray(track_ids)
        existence = np.asarray(analytical_r, dtype=np.float32)
        if ids.ndim != 1 or features.shape != (len(ids), len(BASE_NAMES)) or existence.shape != ids.shape:
            raise ValueError("provide aligned candidate IDs, base features, and analytical probabilities")
        if ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
            raise ValueError("candidate IDs must be unique integers within each scan")
        if not np.isfinite(features).all() or not np.all((existence >= 0) & (existence <= 1)):
            raise ValueError("features must be finite and existence probabilities must be in [0, 1]")
        config = self.config
        locations = np.searchsorted(self._ids, ids)
        known = locations < len(self._ids)
        known[known] = self._ids[locations[known]] == ids[known]
        # State columns hold the preceding analytic probability, three EMAs, and elapsed scans.
        prior = np.zeros((len(ids), 5), dtype=np.float64)
        prior[:, 4] = config.time_since_confidence_cap
        prior[known] = self._state[locations[known]]
        delta = np.zeros(len(ids))
        delta[known] = (
            _logit(existence[known]) - _logit(prior[known, 0])
        ) / config.log_odds_change_scale
        history = np.column_stack((
            known, prior[:, 1:4], prior[:, 4] / config.time_since_confidence_cap, delta,
        ))
        neighbor = _neighbors(features, ids, existence, config)
        output = np.column_stack((features, history.astype(np.float32), neighbor))
        state = np.column_stack((
            existence,
            np.where(known, prior[:, 1] + (existence - prior[:, 1]) / config.existence_memory, existence),
            np.where(known, prior[:, 2] + (features[:, 14] - prior[:, 2]) / config.association_memory, features[:, 14]),
            np.where(known, prior[:, 3] + (features[:, 15] - prior[:, 3]) / config.association_memory, features[:, 15]),
            np.where(existence >= config.confidence_probability, 0,
                     np.minimum(prior[:, 4] + 1, config.time_since_confidence_cap)),
        ))
        order = np.argsort(ids, kind="stable")
        self._ids, self._state = ids[order], state[order]
        return output
