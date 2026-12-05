"""Adaptive-birth LMB filtering with sequence-based existence correction."""
from collections import deque
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from ..motion import MotionModel
from .association import association_marginals, connected_groups
from .features import LMBSequenceFeatures


@dataclass(frozen=True, kw_only=True)
class LMBConfig:
    """Parameters for the polar sensor, dynamic model, and hypothesis budgets."""

    dt: float
    sigma_cv: float
    sigma_theta: float
    sigma_range: float
    survival: float
    gate_probability: float
    max_hypotheses: int
    gibbs_burn: int
    gibbs_sweeps: int
    hypothesis_prune: float
    track_prune: float
    max_tracks: int
    gaussian_prune: float
    gaussian_merge_mahalanobis: float
    max_gaussians: int
    birth_max: float
    birth_rate: float
    birth_position_sigma: float
    birth_velocity_sigma: float
    observation_range: float
    detection_scale: float
    pd_max: float
    clutter_rate: float
    motion_model: str
    sigma_omega: float
    birth_turn_sigma: float

    def __post_init__(self):
        for name in ("dt", "sigma_theta", "sigma_range", "birth_position_sigma",
                     "birth_velocity_sigma", "observation_range", "detection_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("sigma_cv", "sigma_omega", "gaussian_merge_mahalanobis", "birth_rate",
                     "birth_turn_sigma", "clutter_rate"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("survival", "pd_max", "birth_max", "hypothesis_prune", "gaussian_prune"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0 < self.gate_probability < 1 or not 0 < self.track_prune < 1:
            raise ValueError("gate_probability and track_prune must be in (0, 1)")
        for name in ("max_hypotheses", "max_tracks", "max_gaussians", "gibbs_sweeps"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.gibbs_burn, Integral) or not 0 <= self.gibbs_burn < self.gibbs_sweeps:
            raise ValueError("gibbs_burn must be an integer in [0, gibbs_sweeps)")
        if self.motion_model.upper() not in ("CV", "CT"):
            raise ValueError("motion_model must be CV or CT")
        if self.motion_model.upper() == "CT" and self.birth_turn_sigma <= 0:
            raise ValueError("CT requires a positive birth_turn_sigma")

    @property
    def gate_threshold(self):
        return -2 * math.log(1 - self.gate_probability)


@dataclass
class _Track:
    label: int
    r: float
    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray
    r_hist: deque
    age: int = 0
    d_previous: float = 0

    @property
    def mean(self):
        return self.weights @ self.means


def _wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _reduce_mixture(weights, means, covariances, config):
    weights, means, covariances = map(np.asarray, (weights, means, covariances))
    keep = weights > config.gaussian_prune
    if not np.any(keep):
        keep[np.argmax(weights)] = True
    weights, means, covariances = weights[keep], means[keep], covariances[keep]
    out_weights, out_means, out_covariances = [], [], []
    while len(weights):
        heaviest = int(np.argmax(weights))
        delta = means - means[heaviest]
        distance = np.einsum("ni,ij,nj->n", delta, np.linalg.inv(covariances[heaviest]), delta)
        merge = distance <= config.gaussian_merge_mahalanobis ** 2
        total = weights[merge].sum()
        mean = weights[merge] @ means[merge] / total
        residual = means[merge] - mean
        covariance = np.einsum(
            "n,nij->ij", weights[merge],
            covariances[merge] + residual[:, :, None] * residual[:, None, :],
        ) / total
        out_weights.append(total)
        out_means.append(mean)
        out_covariances.append(covariance)
        weights, means, covariances = weights[~merge], means[~merge], covariances[~merge]
    take = np.argsort(out_weights)[::-1][:config.max_gaussians]
    normalized = np.asarray(out_weights)[take]
    return normalized / normalized.sum(), np.asarray(out_means)[take], np.asarray(out_covariances)[take]


class LMBTracker:
    """Retain analytical kinematics and apply NEPC only to existence.

    A corrector accepts (features, track_ids, analytical_r) and returns
    corrected probabilities. The tracker and its corrector belong to one
    sequence. Measurements are [bearing in radians, range in meters].
    """

    def __init__(self, config, *, seed, feature_config, corrector=None):
        self.config = config
        self.corrector = corrector
        if hasattr(corrector, "reset"):
            corrector.reset()
        self.features = LMBSequenceFeatures(feature_config)
        self.rng = np.random.default_rng(seed)
        self.motion = MotionModel(config.motion_model, config.dt, config.sigma_cv, config.sigma_omega)
        self.measurement_covariance = np.diag([config.sigma_theta ** 2, config.sigma_range ** 2])
        self.tracks = []
        self.pending_births = []
        self.measurement_counts = deque(maxlen=feature_config.measurement_history)
        self.confirmation_counts = deque(maxlen=feature_config.confirmation_history)
        self.confident_ids = set()
        self.next_label = 1

    def _detection_probability(self, means):
        position = means[..., [0, 2]]
        return self.config.pd_max * np.exp(-np.sum(position ** 2, axis=-1) / self.config.detection_scale ** 2)

    def _ekf(self, track, measurements):
        config = self.config
        means, covariances, weights = track.means, track.covs, track.weights
        x, y = means[:, 0], means[:, 2]
        radius2 = np.maximum(x * x + y * y, 1e-8)
        radius = np.sqrt(radius2)
        prediction = np.column_stack((np.arctan2(y, x), radius))
        jacobian = np.zeros((len(weights), 2, self.motion.state_dim))
        jacobian[:, 0, 0], jacobian[:, 0, 2] = -y / radius2, x / radius2
        jacobian[:, 1, 0], jacobian[:, 1, 2] = x / radius, y / radius
        jacobian_t = jacobian.transpose(0, 2, 1)
        innovation_covariance = jacobian @ covariances @ jacobian_t + self.measurement_covariance
        inv_covariance = np.linalg.inv(innovation_covariance)
        gain = covariances @ jacobian_t @ inv_covariance
        # Joseph-form covariance update.
        residual_jacobian = np.eye(self.motion.state_dim) - gain @ jacobian
        updated_covariances = (
            residual_jacobian @ covariances @ residual_jacobian.transpose(0, 2, 1)
            + gain @ self.measurement_covariance @ gain.transpose(0, 2, 1)
        )
        pd = self._detection_probability(means)
        miss_weights = weights * (1 - pd * config.gate_probability)
        miss_probability = miss_weights.sum()
        alternatives = {1: (miss_weights / miss_probability, means, covariances)}
        likelihoods = np.zeros(len(measurements))
        if not len(measurements):
            return miss_probability, likelihoods, alternatives, np.empty(0, dtype=int), 0.0

        innovation = measurements[None, :, :] - prediction[:, None, :]
        innovation[:, :, 0] = _wrap_angle(innovation[:, :, 0])
        distances = np.einsum("gmi,gij,gmj->gm", innovation, inv_covariance, innovation)
        gate = np.flatnonzero(np.min(distances, axis=0) <= config.gate_threshold)
        normalization = 2 * np.pi * np.sqrt(np.linalg.det(innovation_covariance))
        for measurement in gate:
            distance = distances[:, measurement]
            density = np.exp(-0.5 * distance) / normalization
            # The gated Gaussian integrates to the gating probability already.
            unnormalized = weights * pd * density * (distance <= config.gate_threshold)
            likelihoods[measurement] = unnormalized.sum()
            if likelihoods[measurement] > 1e-300:
                updated_means = means + np.einsum("gij,gj->gi", gain, innovation[:, measurement])
                alternatives[int(measurement) + 2] = (
                    unnormalized / likelihoods[measurement], updated_means, updated_covariances,
                )
        mean = track.mean
        displacement = means - mean
        covariance = np.einsum(
            "g,gij->ij", weights, covariances + displacement[:, :, None] * displacement[:, None, :],
        )
        px, py = mean[0], mean[2]
        radius2 = max(px * px + py * py, 1e-8)
        radius = np.sqrt(radius2)
        moment_jacobian = np.zeros((2, self.motion.state_dim))
        moment_jacobian[0, 0], moment_jacobian[0, 2] = -py / radius2, px / radius2
        moment_jacobian[1, 0], moment_jacobian[1, 2] = px / radius, py / radius
        inv_moment_covariance = np.linalg.inv(
            moment_jacobian @ covariance @ moment_jacobian.T + self.measurement_covariance
        )
        innovation = measurements[gate] - np.array([np.arctan2(py, px), radius])
        innovation[:, 0] = _wrap_angle(innovation[:, 0])
        normalized_distance = np.sqrt(
            np.maximum(0, np.einsum("ni,ij,nj->n", innovation, inv_moment_covariance, innovation))
            / config.gate_threshold
        )
        average_innovation = float(np.mean(normalized_distance)) if len(gate) else 0.0
        return miss_probability, likelihoods, alternatives, gate, average_innovation

    def _base_features(self, tracks, ids, gates, marginal, existence, innovations, measurement_count):
        config = self.features.config
        n = len(tracks)
        features = np.empty((n, 22), dtype=np.float32)
        means = np.asarray([track.mean for track in tracks]).reshape(n, self.motion.state_dim)
        counts = np.bincount(np.concatenate(gates), minlength=measurement_count) if n else np.zeros(measurement_count)
        recent_measurements = float(np.mean(self.measurement_counts))
        confident = existence >= config.confidence_probability
        now = set(ids[confident])
        self.confirmation_counts.append(len(now - self.confident_ids))
        self.confident_ids = now
        speeds = np.hypot(means[:, 1], means[:, 3])
        confident_mean_speed = float(speeds[confident].mean()) if np.any(confident) else 0.0
        for i, (track, gate, innovation) in enumerate(zip(tracks, gates, innovations, strict=True)):
            mean = means[i]
            conditional = marginal[i, 1:] / existence[i] if existence[i] > 0 else np.zeros(measurement_count + 1)
            positive = conditional[conditional > 1e-15]
            entropy = np.clip(-np.sum(positive * np.log(positive)) / np.log(max(len(positive), 2)), 0, 1)
            competition = float(np.mean((counts[gate] - 1) / max(n - 1, 1))) if len(gate) else 0.0
            displacement = track.means - mean
            covariance = np.einsum(
                "g,gij->ij", track.weights, track.covs + displacement[:, :, None] * displacement[:, None, :],
            )
            position_std = np.sqrt(max(float(covariance[0, 0] + covariance[2, 2]), 0.0))
            position_spread = np.log1p(position_std / config.position_spread_scale)
            effective_count = 1 / max(float(np.sum(track.weights ** 2)), 1e-12)
            features[i] = (
                existence[i], track.r_hist[-1], track.r_hist[-2],
                np.clip(innovation, 0, 1), np.clip(innovation - track.d_previous, -1, 1),
                min(len(gate) / max(recent_measurements, 1), config.relative_gate_count_cap)
                / config.relative_gate_count_cap,
                self.config.survival, min(track.age / config.age_scale, 1),
                recent_measurements / config.measurement_count_scale, self._detection_probability(mean),
                min(speeds[i] / config.speed_scale, 1), len(now) / config.track_count_scale,
                min(confident_mean_speed / config.speed_scale, 1),
                sum(self.confirmation_counts) / config.track_count_scale,
                entropy, competition, min(position_spread / config.log_position_spread_cap, 1),
                min(effective_count / self.config.max_gaussians, 1),
                mean[0] / config.position_scale, mean[2] / config.position_scale,
                mean[1] / config.speed_scale, mean[3] / config.speed_scale,
            )
        return features

    def _make_births(self, measurements, assigned):
        config = self.config
        unassigned = np.clip(1 - assigned, 0, 1)
        denominator = max(unassigned.sum(), 1e-12)
        covariance = self.motion.birth_covariance(
            config.birth_position_sigma, config.birth_velocity_sigma, config.birth_turn_sigma,
        )
        for measurement, probability in zip(measurements, unassigned, strict=True):
            r = min(config.birth_max, config.birth_rate * probability / denominator)
            if r < config.track_prune:
                continue
            self.pending_births.append(_Track(
                self.next_label, r, np.ones(1), self.motion.birth_mean(measurement),
                covariance.copy(), deque([r, r], maxlen=2),
            ))
            self.next_label += 1

    def step(self, measurements, *, writeback, audit=False):
        """Return retained candidates, and optionally the full pre-pruning eligible batch.

        The full neural probability is reported. Only a caller-selected fraction
        of the log-odds correction is fed back into the tracker.
        """
        measurements = np.asarray(measurements, dtype=float)
        if measurements.shape == (0,):
            measurements = measurements.reshape(0, 2)
        if measurements.ndim != 2 or measurements.shape[1] != 2 or not np.isfinite(measurements).all():
            raise ValueError("measurements must be a finite array with shape (n, 2)")
        if not 0 <= writeback <= 1:
            raise ValueError("writeback must be in [0, 1]")
        config = self.config
        self.measurement_counts.append(len(measurements))
        for track in self.tracks:
            track.r *= config.survival
            track.means, track.covs = self.motion.predict(track.means, track.covs)
        tracks = self.tracks + self.pending_births
        self.pending_births = []
        ids = np.asarray([track.label for track in tracks], dtype=np.int64)
        n, m = len(tracks), len(measurements)
        alternatives, gates, innovations = [], [], []
        cost = np.zeros((n, m + 2))
        clutter_density = max(config.clutter_rate / (2 * np.pi * config.observation_range), 1e-12)
        for i, track in enumerate(tracks):
            miss, likelihoods, branches, gate, innovation = self._ekf(track, measurements)
            cost[i, 0] = 1 - track.r
            cost[i, 1] = track.r * miss
            cost[i, 2:] = track.r * likelihoods / clutter_density
            alternatives.append(branches)
            gates.append(gate)
            innovations.append(innovation)
        marginal = np.zeros_like(cost)
        for group in connected_groups(gates):
            measured = sorted({int(j) for i in group for j in gates[i]})
            local = np.ix_(group, [0, 1] + [j + 2 for j in measured])
            marginal[local] = association_marginals(
                cost[local], self.rng, config.max_hypotheses, config.gibbs_burn,
                config.gibbs_sweeps, config.hypothesis_prune,
            )
        assigned = marginal[:, 2:].sum(axis=0)
        analytical = np.clip(marginal[:, 1:].sum(axis=1), 0, 1 - 1e-9)
        base = self._base_features(tracks, ids, gates, marginal, analytical, innovations, m)
        eligible = analytical >= config.track_prune
        candidate_ids = ids[eligible]
        features = self.features.step(candidate_ids, base[eligible], analytical[eligible])

        reported = analytical.copy()
        stored = analytical.copy()
        if hasattr(self.corrector, "clear_except"):
            self.corrector.clear_except(candidate_ids)
        if self.corrector is not None and len(candidate_ids):
            corrected = np.asarray(self.corrector(features.copy(), candidate_ids.copy(), analytical[eligible]), dtype=float)
            if corrected.shape != candidate_ids.shape or not np.all(np.isfinite(corrected)):
                raise ValueError("corrector must return one finite probability per candidate")
            reported[eligible] = np.clip(corrected, 0, 1 - 1e-9)
            if writeback == 1:
                stored[eligible] = reported[eligible]
            elif writeback > 0:
                ra = np.clip(analytical[eligible], 1e-6, 1 - 1e-6)
                rc = np.clip(reported[eligible], 1e-6, 1 - 1e-6)
                logit_a = np.log(ra / (1 - ra))
                logit_c = np.log(rc / (1 - rc))
                stored[eligible] = 1 / (1 + np.exp(-(logit_a + writeback * (logit_c - logit_a))))

        positions = np.empty((n, 2))
        keep = []
        for i, track in enumerate(tracks):
            if analytical[i] > 1e-15:
                weights, means, covariances = [], [], []
                for choice, (weights_j, means_j, covariances_j) in alternatives[i].items():
                    probability = marginal[i, choice]
                    if probability <= 0:
                        continue
                    weights.extend(probability / analytical[i] * weights_j)
                    means.extend(means_j)
                    covariances.extend(covariances_j)
                track.weights, track.means, track.covs = _reduce_mixture(weights, means, covariances, config)
            positions[i] = track.mean[[0, 2]]
            track.r = float(stored[i])
            track.r_hist.append(float(analytical[i]))
            track.d_previous = float(innovations[i])
            track.age += 1
            if track.r >= config.track_prune:
                keep.append(track)
        if len(keep) > config.max_tracks:
            keep = sorted(keep, key=lambda track: track.r, reverse=True)[:config.max_tracks]
        self.tracks = keep
        retained_ids = {track.label for track in keep}
        retained = np.asarray([track_id in retained_ids for track_id in ids], dtype=bool)
        self.features.clear_except(retained_ids)
        if hasattr(self.corrector, "clear_except"):
            self.corrector.clear_except(retained_ids)
        self._make_births(measurements, assigned)

        output = dict(
            positions=positions[retained], track_id=ids[retained], r=reported[retained],
            r_state=stored[retained], r_analytical=analytical[retained],
            assigned_measurement_probability=assigned,
        )
        if audit:
            output["audit"] = dict(
                features=features, track_id=candidate_ids, positions=positions[eligible],
                r_analytical=analytical[eligible], r_corrected=reported[eligible],
                r_state=stored[eligible], eligible=np.ones(len(candidate_ids), dtype=bool),
                retained_mask=retained[eligible],
            )
        return output
