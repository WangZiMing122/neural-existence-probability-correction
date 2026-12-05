"""Track-oriented marginal multi-Bernoulli/Poisson filter."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np

from ..motion import MotionModel


FEATURE_NAMES = ('r', 'previous_r', 'normalized_age', 'is_new', 'support',
                 'association_entropy', 'competitors', 'p_detect', 'log_position_sigma',
                 'normalized_measurement_count', 'normalized_speed', 'log_gate_count')


def bp_marginals(ratios, max_iterations, tolerance):
    """Compute missed-track, track-to-measurement and free-measurement marginals.

    Ratios are normalized by missed-track and free-measurement evidence.
    The sparse messages implement Williams and Lau's bipartite association BP.
    """
    ratios = np.asarray(ratios, dtype=float)
    if ratios.ndim != 2 or not np.isfinite(ratios).all() or (ratios < 0).any():
        raise ValueError('Association ratios must be a finite, nonnegative matrix')
    n, m = ratios.shape
    rows, cols = np.nonzero(ratios)
    assignment = np.zeros_like(ratios)
    if not len(rows):
        return np.ones(n), assignment, np.ones(m), 0, 0.
    odds = ratios[rows, cols]
    nu = np.ones(len(odds))
    for iteration in range(1, max_iterations + 1):
        weighted = odds * nu
        totals = np.bincount(rows, weighted, minlength=n)
        mu = odds / (1. + np.maximum(0., totals[rows] - weighted))
        incoming = np.bincount(cols, mu, minlength=m)
        updated = 1. / (1. + np.maximum(0., incoming[cols] - mu))
        residual = float(np.max(np.abs(np.log(updated) - np.log(nu))))
        nu = updated
        if residual < tolerance:
            break
    weighted = odds * nu
    missed = 1. / (1. + np.bincount(rows, weighted, minlength=n))
    assignment[rows, cols] = weighted * missed[rows]
    return missed, assignment, 1. / (1. + incoming), iteration, residual


def _grouped_moments(groups, weights, means, covs, size):
    """Match conditional means and covariances and return unnormalized masses."""
    mass = np.bincount(groups, weights, minlength=size)
    dimension = means.shape[1]
    center = np.zeros((size, dimension))
    np.add.at(center, groups, weights[:, None] * means)
    center /= np.maximum(mass[:, None], 1.e-300)
    delta = means - center[groups]
    covariance = np.zeros((size, dimension, dimension))
    second = covs + delta[:, :, None] * delta[:, None, :]
    np.add.at(covariance, groups, weights[:, None, None] * second)
    covariance /= np.maximum(mass[:, None, None], 1.e-300)
    return mass, center, (covariance + covariance.transpose(0, 2, 1)) * .5


@dataclass(frozen=True)
class GaussianMixture:
    """An intensity represented by Gaussian components with nonnegative masses."""

    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    def as_arrays(self, state_dim):
        w = np.array(self.weights, dtype=float, copy=True)
        means = np.array(self.means, dtype=float, copy=True)
        covs = np.array(self.covariances, dtype=float, copy=True)
        if (w.ndim != 1 or means.shape != (len(w), state_dim)
                or covs.shape != (len(w), state_dim, state_dim)):
            raise ValueError('PPP mixture shapes do not match the motion state')
        if (not all(np.isfinite(a).all() for a in (w, means, covs)) or np.any(w < 0)
                or not np.allclose(covs, covs.swapaxes(1, 2))
                or np.any(np.linalg.eigvalsh(covs) < -1.e-12)):
            raise ValueError('PPP mixtures require nonnegative masses and positive semidefinite covariances')
        return w, means, covs


@dataclass(frozen=True)
class TOMBParameters:
    """Caller-supplied motion, sensor, PPP and association parameters.

    States follow the order defined by MotionModel. Measurements are [bearing,
    range]. Clutter density is expressed in the same measurement coordinates.
    The analytic sensor model uses p_max times exp(-range**2 / scale**2).
    """

    motion: MotionModel
    measurement_covariance: np.ndarray
    max_detection_probability: float
    detection_range_scale: float
    clutter_density: float
    survival_probability: float
    gate_probability: float
    bernoulli_prune: float
    bernoulli_capacity: int
    ppp_prune: float
    ppp_capacity: int
    bp_max_iterations: int
    bp_tolerance: float
    birth: GaussianMixture
    initial: GaussianMixture


@dataclass(frozen=True, kw_only=True)
class TOMBFeatureConfig:
    """Caller-supplied scales, memory lengths and probabilities for features."""

    age_scale: float
    measurement_count_scale: float
    speed_scale: float
    position_spread_scale: float
    empty_gate_history_scale: float
    neighbor_position_scale: float
    neighbor_velocity_scale: float
    neighbor_radius: float
    support_ema_gain: float
    branch_velocity_scale: float
    rival_distance_scale: float
    existence_memory: int
    detection_memory: int
    time_since_detection_cap: int
    detection_recency_probability: float

    def __post_init__(self):
        for name in ('age_scale', 'measurement_count_scale', 'speed_scale',
                     'position_spread_scale', 'empty_gate_history_scale',
                     'neighbor_position_scale', 'neighbor_velocity_scale', 'neighbor_radius',
                     'branch_velocity_scale', 'rival_distance_scale'):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('existence_memory', 'detection_memory', 'time_since_detection_cap'):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('support_ema_gain', 'detection_recency_probability'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in [0, 1]')


class TOMBTracker:
    """Maintain a PPP intensity and conditionally independent Bernoulli tracks."""

    def __init__(self, parameters: TOMBParameters, *, feature_config: TOMBFeatureConfig):
        config = parameters
        self.feature_config = feature_config
        self.motion = config.motion
        d = self.motion.state_dim
        self.R = np.array(config.measurement_covariance, dtype=float, copy=True)
        if (self.R.shape != (2, 2) or not np.isfinite(self.R).all()
                or not np.allclose(self.R, self.R.T) or np.any(np.linalg.eigvalsh(self.R) <= 0)):
            raise ValueError('Bearing/range covariance must be a positive definite 2-by-2 matrix')
        self.pd_max = float(config.max_detection_probability)
        self.scale = float(config.detection_range_scale)
        self.clutter = float(config.clutter_density)
        self.survival = float(config.survival_probability)
        self.gate_probability = float(config.gate_probability)
        if (not 0 <= self.pd_max <= 1 or not 0 <= self.survival <= 1
                or not 0 < self.gate_probability < 1):
            raise ValueError('Invalid detection, survival or gate probability')
        if not np.isfinite([self.scale, self.clutter]).all() or min(self.scale, self.clutter) <= 0:
            raise ValueError('Detection range scale and clutter density must be positive and finite')
        self.gate = -2. * np.log1p(-self.gate_probability)
        self.prune, self.cap = float(config.bernoulli_prune), config.bernoulli_capacity
        self.ppp_prune, self.ppp_capacity = float(config.ppp_prune), config.ppp_capacity
        self.bp_max_iterations, self.bp_tolerance = config.bp_max_iterations, float(config.bp_tolerance)
        if not 0 < self.prune <= 1 or not np.isfinite(self.ppp_prune) or self.ppp_prune < 0:
            raise ValueError('Invalid Bernoulli or PPP pruning threshold')
        for capacity in (self.cap, self.ppp_capacity):
            if not isinstance(capacity, (int, np.integer)) or capacity < 0:
                raise ValueError('Pruning capacities must be nonnegative integers')
        if (not isinstance(self.bp_max_iterations, (int, np.integer))
                or self.bp_max_iterations <= 0 or not np.isfinite(self.bp_tolerance)
                or self.bp_tolerance <= 0):
            raise ValueError('BP requires a positive iteration limit and tolerance')
        self.birth = config.birth.as_arrays(d)
        self.initial = config.initial.as_arrays(d)
        self.ppp_w = np.empty(0)
        self.ppp_m, self.ppp_p = np.empty((0, d)), np.empty((0, d, d))
        self.mean, self.cov = np.empty((0, d)), np.empty((0, d, d))
        self.state_r, self.raw_r = np.empty(0), np.empty(0)
        self.labels, self.age = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        self.reported = np.empty(0, dtype=np.int64)
        self.next_id, self.frame = 1, 0


    def _measurement_branches(self, means, covs, z):
        """Create EKF updates for bearing/range edges passing the Mahalanobis gate."""
        x, y = means[:, 0], means[:, 2]
        radius2 = np.maximum(x*x + y*y, 1.e-8)
        radius = np.sqrt(radius2)
        n, d = means.shape
        H = np.zeros((n, 2, d))
        H[:, 0, 0], H[:, 0, 2] = -y / radius2, x / radius2
        H[:, 1, 0], H[:, 1, 2] = x / radius, y / radius
        ht = H.transpose(0, 2, 1)
        S = H @ covs @ ht + self.R
        inv = np.linalg.inv(S)
        gain = covs @ ht @ inv
        A = np.eye(d) - gain @ H
        corrected_cov = A @ covs @ A.transpose(0, 2, 1) + gain @ self.R @ gain.transpose(0, 2, 1)
        db = (z[None, :, 0] - np.arctan2(y, x)[:, None] + np.pi) % (2*np.pi) - np.pi
        dr = z[None, :, 1] - radius[:, None]
        distance = inv[:, 0, 0, None]*db*db + 2*inv[:, 0, 1, None]*db*dr + inv[:, 1, 1, None]*dr*dr
        rows, cols = np.nonzero(distance <= self.gate)
        pd = self.pd_max * np.exp(-(x*x + y*y) / self.scale**2)
        likes = (pd / (2*np.pi*np.sqrt(np.linalg.det(S))))[rows] * np.exp(-.5 * distance[rows, cols])
        innovation = np.column_stack((db[rows, cols], dr[rows, cols]))
        updates = means[rows] + np.einsum('edj,ej->ed', gain[rows], innovation)
        return pd, rows, cols, likes, updates, corrected_cov[rows]

    def _birth_intensity(self):
        return self.initial if self.frame == 0 else self.birth

    def _update_ppp(self, z):
        birth_w, birth_m, birth_p = self._birth_intensity()
        w = np.r_[self.ppp_w * self.survival, birth_w]
        means, covs = self.motion.predict(self.ppp_m, self.ppp_p)
        means = np.concatenate((means, birth_m))
        covs = np.concatenate((covs, birth_p))
        pd, rows, cols, likes, updates, post_cov = self._measurement_branches(means, covs, z)
        e, new_means, new_covs = _grouped_moments(cols, w[rows]*likes, updates, post_cov, len(z))
        thinning = w * (1. - pd*self.gate_probability)
        keep = np.flatnonzero(thinning >= self.ppp_prune)
        if len(keep) > self.ppp_capacity:
            keep = keep[np.argsort(-thinning[keep], kind='stable')[:self.ppp_capacity]]
        self.ppp_w, self.ppp_m, self.ppp_p = thinning[keep], means[keep], covs[keep]
        return e, new_means, new_covs

    def step(self, measurements, *, thresholds):
        """Update the analytic filter and report tracks passing caller thresholds."""
        return self._step(measurements, thresholds=thresholds)

    def _step(self, measurements, *, scorer=None, eta=0., thresholds=None):
        z = np.asarray(measurements, dtype=float).reshape(-1, 2)
        if not np.isfinite(z).all() or not 0 <= eta <= 1:
            raise ValueError('Invalid measurements or feedback strength')
        if thresholds is not None:
            on, hold = thresholds
            if not 0 <= hold <= on <= 1:
                raise ValueError('Report thresholds must satisfy 0 <= hold <= confirm <= 1')
        n, m = len(self.state_r), len(z)
        e, born_means, born_covs = self._update_ppp(z)
        prior_r = self.state_r * self.survival
        means, covs = self.motion.predict(self.mean, self.cov)
        pd, rows, cols, likes, updates, post_cov = self._measurement_branches(means, covs, z)
        miss = 1. - pd*self.gate_probability
        miss_evidence = 1. - prior_r + prior_r*miss
        ratios = np.zeros((n, m))
        ratios[rows, cols] = prior_r[rows]*likes / (miss_evidence[rows]*(self.clutter + e[cols]))
        beta0, beta, free, iterations, residual = bp_marginals(ratios, self.bp_max_iterations, self.bp_tolerance)
        # r=1 in the existing-track detection branch; a missed track can also be absent.
        old_r, old_means, old_covs = _grouped_moments(
            np.r_[np.arange(n), rows], np.r_[beta0 * prior_r*miss / miss_evidence, beta[rows, cols]],
            np.concatenate((means, updates)), np.concatenate((covs, post_cov)), n)
        new_r = free * e / (self.clutter + e)
        labels = np.r_[self.labels, np.arange(self.next_id, self.next_id + m)]
        self.next_id += m
        age = np.r_[self.age+1, np.ones(m, dtype=np.int64)]
        r = np.clip(np.r_[old_r, new_r], 0., 1.)
        mean = np.concatenate((old_means, born_means))
        cov = np.concatenate((old_covs, born_covs))
        old_count = np.bincount(rows, minlength=n)
        competing = np.bincount(cols, minlength=m)
        old_comp = np.bincount(rows, beta[rows, cols] * (competing[cols] - 1), minlength=n)
        def entropy_term(p):
            return -p * np.log(np.maximum(p, 1.e-300))
        old_entropy = entropy_term(beta0) + np.bincount(rows, entropy_term(beta[rows, cols]), minlength=n)
        entropy = np.r_[old_entropy, entropy_term(free)+entropy_term(1.-free)]
        config = self.feature_config
        features = np.column_stack((
            r, np.r_[self.raw_r, np.zeros(m)], np.minimum(age/config.age_scale, 1.),
            np.r_[np.zeros(n), np.ones(m)],
            np.r_[1.-beta0, e/(self.clutter+e)], entropy, np.log1p(np.r_[old_comp, competing]),
            np.r_[pd, self.pd_max*np.exp(-np.sum(born_means[:, [0, 2]]**2, axis=1)/self.scale**2)],
            np.log1p(np.sqrt(np.maximum(0., cov[:, 0, 0]+cov[:, 2, 2]))/config.position_spread_scale),
            np.full(n+m, m/config.measurement_count_scale),
            np.linalg.norm(mean[:, [1, 3]], axis=1)/config.speed_scale,
            np.log1p(np.r_[old_count, competing])))
        candidates = r >= self.prune
        r, labels, age = r[candidates], labels[candidates], age[candidates]
        features, mean, cov = features[candidates], mean[candidates], cov[candidates]
        q = r.copy() if scorer is None else np.asarray(scorer(features, labels, r), float)
        if q.shape != r.shape or not np.isfinite(q).all() or np.any((q < 0.) | (q > 1.)):
            raise ValueError('The scorer must return one finite probability per candidate')
        if eta == 0. or scorer is None:
            state = r.copy()
        elif eta == 1.:
            state = q.copy()
        else:
            def logit(p):
                v = np.clip(p, 1.e-6, 1.-1.e-6)
                return np.log(v) - np.log1p(-v)
            state = 1. / (1.+np.exp(-((1.-eta)*logit(r)+eta*logit(q))))
        kept = state >= self.prune
        if kept.sum() > self.cap:
            eligible = np.flatnonzero(kept)
            kept[eligible[np.argsort(-state[eligible], kind='stable')[self.cap:]]] = False
        out = np.zeros_like(kept)
        if thresholds is not None:
            out = kept & (q >= np.where(np.isin(labels, self.reported), hold, on))
        pos = mean[:, [0, 2]]
        self.mean, self.cov = mean[kept], cov[kept]
        self.raw_r, self.state_r = r[kept], state[kept]
        self.labels, self.age, self.reported = labels[kept], age[kept], labels[out]
        self.frame += 1
        return dict(features=features, labels=labels, r=r, q=q, positions=pos,
                    estimate=np.column_stack((pos[out], labels[out])), kept=kept, state_r=state,
                    ppp_expected=float(self.ppp_w.sum()), bp_iterations=iterations, bp_residual=residual,
                    association_consistency=float(np.max(np.abs(beta.sum(axis=0) + free - 1.), initial=0.)))
