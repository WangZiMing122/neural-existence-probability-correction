"""Causal TOMB/P features from association, branch spread and track history."""

from __future__ import annotations

import numpy as np

from .filter import bp_marginals
from .report_features import FEATURE_NAMES as REPORT_NAMES, ReportTracker


EXTRA_NAMES = (
    'pivot_measurement_valid', 'pivot_self_assignment', 'pivot_largest_rival_assignment',
    'normalized_pivot_rival_age', 'pivot_rival_first_detection', 'pivot_clutter_probability',
    'pivot_explanation_entropy', 'between_branch_position_trace_fraction',
    'log1p_normalized_between_branch_velocity_std', 'log1p_normalized_pivot_rival_distance',
    'prior_existence_ema', 'prior_detection_mass_ema',
    'normalized_prior_scans_since_detection', 'detection_given_existence',
)
FEATURE_NAMES = (*REPORT_NAMES, *EXTRA_NAMES)
EXTRA_SLICE = slice(len(REPORT_NAMES), len(FEATURE_NAMES))


def _branch_spread(groups, weights, means, covariances, size, velocity_scale):
    """Measure between-branch spread, weighted by existence mass."""
    mass = np.bincount(groups, weights, minlength=size)
    denom = np.where(mass > 0, mass, 1.)
    center = np.zeros((size, means.shape[1]))
    np.add.at(center, groups, weights[:, None]*means)
    center /= denom[:, None]
    diff = means - center[groups]
    between_p = np.bincount(groups, weights*(diff[:, 0]**2 + diff[:, 2]**2), minlength=size)
    within_p = np.bincount(groups, weights*(covariances[:, 0, 0] + covariances[:, 2, 2]), minlength=size)
    between_v = np.bincount(groups, weights*(diff[:, 1]**2 + diff[:, 3]**2), minlength=size)
    fraction = np.divide(between_p, np.maximum(between_p+within_p, 1.e-300))
    return center[:, [0, 2]], fraction, np.log1p(np.sqrt(between_v/denom)/velocity_scale)


def _pivot_competition(beta, free, e, clutter, ages, centroids, config):
    """Summarize competing explanations at each track's best-associated measurement."""
    n, m = beta.shape
    features = np.zeros((n+m, 8))
    if not m:
        return features
    j_all = np.arange(m)
    i_old, j_old = np.nonzero(beta)
    birth = free * e/(e+clutter)
    background = free * clutter/(e+clutter)
    tracks = np.r_[i_old, n+j_all]
    columns = np.r_[j_old, j_all]
    prob = np.r_[beta[i_old, j_old], birth]
    # Break ties by track index. A negative rival index denotes no alternative.
    order = np.lexsort((tracks, -prob, columns))
    count = np.bincount(columns, minlength=m)
    start = np.cumsum(count)-count
    first, second = order[start], np.full(m, -1, dtype=int)
    several = count > 1
    second[several] = order[start[several]+1]
    pivot = np.r_[np.argmax(beta, axis=1), j_all]
    own = np.r_[beta[np.arange(n), pivot[:n]], birth]
    valid = own > 0.
    rival = np.where(tracks[first[pivot]] == np.arange(n+m), second[pivot], first[pivot])
    rival_valid = valid & (rival >= 0) & (prob[rival] > 0.)
    rival_track = tracks[rival[rival_valid]]
    def entropy_term(x):
        return -x*np.log(np.maximum(x, 1.e-300))
    entropy = entropy_term(background) + np.bincount(columns, entropy_term(prob), minlength=m)
    features[:, 0] = valid
    features[:, 1] = own
    features[rival_valid, 2] = prob[rival[rival_valid]]
    features[rival_valid, 3] = np.minimum(ages[rival_track]/config.age_scale, 1.)
    features[rival_valid, 4] = rival_track >= n
    features[valid, 5] = background[pivot[valid]]
    features[valid, 6] = entropy[pivot[valid]]
    separation = np.linalg.norm(centroids[rival_valid]-centroids[rival_track], axis=1)
    features[rival_valid, 7] = np.log1p(separation/config.rival_distance_scale)
    return features


class SequenceTracker(ReportTracker):
    def __init__(self, parameters, *, feature_config):
        super().__init__(parameters, feature_config=feature_config)
        self._existence_ema = np.empty(0)
        self._detection_ema = np.empty(0)
        self._since_hit = np.empty(0)

    def _measurement_branches(self, means, covs, z):
        result = super()._measurement_branches(means, covs, z)
        pd, rows, cols, likes, updates, post_cov = result
        if self._inside_ppp:
            weight = self._ppp_prior_w[rows]*likes
            self._birth_spread = _branch_spread(
                cols, weight, updates, post_cov, len(z), self.feature_config.branch_velocity_scale)
        else:
            self._old_branches = (means, covs, pd, rows, cols, likes, updates, post_cov)
        return result

    def _update_ppp(self, z):
        result = super()._update_ppp(z)
        self._e = result[0]
        return result

    def step(self, measurements):
        z = np.asarray(measurements, dtype=float).reshape(-1, 2)
        n, m = len(self.labels), len(z)
        labels = np.r_[self.labels, np.arange(self.next_id, self.next_id+m)]
        age = np.r_[self.age+1, np.ones(m)]
        prior = self.state_r*self.survival
        out = super().step(z)
        means, covs, pd, rows, cols, likes, updates, post_cov = self._old_branches
        miss = 1.-pd*self.gate_probability
        miss_evidence = 1.-prior+prior*miss
        ratio = np.zeros((n, m))
        ratio[rows, cols] = prior[rows]*likes / (miss_evidence[rows]*(self.clutter+self._e[cols]))
        # Reuse the analytic BP equations to recover marginals for feature extraction.
        beta0, beta, free, _, _ = bp_marginals(ratio, self.bp_max_iterations, self.bp_tolerance)
        old_missed_mass = beta0*prior*miss/miss_evidence
        det = beta.sum(axis=1)
        new_r = free*self._e/(self.clutter+self._e)
        config = self.feature_config
        old_pos, old_var, old_vel = _branch_spread(
            np.r_[np.arange(n), rows], np.r_[old_missed_mass, beta[rows, cols]],
            np.concatenate((means, updates)), np.concatenate((covs, post_cov)), n, config.branch_velocity_scale)
        new_pos, new_var, new_vel = self._birth_spread
        competition = _pivot_competition(beta, free, self._e, self.clutter, age,
                                        np.concatenate((old_pos,new_pos)), config)
        keep_row = np.searchsorted(labels, out['labels'])
        r = out['r']
        hits = np.r_[det, new_r][keep_row]
        past_r = np.r_[self._existence_ema, np.zeros(m)][keep_row]
        past_hit = np.r_[self._detection_ema, np.zeros(m)][keep_row]
        past_since = np.r_[self._since_hit, np.full(m, config.time_since_detection_cap)][keep_row]
        extra = np.column_stack((competition[keep_row, :7], np.r_[old_var, new_var][keep_row],
                                 np.r_[old_vel, new_vel][keep_row], competition[keep_row, 7],
                                 past_r, past_hit, past_since/config.time_since_detection_cap,
                                 np.clip(hits/r, 0., 1.)))
        out['sequence_features'] = np.column_stack((out['extended_features'], extra))
        retained = out['kept']
        is_old = keep_row < n
        self._existence_ema = np.where(is_old, past_r + (r-past_r)/config.existence_memory, r)[retained]
        self._detection_ema = np.where(is_old, past_hit + (hits-past_hit)/config.detection_memory, hits)[retained]
        self._since_hit = np.where(
            hits >= config.detection_recency_probability, 0.,
            np.minimum(config.time_since_detection_cap, past_since+1.))[retained]
        return out
