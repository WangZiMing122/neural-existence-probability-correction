"""Read-only TOMB/P innovation and neighbor features."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .filter import FEATURE_NAMES as BASE_NAMES, TOMBTracker


INNOVATION_NAMES = (
    'existing_gate_valid', 'first_detection_ppp_gate_valid', 'no_gate',
    'min_gate_normalized_innovation', 'evidence_mean_gate_normalized_innovation',
    'strongest_edge_bearing_residual_std', 'strongest_edge_range_residual_std',
    'strongest_edge_evidence_share', 'old_innovation_trend_valid',
    'old_innovation_change', 'normalized_prior_consecutive_empty_gates',
)
NEIGHBOR_NAMES = (
    'nearest_retained_valid', 'normalized_nearest_dx', 'normalized_nearest_dy',
    'normalized_nearest_dvx', 'normalized_nearest_dvy', 'nearest_r', 'normalized_nearest_age',
    'nearest_support', 'nearest_support_ema', 'nearest_shares_measurement_gate',
    'log1p_other_retained_in_neighborhood',
)
FEATURE_NAMES = (*BASE_NAMES, *INNOVATION_NAMES, *NEIGHBOR_NAMES)
BASE_SLICE = slice(0, len(BASE_NAMES))
INNOVATION_SLICE = slice(len(BASE_NAMES), len(BASE_NAMES) + len(INNOVATION_NAMES))
NEIGHBOR_SLICE = slice(INNOVATION_SLICE.stop, len(FEATURE_NAMES))


def _summarize_edges(group, weight, db, dr, scaled_distance, size):
    """Summarize each group using local evidence, with stable strongest-edge ties."""
    out = np.zeros((size, 5), dtype=float)
    positive = weight > 0
    group, weight = group[positive], weight[positive]
    if not len(group):
        return out, np.zeros(size, dtype=bool)
    distance = scaled_distance[positive]
    total = np.bincount(group, weights=weight, minlength=size)
    valid = total > 0.
    divisor = np.where(valid, total, 1.)
    minimum = np.full(size, np.inf)
    np.minimum.at(minimum, group, distance)
    out[valid, 0] = minimum[valid]
    out[:, 1] = np.bincount(group, weights=weight * distance, minlength=size) / divisor
    strongest = np.zeros(size)
    np.maximum.at(strongest, group, weight)
    ties = np.flatnonzero(weight == strongest[group])
    first = np.full(size, len(weight))
    np.minimum.at(first, group[ties], ties)
    out[valid, 2] = db[positive][first[valid]]
    out[valid, 3] = dr[positive][first[valid]]
    out[:, 4] = strongest / divisor
    return out, valid


def _innovations(means, covs, z, rows, cols, R, gate):
    """Evaluate standardized innovations on the EKF-gated edges."""
    x, y = means[:, 0], means[:, 2]
    r2 = np.maximum(x*x+y*y, 1.e-8)
    radius = np.sqrt(r2)
    # Only the position columns of the measurement Jacobian are nonzero.
    xx, xy, yy = covs[:, 0, 0], covs[:, 0, 2], covs[:, 2, 2]
    hx, hy, gx, gy = -y/r2, x/r2, x/radius, y/radius
    sbb = hx*hx*xx + 2*hx*hy*xy + hy*hy*yy + R[0, 0]
    srr = gx*gx*xx + 2*gx*gy*xy + gy*gy*yy + R[1, 1]
    sbr = hx*gx*xx + (hx*gy+hy*gx)*xy + hy*gy*yy + R[0, 1]
    det = (sbb*srr - sbr*sbr)[rows]
    b = (z[cols, 0] - np.arctan2(y, x)[rows] + np.pi) % (2*np.pi) - np.pi
    r = z[cols, 1] - radius[rows]
    nis = (srr[rows]*b*b - 2.*sbr[rows]*b*r + sbb[rows]*r*r) / det
    return b/np.sqrt(sbb[rows]), r/np.sqrt(srr[rows]), np.sqrt(np.maximum(0., nis)/gate)


class ReportTracker(TOMBTracker):
    """Observe gated evidence for PPP birth and existing tracks during the update."""

    def __init__(self, parameters, *, feature_config):
        super().__init__(parameters, feature_config=feature_config)
        self._inside_ppp = False
        self._previous_distance = np.empty(0)
        self._previous_old_valid = np.empty(0, dtype=bool)
        self._empty_streak = np.empty(0)
        self._ema = np.empty(0)

    def _measurement_branches(self, means, covs, z):
        original = super()._measurement_branches(means, covs, z)
        _, rows, cols, likes, _, _ = original
        values = _innovations(means, covs, z, rows, cols, self.R, self.gate)
        if self._inside_ppp:
            # Group first-detection evidence by measurement, weighted by PPP intensity.
            self._birth_summary = _summarize_edges(
                cols, self._ppp_prior_w[rows]*likes, *values, len(z))
        else:
            # Summarize the local evidence for each existing track.
            self._old_summary = _summarize_edges(rows, likes, *values, len(means))
            self._old_velocity = means[:, [1, 3]]
            self._gated_rows, self._gated_columns = rows, cols
        return original

    def _update_ppp(self, z):
        birth_weights = self._birth_intensity()[0]
        self._ppp_prior_w = np.r_[self.ppp_w*self.survival, birth_weights]
        self._inside_ppp = True
        try:
            values = super()._update_ppp(z)
        finally:
            self._inside_ppp = False
        self._born_velocity = values[1][:, [1, 3]]
        return values

    def _neighbors(self, base, velocity, gates, ema):
        """Find the nearest retained track, excluding the candidate itself."""
        pos, kept = base['positions'], np.flatnonzero(base['kept'])
        out = np.zeros((len(pos), len(NEIGHBOR_NAMES)))
        if not len(kept):
            return out
        tree = cKDTree(pos[kept])
        # The nearest retained point can be the query point itself.
        _, idx = tree.query(pos, k=2)
        source = np.arange(len(pos))
        local = np.where(kept[idx[:, 0]] == source, idx[:, 1], idx[:, 0])
        valid = local < len(kept)
        i, j = source[valid], kept[local[valid]]
        config = self.feature_config
        out[i, 0] = 1.
        out[i, 1:3] = (pos[j] - pos[i])/config.neighbor_position_scale
        # Use the predicted velocity or the conditional first-detection velocity.
        out[i, 3:5] = (velocity[j] - velocity[i])/config.neighbor_velocity_scale
        out[i, 5] = base['r'][j]
        out[i, 6] = base['features'][j, 2]
        out[i, 7] = base['features'][j, 4]
        out[i, 8] = ema[j]
        out[i, 9] = np.any(gates[i] & gates[j], axis=1)
        counts = tree.query_ball_point(pos, config.neighbor_radius, return_length=True) - base['kept']
        out[:, 10] = np.log1p(counts)
        return out

    def step(self, measurements):
        z = np.asarray(measurements, dtype=float).reshape(-1, 2)
        before = self.labels
        all_ids = np.r_[before, np.arange(self.next_id, self.next_id+len(z))]
        base = super()._step(z)
        # Persistent IDs align candidate rows with the gated-edge summaries.
        ids = np.searchsorted(all_ids, base['labels'])
        if not np.array_equal(all_ids[ids], base['labels']):
            raise RuntimeError('Candidate IDs and EKF gate rows are misaligned')
        n = len(before)
        old, old_valid = self._old_summary
        birth, born_valid = self._birth_summary
        values = np.concatenate((old, birth))[ids]
        is_old = ids < n
        valid = np.r_[old_valid, born_valid][ids]
        trend_valid = np.r_[old_valid & self._previous_old_valid, np.zeros(len(z), bool)][ids]
        change = np.r_[old[:, 1] - self._previous_distance, np.zeros(len(z))][ids]
        prior_empty = np.r_[self._empty_streak, np.zeros(len(z))][ids]
        config = self.feature_config
        innovation = np.column_stack((is_old & valid, ~is_old & valid, ~valid, values,
                                      trend_valid, np.where(trend_valid, change, 0.),
                                      np.minimum(prior_empty/config.empty_gate_history_scale, 1.)))
        support = base['features'][:, 4]
        previous = np.r_[self._ema, np.zeros(len(z))][ids]
        ema = np.where(is_old, config.support_ema_gain*support + (1.-config.support_ema_gain)*previous, support)
        velocity = np.concatenate((self._old_velocity, self._born_velocity))[ids]
        gates = np.zeros((len(all_ids), len(z)), dtype=bool)
        gates[self._gated_rows, self._gated_columns] = True
        gates[n + np.arange(len(z)), np.arange(len(z))] = True
        neighbor = self._neighbors(base, velocity, gates[ids], ema)
        base['extended_features'] = np.column_stack((base['features'], innovation, neighbor))
        kept = base['kept']
        self._previous_distance = values[kept, 1]
        self._previous_old_valid = (is_old & valid)[kept]
        self._empty_streak = np.where(valid, 0., prior_empty+1.)[kept]
        self._ema = ema[kept]
        return base
