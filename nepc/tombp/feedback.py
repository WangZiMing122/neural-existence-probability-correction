"""NEPC reporting and partial log-odds feedback for TOMB/P."""

from __future__ import annotations

import numpy as np

from .filter import TOMBFeatureConfig, TOMBParameters, TOMBTracker
from .sequence_features import SequenceTracker


_STATE_FIELDS = (
    'mean', 'cov', 'raw_r', 'state_r', 'labels', 'age', 'reported',
    'ppp_w', 'ppp_m', 'ppp_p', 'next_id', 'frame',
)
_MEMORY_FIELDS = (
    '_previous_distance', '_previous_old_valid', '_empty_streak', '_ema',
    '_existence_ema', '_detection_ema', '_since_hit',
)


def _logit(probabilities):
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1.e-6, 1. - 1.e-6)
    return (np.log(clipped) - np.log1p(-clipped)).astype(np.float32)


def _analytic_kept(probabilities, capacity):
    """Return the stable analytic capacity mask after probability prefiltering."""
    kept = np.ones(len(probabilities), dtype=bool)
    if len(probabilities) > capacity:
        kept[np.argsort(-probabilities, kind='stable')[capacity:]] = False
    return kept


class _Preview(SequenceTracker):
    def __init__(self, parameters, *, feature_config):
        super().__init__(parameters, feature_config=feature_config)
        self.analytic_cap = self.cap
        # Keep each prefiltered candidate's state until neural scoring is complete.
        self.cap = np.iinfo(np.int64).max

    def _neighbors(self, base, velocity, gates, ema):
        reference = base | {'kept': _analytic_kept(base['r'], self.analytic_cap)}
        return super()._neighbors(reference, velocity, gates, ema)

    def _update_ppp(self, measurements):
        self.ppp_update = super()._update_ppp(measurements)
        return self.ppp_update


class _Commit(TOMBTracker):
    """Commit the state using the same PPP and EKF branches used for scoring."""

    def __init__(self, parameters, preview, *, feature_config):
        super().__init__(parameters, feature_config=feature_config)
        self.preview = preview

    def _update_ppp(self, measurements):
        self.ppp_w, self.ppp_m, self.ppp_p = self.preview.ppp_w, self.preview.ppp_m, self.preview.ppp_p
        return self.preview.ppp_update

    def _measurement_branches(self, means, covs, measurements):
        return self.preview._old_branches[2:]


class FeedbackTracker:
    """Apply GRU or Transformer probabilities from a caller-provided scorer.

    The scorer receives (features, labels, r) and returns one probability per
    candidate. A scorer of None uses the analytic score and recursion, while
    still exposing sequence features for initial supervised training.
    """

    def __init__(self, parameters: TOMBParameters, scorer, report_gain, thresholds, *,
                 feature_config: TOMBFeatureConfig):
        if not np.isfinite(report_gain) or not 0. <= report_gain <= 1.:
            raise ValueError('Report gain must be in [0, 1]')
        if len(thresholds) != 2 or not 0. <= thresholds[1] <= thresholds[0] <= 1.:
            raise ValueError('Report thresholds must satisfy 0 <= hold <= confirm <= 1')
        self.preview = _Preview(parameters, feature_config=feature_config)
        self.state = _Commit(parameters, self.preview, feature_config=feature_config)
        self.scorer = scorer
        self.gain = float(report_gain)
        self.thresholds = tuple(thresholds)

    def step(self, measurements, eta):
        """Update the tracker and return aligned scores, features and report masks."""
        if not np.isfinite(eta) or not 0. <= eta <= 1.:
            raise ValueError('Feedback strength must be in [0, 1]')
        view, state = self.preview, self.state
        for field in _STATE_FIELDS:
            setattr(view, field, getattr(state, field))
        out = view.step(measurements)
        r, labels = out['r'], out['labels']
        features = out['sequence_features']
        q_raw = r.copy() if self.scorer is None else np.asarray(self.scorer(features, labels, r), float)
        if q_raw.shape != r.shape or not np.isfinite(q_raw).all() or np.any((q_raw < 0.) | (q_raw > 1.)):
            raise ValueError('The scorer must return one finite probability per candidate')
        q = r.copy()
        if self.gain and self.scorer is not None:
            logits = (1. - self.gain) * _logit(r) + self.gain * _logit(q_raw)
            q = 1. / (1. + np.exp(-np.clip(logits, -80, 80)))
        analytic = _analytic_kept(r, state.cap)
        if eta > 0. and self.scorer is not None:
            def scores(original, ids, raw):
                if not (np.array_equal(ids, labels) and np.array_equal(raw, r)
                        and np.array_equal(original, out['features'])):
                    raise RuntimeError('Preview and commit produced different analytic candidates')
                return q

            committed = state._step(measurements, scorer=scores, eta=eta, thresholds=self.thresholds)
            kept, state_r = committed['kept'], committed['state_r']
        else:
            # Reuse the analytic state and only update the reported identities.
            kept, state_r = analytic, r
            previous = state.reported
            state.mean, state.cov = view.mean[kept], view.cov[kept]
            state.raw_r, state.state_r = r[kept], r[kept]
            state.labels, state.age = labels[kept], view.age[kept]
            state.next_id, state.frame = view.next_id, view.frame
            state.ppp_w, state.ppp_m, state.ppp_p = view.ppp_w, view.ppp_m, view.ppp_p
            on, hold = self.thresholds
            state.reported = labels[kept & (q >= np.where(np.isin(labels, previous), hold, on))]
        for field in _MEMORY_FIELDS:
            setattr(view, field, getattr(view, field)[kept])
        positions = out['positions']
        reported = np.isin(labels, state.reported)
        return dict(
            features=features, labels=labels, r=r, q=q, q_raw=q_raw, positions=positions,
            kept=kept, state_r=state_r, analytic_kept=analytic, reported=reported,
            estimate=np.column_stack((positions[reported], labels[reported])),
        )
