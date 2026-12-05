"""LMB track reporting with caller-supplied existence thresholds."""
import numpy as np


class HysteresisExtractor:
    def __init__(self, *, upper, lower):
        if not 0 <= lower <= upper <= 1:
            raise ValueError("require 0 <= lower <= upper <= 1")
        self.upper = float(upper)
        self.lower = float(lower)
        self.reset()

    def reset(self):
        self._confirmed = set()

    def update(self, track_ids, probabilities, positions):
        """Return reported positions and IDs for the current scan."""
        ids = np.asarray(track_ids)
        probabilities = np.asarray(probabilities, dtype=float)
        positions = np.asarray(positions, dtype=float)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
            raise ValueError("track_ids must contain unique integers")
        if probabilities.shape != ids.shape or positions.shape != (len(ids), 2):
            raise ValueError("track_ids, probabilities, and positions must be aligned")
        if not np.all((probabilities >= 0) & (probabilities <= 1)) or not np.isfinite(positions).all():
            raise ValueError("report probabilities must be in [0, 1] and positions must be finite")
        previously_confirmed = np.isin(ids, list(self._confirmed))
        reported = (probabilities >= self.upper) | (previously_confirmed & (probabilities >= self.lower))
        self._confirmed = set(ids[reported])
        return positions[reported], ids[reported]
