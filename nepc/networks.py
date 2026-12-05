"""Trainable sequence networks and NumPy inference for NEPC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class FeatureNormalization:
    """Statistics estimated from training data and a caller-specified clip limit."""

    mean: np.ndarray
    scale: np.ndarray
    clip: float

    def __post_init__(self):
        mean = np.asarray(self.mean, dtype=np.float32)
        scale = np.asarray(self.scale, dtype=np.float32)
        if (mean.ndim != 1 or not len(mean) or scale.shape != mean.shape
                or not np.isfinite(mean).all() or not np.isfinite(scale).all()
                or np.any(scale <= 0)):
            raise ValueError("Normalization requires finite means and positive scales.")
        if not np.isfinite(self.clip) or self.clip <= 0:
            raise ValueError("The normalization clip limit must be finite and positive.")
        object.__setattr__(self, "mean", mean.copy())
        object.__setattr__(self, "scale", scale.copy())

    def transform(self, values):
        return np.clip((values - self.mean) / self.scale, -self.clip, self.clip)


def candidate_inputs(features, ids, analytical):
    """Append the analytical existence logit to each row of host features."""
    features = np.asarray(features, dtype=np.float32)
    ids = np.asarray(ids)
    analytical = np.asarray(analytical, dtype=np.float64)
    if features.ndim != 2 or ids.shape != (len(features),) or analytical.shape != ids.shape:
        raise ValueError("Features, IDs, and probabilities must have matching rows.")
    if ids.dtype.kind not in "iu":
        raise ValueError("Candidate IDs must be integers.")
    if (not np.isfinite(features).all() or not np.isfinite(analytical).all()
            or np.any((analytical < 0) | (analytical > 1))):
        raise ValueError("Features must be finite and probabilities must lie in [0, 1].")
    clipped = np.clip(analytical, 1e-6, 1 - 1e-6)
    anchor = (np.log(clipped) - np.log1p(-clipped)).astype(np.float32)
    return np.column_stack((features, anchor)), ids, anchor


def validate_correction(anchor_gain, residual_bound):
    if not 0 <= anchor_gain <= 1:
        raise ValueError("The anchor gain must lie in [0, 1].")
    if not np.isfinite(residual_bound) or residual_bound <= 0:
        raise ValueError("The residual bound must be finite and positive.")


class SequenceNetwork(nn.Module):
    """Shared causal encoder with the LMB or TOMB/P readout layout."""

    def __init__(self, family, architecture, *, input_dim, window, width, heads):
        super().__init__()
        if family not in ("lmb", "tombp"):
            raise ValueError("The host family must be 'lmb' or 'tombp'.")
        if architecture not in ("gru", "transformer"):
            raise ValueError("The architecture must be 'gru' or 'transformer'.")
        if any(not isinstance(size, (int, np.integer)) or size < 1 for size in (input_dim, window, width)):
            raise ValueError("Input dimension, window length, and width must be positive integers.")
        if architecture == "transformer" and (not isinstance(heads, (int, np.integer)) or heads < 1 or width % heads):
            raise ValueError("Transformer width must be divisible by the number of attention heads.")
        self.family = family
        self.architecture = architecture
        self.input_dim = int(input_dim)
        self.window = int(window)
        self.width = int(width)
        self.heads = heads
        if architecture == "gru":
            self.gru = nn.GRU(self.input_dim, self.width, batch_first=True)
        else:
            self.embed = nn.Linear(self.input_dim, self.width)
            self.position = nn.Parameter(torch.randn(self.window, self.width) * 0.02)
            self.norm1 = nn.LayerNorm(self.width)
            self.qkv = nn.Linear(self.width, 3 * self.width)
            self.out = nn.Linear(self.width, self.width)
            self.norm2 = nn.LayerNorm(self.width)
            self.ff1 = nn.Linear(self.width, 2 * self.width)
            self.ff2 = nn.Linear(2 * self.width, self.width)
        # The TOMB/P readout retains the auxiliary existence channel in its layout.
        self.head = nn.Linear(self.width, 1 if family == "lmb" else 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, sequence, last):
        batch, steps, _ = sequence.shape
        rows = torch.arange(batch, device=sequence.device)
        if self.architecture == "gru":
            state = self.gru(sequence)[0][rows, last]
        else:
            # In one causal attention layer only the final valid query is needed.
            tokens = self.embed(sequence) + self.position[:steps]
            query, key, value = self.qkv(self.norm1(tokens)).chunk(3, dim=-1)
            head_width = self.width // self.heads
            query = query[rows, last].reshape(batch, self.heads, head_width)
            key = key.reshape(batch, steps, self.heads, head_width)
            value = value.reshape_as(key)
            scores = (query[:, None] * key).sum(-1) / head_width ** 0.5
            blocked = torch.arange(steps, device=sequence.device)[None, :] > last[:, None]
            weights = scores.masked_fill(blocked[:, :, None], -torch.inf).softmax(dim=1)
            context = (weights[:, :, :, None] * value).sum(dim=1).reshape(batch, self.width)
            state = tokens[rows, last] + self.out(context)
            state = state + self.ff2(self.ff1(self.norm2(state)).tanh())
        return self.head(state)


def _sigmoid(logit):
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -80, 80)))


class OnlineScorer:
    """Run a snapshot of a trained network on contiguous per-candidate histories.

    Call once per scan, including scans with no candidates. Use a fresh scorer
    or call reset at each episode boundary. The LMB host uses an explicit
    report gain in logit space. The TOMB/P host blends the returned scores
    in its own readout and passes report_gain=None.
    """

    def __init__(self, model, normalization, *, anchor_gain, residual_bound, report_gain):
        validate_correction(anchor_gain, residual_bound)
        if normalization.mean.shape != (model.input_dim,):
            raise ValueError("The normalization dimension must equal the network input dimension.")
        if model.family == "lmb" and (report_gain is None or not 0 <= report_gain <= 1):
            raise ValueError("The LMB report gain must lie in [0, 1].")
        if model.family == "tombp" and report_gain is not None:
            raise ValueError("The TOMB/P tracker supplies the report gain.")
        self.family = model.family
        self.architecture = model.architecture
        self.input_dim = model.input_dim
        self.window = model.window
        self.heads = model.heads
        self.normalization = normalization
        self.anchor_gain = float(anchor_gain)
        self.residual_bound = float(residual_bound)
        self.report_gain = report_gain
        self._weights = {
            name: value.detach().cpu().numpy().astype(np.float32, copy=True)
            for name, value in model.state_dict().items()
        }
        if not all(np.isfinite(tensor).all() for tensor in self._weights.values()):
            raise ValueError("Network weights must be finite.")
        self._history = {}

    def reset(self):
        self._history.clear()

    def clear_except(self, ids):
        keep = set(ids)
        self._history = {identity: history for identity, history in self._history.items() if identity in keep}

    def _linear(self, x, key):
        return x @ self._weights[key + ".weight"].T + self._weights[key + ".bias"]

    def _normalize(self, x, key):
        centered = x - x.mean(axis=-1, keepdims=True)
        scaled = centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-5)
        return scaled * self._weights[key + ".weight"] + self._weights[key + ".bias"]

    def _gru(self, sequence, last):
        w = self._weights
        input_gates = sequence @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
        state = np.zeros((len(sequence), w["gru.weight_hh_l0"].shape[1]), dtype=np.float32)
        for step in range(sequence.shape[1]):
            hidden_gates = state @ w["gru.weight_hh_l0"].T + w["gru.bias_hh_l0"]
            input_reset, input_update, input_next = np.split(input_gates[:, step], 3, axis=1)
            hidden_reset, hidden_update, hidden_next = np.split(hidden_gates, 3, axis=1)
            reset = _sigmoid(input_reset + hidden_reset)
            update = _sigmoid(input_update + hidden_update)
            proposed = np.tanh(input_next + reset * hidden_next)
            state = np.where((last >= step)[:, None], proposed + update * (state - proposed), state)
        return state

    def _transformer(self, sequence, last):
        batch, steps, _ = sequence.shape
        rows = np.arange(batch)
        tokens = self._linear(sequence, "embed") + self._weights["position"][:steps]
        width = tokens.shape[-1]
        head_width = width // self.heads
        query, key, value = np.split(self._linear(self._normalize(tokens, "norm1"), "qkv"), 3, axis=-1)
        query = query[rows, last].reshape(batch, self.heads, head_width)
        key = key.reshape(batch, steps, self.heads, head_width)
        value = value.reshape(key.shape)
        scores = (query[:, None] * key).sum(-1) / head_width ** 0.5
        scores = np.where(np.arange(steps)[None, :, None] <= last[:, None, None], scores, -np.inf)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        context = (weights[:, :, :, None] * value).sum(axis=1).reshape(batch, width)
        state = tokens[rows, last] + self._linear(context, "out")
        return state + self._linear(np.tanh(self._linear(self._normalize(state, "norm2"), "ff1")), "ff2")

    def score(self, ids, features, analytical):
        inputs, ids, anchor = candidate_inputs(features, ids, analytical)
        if inputs.shape[1] != self.input_dim or len(set(ids.tolist())) != len(ids):
            raise ValueError("The input dimension must match and IDs must be unique within each scan.")
        if not len(ids):
            self.reset()
            return np.empty(0, dtype=np.float64)
        inputs = self.normalization.transform(inputs)
        # Only rows present in the previous scan may contribute to this history.
        self._history = {
            identity: (*self._history.get(identity, ()), row.copy())[-self.window:]
            for identity, row in zip(ids.tolist(), inputs)
        }
        history = list(self._history.values())
        last = np.array([len(rows) - 1 for rows in history], dtype=np.int64)
        sequence = np.zeros((len(inputs), int(last.max()) + 1, self.input_dim), dtype=np.float32)
        for i, rows in enumerate(history):
            sequence[i, :len(rows)] = rows
        state = self._gru(sequence, last) if self.architecture == "gru" else self._transformer(sequence, last)
        residual = np.tanh(self._linear(state, "head")[:, 0])
        if self.family == "lmb":
            if self.report_gain == 0:
                return np.asarray(analytical, dtype=np.float64).copy()
            anchor = anchor.astype(np.float64)
            corrected = self.anchor_gain * anchor + self.residual_bound * residual.astype(np.float64)
            return _sigmoid(anchor + self.report_gain * (corrected - anchor))
        corrected = self.anchor_gain * anchor + self.residual_bound * residual
        return _sigmoid(corrected.astype(np.float64))

    def __call__(self, features, ids, analytical):
        return self.score(ids, features, analytical)
