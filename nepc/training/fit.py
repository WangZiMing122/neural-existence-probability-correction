"""Optimize a NEPC sequence network on observed or closed-loop windows."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ..networks import validate_correction


def _batch_indices(size, count, rng):
    """Join shuffled epochs when a batch straddles an epoch boundary."""
    population = rng.permutation(size)
    offset = 0
    while True:
        indices = np.empty(count, dtype=np.int64)
        filled = 0
        while filled < count:
            take = min(count - filled, size - offset)
            indices[filled:filled + take] = population[offset:offset + take]
            filled += take
            offset += take
            if offset == size:
                population = rng.permutation(size)
                offset = 0
        yield indices


def _training_bank(batch, model, normalization, device):
    if not len(batch) or batch.windows.shape[1:] != (model.window, model.input_dim):
        raise ValueError("Training windows must be nonempty and match the network shape.")
    if normalization.mean.shape != (model.input_dim,):
        raise ValueError("The normalization dimension must equal the network input dimension.")
    average_weight = batch.weight.mean(dtype=np.float64)
    if not average_weight > 0:
        raise ValueError("A training pool must contain a positive sample weight.")
    parts = (normalization.transform(batch.windows), batch.last, batch.anchor,
             batch.target, batch.weight / average_weight)
    return tuple(torch.as_tensor(part, device=device) for part in parts)


def fit(model, batch, *, normalization, anchor_gain, residual_bound, steps, batch_size,
        learning_rate, weight_decay, gradient_clip, seed, device, feedback=None,
        feedback_batch_size=None, pool_device=None):
    """Update the supplied network and return the loss for each optimizer step.

    For closed-loop fine-tuning supply a feedback pool and the number of its
    samples per batch. Each pool's weights are normalized independently. Reuse
    the static-episode normalization when continuing from a trained model.
    The caller constructs the network, provides supervision, and saves its state.
    """
    validate_correction(anchor_gain, residual_bound)
    if any(not isinstance(count, (int, np.integer)) or count < 1 for count in (steps, batch_size)):
        raise ValueError("Step and batch counts must be positive integers.")
    if not np.isfinite([learning_rate, weight_decay, gradient_clip]).all():
        raise ValueError("Optimizer settings must be finite.")
    if learning_rate <= 0 or weight_decay < 0 or gradient_clip <= 0:
        raise ValueError("Learning rate and gradient clip must be positive and weight decay nonnegative.")
    if feedback is not None:
        if not isinstance(feedback_batch_size, (int, np.integer)) or not 0 < feedback_batch_size < batch_size:
            raise ValueError("Set the number of feedback samples, leaving room for static samples.")
        pools = (batch, feedback)
        counts = (batch_size - feedback_batch_size, feedback_batch_size)
    else:
        if feedback_batch_size is not None:
            raise ValueError("Provide a feedback pool when setting the feedback sample count.")
        pools = (batch,)
        counts = (batch_size,)

    device = torch.device(device)
    resident = torch.device("cpu" if pool_device is None else pool_device)
    banks = [_training_bank(pool, model, normalization, resident) for pool in pools]
    seeds = np.random.SeedSequence(seed).spawn(len(pools))
    streams = [_batch_indices(len(pool), count, np.random.default_rng(stream_seed))
               for pool, count, stream_seed in zip(pools, counts, seeds)]
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history = []
    for _ in range(steps):
        packs = []
        for bank, stream in zip(banks, streams):
            rows = torch.as_tensor(next(stream), device=resident)
            packs.append(tuple(array[rows].to(device) for array in bank))
        windows, last, anchor, target, weight = (
            torch.cat(parts, dim=0) for parts in zip(*packs)
        )
        optimizer.zero_grad(set_to_none=True)
        residual = model(windows, last)[:, 0].tanh()
        logits = anchor_gain * anchor + residual_bound * residual
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
        optimizer.step()
        history.append(loss.item())
    return history
