"""Joint association marginals from gated components and Gibbs hypotheses."""
import math

import numpy as np
from numba import njit


def connected_groups(gates):
    """Return the track components induced by shared gated measurements."""
    parent = list(range(len(gates)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    owners = {}
    for index, gate in enumerate(gates):
        for measurement in gate:
            owner = owners.setdefault(int(measurement), index)
            parent[find(index)] = find(owner)
    groups = {}
    for index in range(len(gates)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


@njit
def _gibbs_hypotheses(cost, uniforms, max_hypotheses, burn):
    """Sample absence, missed detection, and injective measurement assignments."""
    n_tracks, n_choices = cost.shape
    assignment = np.zeros(n_tracks, dtype=np.int64)
    assigned = np.zeros(n_choices - 2, dtype=np.int64)
    hypotheses = np.zeros((max_hypotheses, n_tracks), dtype=np.int64)
    log_weights = np.zeros(max_hypotheses)
    probabilities = np.zeros(n_choices)
    count = 0
    for sweep in range(len(uniforms)):
        for i in range(n_tracks):
            old = assignment[i]
            if old >= 2:
                assigned[old - 2] = 0
            total = 0.0
            for j in range(n_choices):
                value = cost[i, j]
                if j >= 2 and assigned[j - 2] != 0:
                    value = 0.0
                probabilities[j] = value
                total += value
            threshold = uniforms[sweep, i] * total
            cumulative = 0.0
            choice = 0
            for j in range(n_choices):
                cumulative += probabilities[j]
                if probabilities[j] > 0 and cumulative >= threshold:
                    choice = j
                    break
            assignment[i] = choice
            if choice >= 2:
                assigned[choice - 2] = 1
        if sweep < burn:
            continue
        duplicate = False
        for h in range(count):
            same = True
            for i in range(n_tracks):
                if hypotheses[h, i] != assignment[i]:
                    same = False
                    break
            if same:
                duplicate = True
                break
        if duplicate:
            continue
        for i in range(n_tracks):
            hypotheses[count, i] = assignment[i]
            log_weights[count] += math.log(max(cost[i, assignment[i]], 1e-300))
        count += 1
        if count == max_hypotheses:
            break
    return hypotheses[:count], log_weights[:count]


def association_marginals(cost, rng, max_hypotheses, burn, sweeps, prune_threshold):
    """Return truncated joint posterior marginals with measurement exclusivity."""
    marginal = np.zeros_like(cost)
    if len(cost) == 1:
        selected = np.argsort(cost[0])[::-1][:max_hypotheses]
        normalized = cost[0, selected] / np.sum(cost[0, selected])
        retained = normalized >= prune_threshold
        if not np.any(retained):
            retained[np.argmax(normalized)] = True
        selected = selected[retained]
        marginal[0, selected] = cost[0, selected] / np.sum(cost[0, selected])
        return marginal
    hypotheses, log_weights = _gibbs_hypotheses(
        np.ascontiguousarray(cost), rng.random((sweeps, len(cost))), max_hypotheses, burn,
    )
    weights = np.exp(log_weights - np.max(log_weights))
    weights /= weights.sum()
    retained = weights >= prune_threshold
    if not np.any(retained):
        retained[np.argmax(weights)] = True
    weights = weights[retained]
    weights /= weights.sum()
    tracks = np.arange(len(cost))
    for hypothesis, weight in zip(hypotheses[retained], weights):
        marginal[tracks, hypothesis] += weight
    return marginal
