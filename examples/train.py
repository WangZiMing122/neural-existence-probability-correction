"""Train an NEPC model on measurement sequences and labels supplied by the caller."""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch

from nepc import lmb, tombp
from nepc.networks import OnlineScorer, SequenceNetwork
from nepc.replay import replay_episode
from nepc.training import concatenate_batches, fit, fit_normalization, windows_from_candidates


def collect_windows(case, family, window, rng, *, scorer, strength, probability):
    batches = []
    for episode_id, scans in case["episodes"]():
        if scorer is not None:
            scorer.reset()
        options = case["tracker_options"]
        if family == "lmb":
            tracker = lmb.LMBTracker(**options, corrector=scorer)
        else:
            tracker = tombp.FeedbackTracker(**options, scorer=scorer)
        rows = replay_episode(
            tracker, scans, family=family, writeback_strength=strength,
            writeback_probability=probability, rng=rng,
        )
        if len(rows.track_ids):
            target, weight = case["supervise"](episode_id, rows)
            batches.append(windows_from_candidates(
                rows.features, rows.track_ids, rows.analytical_r, rows.scan_indices,
                target, weight, window=window,
            ))
    if not batches:
        raise ValueError("The supplied episodes did not produce any training candidates.")
    return concatenate_batches(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Your Python case file")
    parser.add_argument("--family", choices=("lmb", "tombp"), required=True)
    parser.add_argument("--architecture", choices=("gru", "transformer"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint output path")
    args = parser.parse_args()

    case = runpy.run_path(str(args.case))
    optimizer = case["optimizer_options"]
    seed = int(optimizer["seed"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    feature_names = lmb.FEATURE_NAMES if args.family == "lmb" else tombp.FEATURE_NAMES
    network = dict(case["network_options"], family=args.family,
                   architecture=args.architecture, input_dim=len(feature_names) + 1)
    model = SequenceNetwork(**network)
    correction = {name: float(case["correction_options"][name])
                  for name in ("anchor_gain", "residual_bound")}

    static = collect_windows(case, args.family, model.window, rng,
                             scorer=None, strength=0.0, probability=0.0)
    normalization = fit_normalization(static, **case["normalization_options"])
    losses = fit(model, static, normalization=normalization, **correction, **optimizer)
    print(f"Initial training loss {losses[-1]:.6g}")

    for index, settings in enumerate(case.get("feedback_rounds", ()), 1):
        scorer = OnlineScorer(
            model, normalization, **correction,
            report_gain=case["report_gain"] if args.family == "lmb" else None,
        )
        feedback = collect_windows(
            case, args.family, model.window, rng, scorer=scorer,
            strength=settings["writeback_strength"],
            probability=settings["writeback_probability"],
        )
        losses = fit(
            model, static, normalization=normalization, **correction, **optimizer,
            feedback=feedback, feedback_batch_size=settings["feedback_batch_size"],
        )
        print(f"Feedback round {index} loss {losses[-1]:.6g}")

    torch.save({
        "network": dict(family=model.family, architecture=model.architecture,
                        input_dim=model.input_dim, window=model.window,
                        width=model.width, heads=int(model.heads) if model.heads is not None else None),
        "state_dict": model.cpu().state_dict(),
        "normalization": dict(mean=normalization.mean.tolist(), scale=normalization.scale.tolist(),
                              clip=float(normalization.clip)),
        "correction": correction,
    }, args.output)


if __name__ == "__main__":
    main()
