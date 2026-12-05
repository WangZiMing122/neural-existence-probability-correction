"""Track caller-provided measurement sequences with a locally trained model."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import torch

from nepc.lmb import HysteresisExtractor, LMBTracker
from nepc.networks import FeatureNormalization, OnlineScorer, SequenceNetwork
from nepc.tombp import FeedbackTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path, help="Your Python input and settings file")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Model saved by train.py")
    parser.add_argument("--family", required=True, choices=("lmb", "tombp"))
    parser.add_argument("--architecture", required=True, choices=("gru", "transformer"))
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    network = checkpoint["network"]
    if (network["family"], network["architecture"]) != (args.family, args.architecture):
        parser.error("The checkpoint does not match the selected family and architecture.")
    model = SequenceNetwork(**network)
    model.load_state_dict(checkpoint["state_dict"])
    normalization = FeatureNormalization(**checkpoint["normalization"])

    case = run_path(str(args.case))
    is_lmb = args.family == "lmb"
    scorer = OnlineScorer(model, normalization, **checkpoint["correction"],
                          report_gain=case["report_gain"] if is_lmb else None)
    eta = case["writeback_strength"]
    for episode_id, scans in case["episodes"]():
        scorer.reset()
        if is_lmb:
            tracker = LMBTracker(**case["tracker_options"], corrector=scorer)
            confirm, retain = case["thresholds"]
            extractor = HysteresisExtractor(upper=confirm, lower=retain)
        else:
            tracker = FeedbackTracker(**case["tracker_options"], scorer=scorer)

        for scan, measurements in enumerate(scans):
            if is_lmb:
                result = tracker.step(measurements, writeback=eta)
                positions, ids = extractor.update(result["track_id"], result["r"], result["positions"])
            else:
                result = tracker.step(measurements, eta)
                reported = result["reported"]
                positions, ids = result["positions"][reported], result["labels"][reported]
            print(json.dumps({"episode_id": episode_id, "scan": scan, "track_id": ids.tolist(),
                              "positions": positions.tolist()}, allow_nan=False))


if __name__ == "__main__":
    main()
