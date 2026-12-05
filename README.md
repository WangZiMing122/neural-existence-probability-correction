# Neural Existence Probability Correction

NEPC corrects the existence probabilities of LMB and TOMB/P tracks. Both
filters support a GRU and a causal Transformer.

## Installation

Python 3.10 or later is required.

```sh
python -m pip install .
```

## Tracking

All four variants use `nepc.networks.SequenceNetwork`.

| Method | `family` | `architecture` | Input dimension |
| --- | --- | --- | ---: |
| NEPC-LMB-GRU | `lmb` | `gru` | 37 |
| NEPC-LMB-Transformer | `lmb` | `transformer` | 37 |
| NEPC-TOMB/P-GRU | `tombp` | `gru` | 49 |
| NEPC-TOMB/P-Transformer | `tombp` | `transformer` | 49 |

The last input is the log odds of the analytical existence probability.
`OnlineScorer` takes the trained network, its feature normalization, and the
correction settings.

- `nepc.lmb.LMBTracker` takes the scorer as `corrector`. Set the report gain
  on `OnlineScorer` for this filter. Call
  `step(z, writeback=eta)` and pass the returned IDs, existence probabilities,
  and positions to `HysteresisExtractor.update` to report tracks.
- `nepc.tombp.FeedbackTracker` takes the scorer and the report gain. Set
  `report_gain=None` on the scorer for this filter. Call `step(z, eta)` and
  read `estimate` for the reported tracks. Its columns are `x`, `y`, and
  `track_id`.

Each scan `z` is an `(N, 2)` array of bearing in radians and range in metres.
`eta` is the fraction of the correction written back in log-odds space.
Start each sequence with a fresh tracker and an empty scorer history.

## Training

`nepc.replay.replay_episode` collects candidate rows from a measurement
sequence. Build windows for each sequence with
`nepc.training.windows_from_candidates` using the corresponding targets and
weights. Merge the batches with `concatenate_batches`, compute feature
statistics with `fit_normalization`, and train the network with `fit`.

For closed-loop training, replay the scans with the updated scorer. Pass the
resulting windows to `fit` as its `feedback` batch and reuse the initial
feature normalization. Measurements, supervision targets, and experiment
settings come from the caller.

## License

[MIT](LICENSE)
