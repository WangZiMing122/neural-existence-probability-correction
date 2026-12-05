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

For closed-loop training, rebuild `OnlineScorer` from the updated model
before replaying the scans. The scorer copies the weights when constructed.
Pass the resulting windows to `fit` as `feedback` and set
`feedback_batch_size` to an integer between 1 and `batch_size - 1`.
Reuse the initial feature normalization. Measurements, supervision targets,
and experiment settings come from the caller.

## Examples

From the repository root after installation, train on your own sequences and
then run the tracker with the resulting checkpoint.

```sh
python examples/train.py --case my_training_case.py --family lmb --architecture gru --output nepc.pt
python examples/track.py --case my_tracking_case.py --family lmb --architecture gru --checkpoint nepc.pt
```

Use `--family` and `--architecture` to select any variant from the table.
The tracker prints one JSON record per scan with the episode ID, scan index,
reported track IDs, and Cartesian positions.

The case files are your own Python files and run when the examples load them.
Both examples use these entries.

| Entry | Value |
| --- | --- |
| `episodes()` | A fresh iterable of `(episode_id, scans)` pairs on each call. IDs are strings or integers. |
| `tracker_options` for LMB | `config` ([`LMBConfig`](nepc/lmb/tracker.py)), `feature_config` ([`LMBFeatureConfig`](nepc/lmb/features.py)), and `seed`. |
| `tracker_options` for TOMB/P | `parameters` ([`TOMBParameters`](nepc/tombp/filter.py)), `feature_config` ([`TOMBFeatureConfig`](nepc/tombp/filter.py)), `thresholds` as a confirmation and retention pair, and `report_gain`. |
| `report_gain` | The LMB scorer's report gain for inference and closed-loop training. |

For inference, also supply `writeback_strength` and, for LMB, a top-level
`thresholds` pair. Use the same feature settings as during training.

For training, supply the following entries.

- `supervise(episode_id, rows)` returns two arrays in candidate row order,
  with existence targets in `[0, 1]` and nonnegative weights. Each row
  provides a scan index, track ID, and position for aligning your labels.
- `network_options` contains `window`, `width`, and `heads` (use `None` for GRU).
- `normalization_options` contains `minimum_scale` and `clip`.
- `correction_options` contains `anchor_gain` and `residual_bound`.
- `optimizer_options` supplies `steps`, `batch_size`, `learning_rate`,
  `weight_decay`, `gradient_clip`, `seed`, and `device`.
- Optional `feedback_rounds` gives each round's `writeback_strength`,
  `writeback_probability`, and `feedback_batch_size`.

The checkpoint written to `--output` contains the trained weights,
normalization, and network and correction settings. Use it with the same
family and architecture in `track.py`.

## License

[MIT](LICENSE)
