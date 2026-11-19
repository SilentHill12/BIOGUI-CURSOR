# Offline decoding analysis (center-out sessions)

Velocity decoding of the tongue cursor from EMG envelopes. Works on the output of `tools/align_session.py` (see
[sessions/README.md](../sessions/README.md) for getting from raw files to `Data/aligned/`). Outputs go to
`Data/analysis/`, which git ignores.

Extra packages on top of `requirements.txt`:

```bash
pip install -r analysis/requirements.txt
```

Run every command from the repository's top folder.

## Scripts

| script | what it does |
|---|---|
| `features.py` | filtering, RMS envelopes, one global scale; offline and causal modes (library, no CLI) |
| `common.py` | shared helpers: R², ridge with block-wise alpha choice |
| `velocity_models.py` | main comparison: ridge, ridge + history, NMF k → ridge, small MLP; causal; leave-one-block-out |
| `causal_check.py` | causal vs offline features, time-to-direction, running-level drift correction |
| `plot_trajectories.py` | integrates decoded velocity into center-out trajectories (needs `velocity_models.py` predictions) |
| `learning_curve.py` | held-out R² vs number of training blocks |
| `relabel.py` | burst-timed labels (`velocity_models.py --relabel`); did not improve results on the first session |
| `decoder_quickstart.py` | template for new decoders: ridge, PyTorch MLP and causal CNN, leave-one-block-out scores, predictions and loss curves; `--save-model` writes a CNN checkpoint |
| `decode_with_checkpoint.py` | decodes an aligned session with a saved CNN checkpoint and scores it (`loadCnn()` in `decoder_quickstart.py` loads one) |
| `clench_detect.py` | jaw-clench "click" detection on `center_out_4` sessions with the clench phase: simple / logistic / CNN with a clench output (jointly with velocity), click hits, latency and false clicks per minute, threshold and hold sweeps; `--save-model` writes a live clench decoder (see docs/CENTER_OUT.md) |
| `live_envelopes.py` | training features built by the live decoder's own code (`live_features.LiveFeatures`, packet by packet over the `.bio`), so a model trains on exactly what it gets live; the default for `decoder_quickstart.py`, `clench_detect.py` and `finetune_session.py` (`--features offline` for the old `compute_envelopes` path) |
| `protocol.py` | shared evaluation protocol: feature loading, label lag chosen inside the training blocks only (`choose_lag`) |
| `benchmark.py` | fair comparison of ridge, MLP, the deployed causal CNN, CNN variants, GRU and a non-causal upper bound on every open-loop session (same features, folds, lag, normalization; 5 seeds), plus an offline closed-loop replay through `DecodedSource`; `prep` / `run --gpus …` / `report` |
| `plot_losses.py` | training and held-out loss per epoch for the MLP and CNN (needs `decoder_quickstart.py` losses) |

```bash
python analysis/velocity_models.py Data/aligned/subject0_2026-10-29_14-51-18_aligned.npz --drop-channels 2 6 7
```
```bash
python analysis/plot_trajectories.py Data/analysis/subject0_2026-10-29_14-51-18_velocity/predictions_without_block1.npz
```

Options of `velocity_models.py`: `--include-block1`, `--relabel`, `--channel-norm` (per-channel normalization
instead of keeping relative amplitude), `--nmf-k`, `--lags-ms`.

## Evaluation recipe (use this to compare decoders, e.g. a Kalman filter)

- **Channels:** drop 2, 6, 7 (zero-indexed), 13 kept.
- **Features (causal):** 4th-order Butterworth high-pass at 20 Hz and notches at 60 Hz harmonics up to 480 Hz
  (Q 30), run forward only; RMS over the 200 ms *before* each time point, every 50 ms; all channels divided by one
  global scale (median RMS during the START screen) and by one causal running level (30 s exponential average of
  the mean envelope over channels). No per-channel normalization. `compute_envelopes(..., causal=True)` plus
  `running_level()` in `causal_check.py`.
- **Labels:** planned cursor velocity (vx, vy) at t − lag; the lag (≈300 ms with these features) is chosen inside
  the training blocks of each fold, never on the held-out block.
- **Split:** leave-one-block-out over blocks of 8 trials; block 1 (trials 1–8) excluded, because the subject held
  at the target instead of making velocity gestures there.
- **Scores:** held-out R² per axis (pooled over folds), speed R² from the decoded vector's length, and direction
  within 45° while moving (true speed > 20% of max).

## Results on subject0, 2026-10-29 (blocks 2–8)

| model | vx | vy | speed | direction within 45° |
|---|---|---|---|---|
| ridge | 0.53 | 0.20 | 0.34 | 68% |
| ridge + 150 ms history | 0.55 | 0.24 | 0.38 | 71% |
| NMF k=6 → ridge | 0.52 | 0.10 | 0.28 | 62% |
| small MLP (+ history) | **0.65** | **0.52** | **0.57** | **80%** |

Integrated as center-out trajectories, the MLP's median endpoint direction error is 16° and 79% of reaches end
nearest the correct target; reaches undershoot (0.4–0.6 of the 0.7 radius). Per-channel normalization with fixed
training statistics gives the same numbers (expected: a fixed per-channel rescaling can be undone by the models).
Ridge stops improving after about 16 training trials; the MLP is still improving slowly at 48.

Caveats: one subject, one session; 8 fixed directions with one speed profile, so part of the MLP's edge may come
from recognizing 8 gestures; labels are the scripted cursor, which the subject tracks imperfectly.
