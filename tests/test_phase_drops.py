"""Headset gaps in training data: phases that lost too many samples are marked, and empty windows stay finite."""

import json

import numpy as np

from analysis.features import KIND_TRIAL, compute_envelopes, phaseDropFraction

FS = 2000.0


def fakeAligned(path, gap=None):
    """
    10 s: START (2 s), then 4 trial phases of 2 s each (trial 1, phases 1-4). gap: (start_s, length_s)
    of samples removed, as a headset drop leaves them.
    """
    t = np.arange(0, 10, 1 / FS)
    kind = np.where(t < 2, 1, KIND_TRIAL)
    trial = np.where(t < 2, 0, 1)
    phase = np.where(t < 2, 0, 1 + ((t - 2) // 2).astype(int))
    rng = np.random.default_rng(0)
    emg = rng.normal(size=(len(t), 4)) * 10
    keep = np.ones(len(t), bool)
    gaps = np.zeros((0, 3), np.int64)
    if gap:
        keep = (t < gap[0]) | (t >= gap[0] + gap[1])
        after = int(np.argmax(t[keep] >= gap[0] + gap[1]))
        n = int(round(gap[1] * FS))
        gaps = np.array([[after, n, n // 5]], np.int64)
    np.savez(path, emg=emg[keep], t=t[keep], t_task=t[keep], kind=kind[keep], trial=trial[keep], target=trial[keep],
             phase=phase[keep], planned_x=np.zeros(keep.sum()), planned_y=np.zeros(keep.sum()), gaps=gaps,
             meta=json.dumps({"fs_estimated": FS}))
    return str(path)


def test_drop_fraction_per_phase():
    t = np.r_[np.arange(0, 1, 1 / FS), np.arange(1.5, 2, 1 / FS), np.arange(2, 3, 1 / FS)]
    kind = np.full(len(t), KIND_TRIAL)
    trial = np.ones(len(t), int)
    phase = np.where(t < 2, 1, 2)
    seg, frac = phaseDropFraction(t, kind, trial, phase, FS)
    assert list(np.unique(seg)) == [0, 1]
    assert abs(frac[0] - 0.25) < 0.01  # 0.5 s missing of 2 s
    assert frac[1] < 0.01


def test_clean_session_drops_nothing(tmp_path):
    env = compute_envelopes(fakeAligned(tmp_path / "a.npz"), causal=True)
    assert not env.dropped.any()


def test_long_gap_drops_its_phase_only_and_stays_finite(tmp_path):
    # 0.6 s missing in phase 2 (4-6 s): 30% of it, longer than a 200 ms window
    env = compute_envelopes(fakeAligned(tmp_path / "a.npz", gap=(4.5, 0.6)), causal=True)
    assert set(env.phase[env.dropped].tolist()) == {2}
    assert env.dropped[(env.phase == 2)].all()
    assert np.isfinite(np.log(env.rms)).all()


def test_short_gap_is_kept(tmp_path):
    # 0.1 s missing in a 2 s phase: 5%, under the 10% limit
    env = compute_envelopes(fakeAligned(tmp_path / "a.npz", gap=(4.5, 0.1)), causal=True)
    assert not env.dropped.any()
    env = compute_envelopes(fakeAligned(tmp_path / "a.npz", gap=(4.5, 0.1)), causal=True, max_phase_drop=0.01)
    assert set(env.phase[env.dropped].tolist()) == {2}
