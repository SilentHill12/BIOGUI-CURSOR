"""
Look at the EMG the decoders see: raw and filtered channels, the causal envelope
features, and the planned cursor, for a few trials of one aligned session.

    python analysis/visualization/plot_emg_segments.py Data/aligned/subject0_<stamp>_aligned.npz
    python analysis/visualization/plot_emg_segments.py Data/aligned/subject0_<stamp>_aligned.npz --per-target 2 --seed 1
    python analysis/visualization/plot_emg_segments.py Data/aligned/subject0_<stamp>_aligned.npz --trials 12 30
    python analysis/visualization/plot_emg_segments.py Data/aligned/subject0_<stamp>_aligned.npz --include-block1 --drop-channels 2 6 7

Works on 8-target and 4-target sessions (center_out_4: right, up, left, down, with idle
trials, target 9, and a clench phase, phase 7). Trials are sampled per target so every
target is shown: --per-target K (default 1) random trials of each target, seeded by
--seed, from trial 9 on (the trials the decoders use) unless --include-block1. --trials
gives an explicit list instead.

One figure per trial (target<T>_trial<NN>.png, so they sort by target), covering the
trial plus --context s before and after it, on the task clock (t_task):
  1. raw EMG, all 16 channels, per-channel median removed, one common scale (mV);
  2. the same channels after the decoders' filters (features.py: causal 4th-order
     20 Hz high-pass + 60 Hz-harmonic notches, run forward from a settled state);
     computed here on the shown span plus --pad s before it, per run between gaps;
  3. the "logenv" decoder feature of the kept channels as a heatmap: causal 200 ms
     trailing RMS every 50 ms / START scale / 30 s running level, log, standardized
     with one mean and std (decoding_data.load_decoding_data). Computed with
     compute_envelopes over the WHOLE session, so it is exactly what the decoders use;
  4. planned cursor x, y;
  5. planned vx, vy, speed now (solid) and at t - 300 ms (dashed, on the 50 ms
     feature grid): the label each feature window is paired with.
Phases and rests are shaded on every panel; headset gaps are red lines.

Plus one combined figure per draw index (combined_seed<s>_draw<j>.png; with --trials, one
combined_trials.png): the targets side by side in a compass layout (panel position =
target direction, idle bottom right), each with the logenv heatmap (one colour scale for all) over the
planned speed and the 300 ms-lagged vx, vy labels, phases shaded, on a common time
axis from cue onset (-0.5 s) to the end of hold end (+0.5 s).

Plus one overview figure: logenv per channel, averaged over trials of each target,
aligned to move-out onset, over the whole trial (from trial 9 on unless
--overview-include-block1), with a channel x target tuning map (reach targets, mean over
0-1 s after move-out onset) in the middle.

Outputs go to Data/analysis/<subject>_<stamp>_visualization/ unless --out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import sosfilt, sosfilt_zi

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from analysis.causal_check import velocity  # noqa: E402
from analysis.decoding_data import LEVEL_TAU_S, load_decoding_data  # noqa: E402
from analysis.causal_check import running_level  # noqa: E402
from analysis.features import _filters  # noqa: E402

PHASES = {1: "hold centre", 2: "cue", 3: "move out", 4: "hold target", 5: "move back", 6: "hold end", 7: "clench"}
PHASE_COLORS = {1: "#9db4d0", 2: "#f2d94e", 3: "#7cc47c", 4: "#f0a35e", 5: "#b58fd6", 6: "#8fd0d6", 7: "#e377c2"}
REST_COLOR, START_COLOR = "#bdbdbd", "#e0e0e0"
IDLE_TARGET = 9
DIRECTIONS_8 = {1: "right", 2: "up-right", 3: "up", 4: "up-left", 5: "left", 6: "down-left", 7: "down", 8: "down-right",
                IDLE_TARGET: "idle"}
DIRECTIONS_4 = {1: "right", 2: "up", 3: "left", 4: "down", IDLE_TARGET: "idle"}
# Panel (row, column) in a 3 x 3 grid, by direction; idle bottom right, the centre is for the map or legend
POSITIONS_8 = {1: (1, 2), 2: (0, 2), 3: (0, 1), 4: (0, 0), 5: (1, 0), 6: (2, 0), 7: (2, 1), 8: (2, 2)}
POSITIONS_4 = {1: (1, 2), 2: (0, 1), 3: (1, 0), 4: (2, 1), IDLE_TARGET: (2, 2)}
DIRECTIONS, POSITIONS = DIRECTIONS_8, POSITIONS_8  # set per session in main()
LABEL_LAG_S = 0.3


def runs(labels):
    """Start/stop indices of constant runs of a 1-D array."""
    change = np.nonzero(np.diff(labels))[0] + 1
    starts = np.concatenate([[0], change])
    stops = np.concatenate([change, [len(labels)]])
    return starts, stops


def segment_spans(t, kind, phase):
    """(t0, t1, name, color) for every phase / rest / START run in the span."""
    code = np.where(kind == 2, phase, -kind.astype(int))  # phases 1-6, rest -3, START -1, outside 0
    out = []
    for a, b in zip(*runs(code)):
        c = int(code[a])
        if c > 0:
            out.append((t[a], t[b - 1], PHASES[c], PHASE_COLORS[c]))
        elif c == -3:
            out.append((t[a], t[b - 1], "rest", REST_COLOR))
        elif c == -1:
            out.append((t[a], t[b - 1], "START", START_COLOR))
    return out


def shade(ax, spans, gaps_t, label=False):
    for t0, t1, name, color in spans:
        ax.axvspan(t0, t1, color=color, alpha=0.28, lw=0, zorder=0)
        ax.axvline(t0, color="k", lw=0.4, alpha=0.3, zorder=0)
        if label:
            ax.text((t0 + t1) / 2, 1.005, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8, color="0.15", clip_on=False)
    for tg, miss in gaps_t:
        ax.axvline(tg, color="red", lw=1.2, alpha=0.8, zorder=5)
        if label:
            ax.text(tg, 0.98, f" gap {miss} samples", transform=ax.get_xaxis_transform(), color="red",
                    fontsize=7, va="top")


def causal_filter(emg, sos, gap_idx, a0):
    """Forward-only filtering as in features.compute_envelopes, per run between gaps.
    emg starts at session sample a0; gap_idx are session sample indices after gaps."""
    out = np.empty_like(emg)
    bounds = [0] + [g - a0 for g in gap_idx if 0 < g - a0 < len(emg)] + [len(emg)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a <= 100:
            out[a:b] = 0.0
            continue
        zi = np.einsum("sk,c->skc", sosfilt_zi(sos), emg[a])
        out[a:b], _ = sosfilt(sos, emg[a:b], axis=0, zi=zi)
    return out


def stacked(ax, t, x, spacing, dropped, ylab, units):
    """Channels stacked top (ch 0) to bottom, one common scale, with a scale bar."""
    n = x.shape[1]
    offs = (n - 1 - np.arange(n)) * spacing
    for c in range(n):
        bad = c in dropped
        ax.plot(t, np.clip(x[:, c], -0.6 * spacing, 0.6 * spacing) + offs[c], lw=0.35,
                color="0.6" if bad else plt.cm.tab20(c % 20), rasterized=True)
    ax.set_yticks(offs)
    ax.set_yticklabels([f"ch {c}" + (" (drop)" if c in dropped else "") for c in range(n)], fontsize=7)
    for lab, c in zip(ax.get_yticklabels(), range(n)):
        if c in dropped:
            lab.set_color("0.55")
    ax.set_ylim(-spacing, offs[0] + spacing)
    ax.set_ylabel(ylab, fontsize=9)
    # scale bar at the right edge
    bar = nice(spacing)
    x0 = t[-1] + 0.01 * (t[-1] - t[0])
    ax.plot([x0, x0], [offs[-1] - bar / 2, offs[-1] + bar / 2], color="k", lw=2.5, clip_on=False)
    ax.text(x0 + 0.006 * (t[-1] - t[0]), offs[-1], f"{bar:g} {units}", fontsize=7, ha="left", va="center")


def nice(x):
    """A round number not above x."""
    e = 10 ** np.floor(np.log10(x))
    for m in (5, 2, 1):
        if m * e <= x:
            return m * e
    return e


def trial_figure(d, feats, env, trial, args, fs, sos, out_dir, tag):
    t_task = d["t_task"]
    trial_all = d["trial"]
    idx = np.nonzero(trial_all == trial)[0]
    a, b = idx[0], idx[-1] + 1
    t0, t1 = t_task[a] - args.context, t_task[b - 1] + args.context
    s0 = max(int(np.searchsorted(t_task, t0)), 0)
    s1 = min(int(np.searchsorted(t_task, t1)), len(t_task))
    sp = slice(s0, s1)
    t = t_task[sp]
    kind, phase = d["kind"][sp], d["phase"][sp]
    target = int(d["target"][a])
    gaps = d["gaps"]
    gaps_t = [(t_task[g[0]], int(g[1])) for g in gaps if s0 <= g[0] < s1]
    spans = segment_spans(t, kind, phase)
    dropped = set(args.drop_channels)

    # raw: per-channel median removed
    raw = d["emg"][sp].astype(np.float64)
    raw = raw - np.median(raw, axis=0)
    # filtered: start --pad s earlier so the filters settle
    p0 = max(int(np.searchsorted(t_task, t0 - args.pad)), 0)
    filt = causal_filter(d["emg"][p0:s1].astype(np.float64), sos, gaps[:, 0], p0)[s0 - p0:]
    filt *= 1000.0  # mV -> uV

    kept = [c for c in range(16) if c not in dropped]

    def spacing_of(x):
        r = np.percentile(x[:, kept], 99.5, axis=0) - np.percentile(x[:, kept], 0.5, axis=0)
        return float(np.median(r))

    # features on the 50 ms grid
    w = (env.t_task >= t0) & (env.t_task <= t1)
    tw = env.t_task[w]
    F = feats[w]
    v_lag = velocity(env, LABEL_LAG_S)[w]

    # planned kinematics per sample
    px, py = d["planned_x"][sp], d["planned_y"][sp]
    vx, vy = np.gradient(np.nan_to_num(px), t), np.gradient(np.nan_to_num(py), t)

    fig, axes = plt.subplots(5, 1, figsize=(15, 17), sharex=True,
                             gridspec_kw=dict(height_ratios=[5, 5, 2.6, 1.3, 1.6], hspace=0.12))
    ax = axes[0]
    stacked(ax, t, raw, spacing_of(raw), dropped, "raw EMG, median removed\n(common scale, clipped at ±0.6 spacing)", "mV")
    shade(ax, spans, gaps_t, label=True)
    ax = axes[1]
    stacked(ax, t, filt, spacing_of(filt), dropped,
            "filtered: causal 20 Hz HP + 60 Hz notches\n(common scale, clipped at ±0.6 spacing)", "µV")
    shade(ax, spans, gaps_t)

    ax = axes[2]
    lim = np.percentile(np.abs(feats), 99)
    edges = np.concatenate([tw - env.step_s / 2, [tw[-1] + env.step_s / 2]])
    im = ax.pcolormesh(edges, np.arange(len(env.channels) + 1), F.T[::-1], cmap="magma", vmin=-lim * 0.5, vmax=lim,
                       shading="flat", rasterized=True)
    ax.set_yticks(np.arange(len(env.channels)) + 0.5)
    ax.set_yticklabels([f"ch {c}" for c in env.channels[::-1]], fontsize=7)
    ax.set_ylabel("logenv feature\n(window end time)", fontsize=9)
    for t0_, t1_, _, _ in spans:
        ax.axvline(t0_, color="w", lw=0.6, alpha=0.6)
    for tg, _ in gaps_t:
        ax.axvline(tg, color="red", lw=1.2)
    cax = ax.inset_axes([1.005, 0.0, 0.008, 1.0])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)

    ax = axes[3]
    ax.plot(t, px, color="tab:blue", lw=1.3, label="planned x")
    ax.plot(t, py, color="tab:red", lw=1.3, label="planned y")
    ax.set_ylim(-0.85, 0.85)
    ax.set_ylabel("position", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)
    shade(ax, spans, gaps_t)

    ax = axes[4]
    ax.plot(t, vx, color="tab:blue", lw=1.2, label="vx")
    ax.plot(t, vy, color="tab:red", lw=1.2, label="vy")
    ax.plot(t, np.hypot(vx, vy), color="k", lw=1.2, label="speed")
    ax.plot(tw, v_lag[:, 0], ls=(0, (4, 4)), color="tab:blue", lw=1.2, label=f"vx(t - {LABEL_LAG_S * 1000:.0f} ms)")
    ax.plot(tw, v_lag[:, 1], ls=(4, (4, 4)), color="tab:red", lw=1.2, label=f"vy(t - {LABEL_LAG_S * 1000:.0f} ms)")
    ax.plot(tw, v_lag[:, 2], "--", color="k", lw=1.2, label="speed (lagged)")
    ax.set_ylabel("planned velocity\n(workspace units/s)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.005, 1.05), frameon=False)
    ax.set_xlabel("t_task (s since task start)")
    shade(ax, spans, gaps_t)
    ax.set_xlim(t[0], t[-1])

    block = (trial - 1) // 8 + 1
    fig.suptitle(f"{tag}   trial {trial} (block {block}), target {target} ({DIRECTIONS.get(target, '?')})   "
                 f"fs {fs:.1f} Hz; grey channels dropped by the decoders", fontsize=12, y=0.995)
    fig.subplots_adjust(left=0.08, right=0.9, top=0.965, bottom=0.04)
    out = os.path.join(out_dir, f"target{target}_trial{trial:02d}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def overview_figure(d, feats, env, args, out_dir, tag):
    t_task, trial_all, phase_all = d["t_task"], d["trial"], d["phase"]
    trials = [k for k in range(1, int(trial_all.max()) + 1) if args.overview_include_block1 or k > 8]
    # Phase starts relative to move-out onset (medians over reach trials), and the time axis from them
    offs = {}
    for k in trials:
        i = np.nonzero(trial_all == k)[0]
        if d["target"][i[0]] == IDLE_TARGET:
            continue
        onset = t_task[i[phase_all[i] == 3][0]]
        for ph in np.unique(phase_all[i]):
            offs.setdefault(int(ph), []).append(t_task[i[phase_all[i] == ph][0]] - onset)
    offs = {ph: float(np.median(v)) for ph, v in offs.items()}
    rel = np.arange(-1.5, offs[6] + 1.5 + 1e-9, env.step_s)
    per_target = {k: [] for k in sorted(POSITIONS)}
    for k in trials:
        i = np.nonzero((trial_all == k) & (phase_all == 3))[0]
        if len(i) == 0:
            continue
        onset = t_task[i[0]]
        tgt = int(d["target"][i[0]])
        F = np.column_stack([np.interp(onset + rel, env.t_task, feats[:, c]) for c in range(feats.shape[1])])
        per_target[tgt].append(F)
    means = {k: np.mean(v, axis=0) for k, v in per_target.items() if v}
    lim = max(np.percentile(np.abs(m), 99) for m in means.values())
    nCh = feats.shape[1]

    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    for r, c in {(r, c) for r in range(3) for c in range(3)} - set(POSITIONS.values()) - {(1, 1)}:
        axes[r, c].axis("off")
    edges = np.concatenate([rel - env.step_s / 2, [rel[-1] + env.step_s / 2]])
    for k, m in means.items():
        ax = axes[POSITIONS[k]]
        im = ax.pcolormesh(edges, np.arange(nCh + 1), m.T[::-1], cmap="magma", vmin=-lim * 0.5, vmax=lim,
                           shading="flat")
        marks = {2: "cue", 3: "out", 4: "hold", 7: "clench", 5: "back", 6: "end"}
        for ph, name in marks.items():
            if ph in offs:
                ax.axvline(offs[ph], color="w", lw=0.8, ls="--")
                ax.text(offs[ph], nCh + 0.1, name, fontsize=7, ha="center", va="bottom")
        ax.set_yticks(np.arange(nCh) + 0.5)
        ax.set_yticklabels([f"ch {c}" for c in env.channels[::-1]], fontsize=6)
        ax.set_title(f"target {k} ({DIRECTIONS[k]}), n={len(per_target[k])}", fontsize=9, pad=12)
        ax.set_xlabel("s from move-out onset", fontsize=8)
        ax.tick_params(labelsize=7)

    # centre: tuning map, mean over 0-1 s after move-out onset, minus each channel's
    # mean over targets (the absolute level is in the heatmaps; this shows the direction preference)
    sel = (rel >= 0) & (rel <= 1.0)
    reach = [k for k in sorted(means) if k != IDLE_TARGET]
    tun = np.array([means[k][sel].mean(axis=0) for k in reach]).T  # (nCh, nTargets)
    tun = tun - tun.mean(axis=1, keepdims=True)
    tl = np.abs(tun).max()
    ax = axes[1, 1]
    im2 = ax.imshow(tun, aspect="auto", cmap="RdBu_r", vmin=-tl, vmax=tl)
    ax.set_xticks(range(len(reach)))
    ax.set_xticklabels([f"{k}\n{DIRECTIONS[k]}" for k in reach], fontsize=6)
    ax.set_yticks(range(nCh))
    ax.set_yticklabels([f"ch {c}" for c in env.channels], fontsize=6)
    ax.set_title("direction tuning: mean logenv 0-1 s after move-out\nminus the channel's mean over targets",
                 fontsize=9)
    ax.set_xlabel("target", fontsize=8)
    cb2 = fig.colorbar(im2, cax=ax.inset_axes([1.03, 0.0, 0.04, 1.0]))
    cb2.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.91, bottom=0.05, hspace=0.5, wspace=0.3)
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.3, 0.012, 0.4]))
    cb.set_label("logenv (standardized, one mean/std for all channels)", fontsize=9)
    blocks = "all trials" if args.overview_include_block1 else "from trial 9"
    fig.suptitle(f"{tag}: decoder feature (logenv) per channel, mean over trials per target, aligned to "
                 f"move-out onset ({blocks}); layout = target direction", fontsize=11)
    out = os.path.join(out_dir, "overview_logenv_by_target.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def trial_targets(d):
    """{trial: target} for every trial in the session."""
    trial_all, target_all = d["trial"], d["target"]
    out = {}
    for k in range(1, int(trial_all.max()) + 1):
        i = np.nonzero(trial_all == k)[0]
        if len(i):
            out[k] = int(target_all[i[0]])
    return out


def sample_per_target(targets_of, k, seed, include_block1):
    """k random trials per target (seeded), as {target: [trial, ...]} in draw order."""
    rng = np.random.default_rng(seed)
    out = {}
    for tgt in sorted(POSITIONS):
        pool = [tr for tr, t in targets_of.items() if t == tgt and (include_block1 or tr > 8)]
        if not pool:
            continue
        out[tgt] = [int(x) for x in rng.choice(pool, size=min(k, len(pool)), replace=False)]
    return out


def combined_figure(d, feats, env, picks, args, out_dir, tag, name, title):
    """Compass layout: per target, logenv heatmap over planned speed + lagged vx, vy, on a
    time axis relative to cue onset. picks = {target: trial}."""
    t_task, trial_all, phase_all = d["t_task"], d["trial"], d["phase"]
    gaps = d["gaps"]
    lag = velocity(env, LABEL_LAG_S)
    lim = np.percentile(np.abs(feats), 99)  # same scale as the per-trial heatmaps
    nCh = feats.shape[1]

    # common time axis: cue onset - context .. latest end of hold end + context
    ctx = 0.5
    info = {}
    for tgt, tr in picks.items():
        i = np.nonzero(trial_all == tr)[0]
        cue = t_task[i[phase_all[i] == 2][0]]
        info[tgt] = (tr, i, cue, t_task[i[-1]] - cue)
    r0, r1 = -ctx, max(v[3] for v in info.values()) + ctx

    fig = plt.figure(figsize=(26, 19))
    outer = fig.add_gridspec(3, 3, left=0.04, right=0.97, top=0.93, bottom=0.04, hspace=0.32, wspace=0.16)
    vmax = 0.0
    vel_axes = []
    im = None
    for tgt, (tr, i, cue, _) in info.items():
        sub = outer[POSITIONS[tgt]].subgridspec(2, 1, height_ratios=[2.6, 1.2], hspace=0.06)
        ax_h = fig.add_subplot(sub[0])
        ax_v = fig.add_subplot(sub[1], sharex=ax_h)
        a = max(int(np.searchsorted(t_task, cue + r0)), 0)
        b = min(int(np.searchsorted(t_task, cue + r1)), len(t_task))
        sp = slice(a, b)
        rel = t_task[sp] - cue
        spans = [(x0 - cue, x1 - cue, nm, c) for x0, x1, nm, c in segment_spans(t_task[sp], d["kind"][sp],
                                                                               d["phase"][sp])]
        gaps_t = [(t_task[g[0]] - cue, int(g[1])) for g in gaps if a <= g[0] < b]

        w = (env.t_task >= cue + r0) & (env.t_task <= cue + r1)
        tw = env.t_task[w] - cue
        edges = np.concatenate([tw - env.step_s / 2, [tw[-1] + env.step_s / 2]])
        im = ax_h.pcolormesh(edges, np.arange(nCh + 1), feats[w].T[::-1], cmap="magma", vmin=-lim * 0.5,
                             vmax=lim, shading="flat", rasterized=True)
        ax_h.set_yticks(np.arange(nCh) + 0.5)
        ax_h.set_yticklabels([f"ch {c}" for c in env.channels[::-1]], fontsize=6)
        for x0, x1, nm, _ in spans:
            ax_h.axvline(x0, color="w", lw=0.7, alpha=0.7)
            if nm in PHASES.values() and x1 - x0 > 0.3:
                ax_h.text((x0 + x1) / 2, nCh + 0.15, nm, fontsize=6.5, ha="center", va="bottom", color="0.2")
        for tg, _ in gaps_t:
            ax_h.axvline(tg, color="red", lw=1.2)
            ax_v.axvline(tg, color="red", lw=1.2)
        ax_h.tick_params(labelbottom=False, labelsize=6.5)
        block = (tr - 1) // 8 + 1
        ax_h.set_title(f"target {tgt} ({DIRECTIONS[tgt]})   trial {tr}, block {block}", fontsize=10,
                       fontweight="bold", pad=13)

        px, py = d["planned_x"][sp], d["planned_y"][sp]
        vx, vy = np.gradient(np.nan_to_num(px), rel), np.gradient(np.nan_to_num(py), rel)
        ax_v.plot(rel, np.hypot(vx, vy), color="k", lw=1.1, label="planned speed")
        ax_v.plot(tw, lag[w, 0], ls=(0, (4, 4)), color="tab:blue", lw=1.3)
        ax_v.plot(tw, lag[w, 1], ls=(4, (4, 4)), color="tab:red", lw=1.3)
        ax_v.axhline(0, color="0.5", lw=0.5)  # vx, vy dashes interleave so equal values both show
        shade(ax_v, spans, [])
        ax_v.tick_params(labelsize=6.5)
        ax_v.set_xlabel("s from cue onset", fontsize=7, labelpad=1)
        vmax = max(vmax, np.nanmax(np.abs(lag[w, :2])), np.nanmax(np.hypot(vx, vy)))
        vel_axes.append(ax_v)
    for ax in vel_axes:
        ax.set_ylim(-1.1 * vmax, 1.1 * vmax)
        ax.set_xlim(r0, r1)

    # centre cell: colour bar, legends, notes
    sub = outer[1, 1].subgridspec(1, 2, width_ratios=[1, 0.05], wspace=0.05)
    ax_c = fig.add_subplot(sub[0])
    ax_c.axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Line2D([], [], color="k", lw=1.2, label="planned speed (now)"),
               Line2D([], [], color="tab:blue", ls="--", lw=1.2, label=f"vx label, t - {LABEL_LAG_S * 1000:.0f} ms"),
               Line2D([], [], color="tab:red", ls="--", lw=1.2, label=f"vy label, t - {LABEL_LAG_S * 1000:.0f} ms")]
    handles += [Patch(color=PHASE_COLORS[p], alpha=0.5, label=f"{p}: {PHASES[p]}") for p in sorted(PHASES)
                if p in phase_all]
    handles += [Line2D([], [], color="red", lw=1.2, label="headset gap")]
    ax_c.legend(handles=handles, loc="upper center", fontsize=9, frameon=False, ncol=1,
                title="lower panels (workspace units/s, shared y)", title_fontsize=9)
    ax_c.text(0.5, 0.02, "upper panels: logenv decoder feature of the kept channels\n"
              f"(window end time; channels {', '.join(str(c) for c in args.drop_channels)} dropped),\n"
              "one colour scale for all panels; white lines = phase starts.\n"
              "Panel position = target direction.", transform=ax_c.transAxes, ha="center", va="bottom", fontsize=8.5)
    if im is not None:
        cax = fig.add_subplot(sub[1])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("logenv (standardized)", fontsize=8)
        cb.ax.tick_params(labelsize=7)

    fig.suptitle(f"{tag}: {title}", fontsize=13)
    out = os.path.join(out_dir, name)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aligned")
    ap.add_argument("--trials", type=int, nargs="*", help="trials to plot (default: --per-target random ones)")
    ap.add_argument("--per-target", type=int, default=1, help="random trials per target (default 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-block1", action="store_true", help="also sample from block 1 (trials 1-8)")
    ap.add_argument("--no-combined", action="store_true")
    ap.add_argument("--drop-channels", type=int, nargs="*", default=[2, 6, 7])
    ap.add_argument("--context", type=float, default=1.0, help="s shown before and after the trial")
    ap.add_argument("--pad", type=float, default=3.0, help="s of extra signal before the span for filter settling")
    ap.add_argument("--overview-include-block1", action="store_true")
    ap.add_argument("--no-overview", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    global plt
    import matplotlib.pyplot as plt

    d = np.load(args.aligned)
    meta = json.loads(str(d["meta"]))
    fs = float(meta["fs_estimated"])
    tag = f"{meta['subject']}_{meta['stamp']}"
    out_dir = args.out or os.path.join(REPO, "Data", "analysis", f"{tag}_visualization")
    os.makedirs(out_dir, exist_ok=True)

    # Decoder features over the whole session, exactly as load_decoding_data builds them,
    # but kept for every window (also rests and context), not only the trial windows.
    data = load_decoding_data(args.aligned, drop_channels=args.drop_channels, include_block1=True)
    env = data.env
    logF = (np.log(env.rms / running_level(env, LEVEL_TAU_S)[:, None]) - data.log_mean) / data.log_std
    assert np.allclose(logF[data.mask], data.features["logenv"])

    sos = _filters(fs, 20.0, 60.0, 8)
    targets_of = trial_targets(d)
    global DIRECTIONS, POSITIONS
    if max(t for t in targets_of.values() if t != IDLE_TARGET) <= 4:
        DIRECTIONS, POSITIONS = DIRECTIONS_4, POSITIONS_4
    if args.trials:
        bad = [k for k in args.trials if k not in targets_of]
        if bad:
            ap.error(f"no such trials: {bad}")
        by_target = {}
        for k in args.trials:
            by_target.setdefault(targets_of[k], []).append(int(k))
    else:
        by_target = sample_per_target(targets_of, args.per_target, args.seed, args.include_block1)
    for tgt in sorted(by_target):
        print(f"target {tgt} ({DIRECTIONS[tgt]}): trials {by_target[tgt]}")
    for tgt in sorted(by_target):
        for k in by_target[tgt]:
            print(trial_figure(d, logF, env, k, args, fs, sos, out_dir, tag))
    if not args.no_combined:
        if args.trials:
            # one figure; first listed trial of each target
            picks = {tgt: v[0] for tgt, v in by_target.items()}
            print(combined_figure(d, logF, env, picks, args, out_dir, tag, "combined_trials.png",
                                  f"trials {' '.join(str(k) for k in args.trials)} by target direction"))
        else:
            blocks = "all trials" if args.include_block1 else "from trial 9"
            for j in range(max(len(v) for v in by_target.values())):
                picks = {tgt: v[j] for tgt, v in by_target.items() if j < len(v)}
                name = f"combined_seed{args.seed}_draw{j + 1}.png"
                print(combined_figure(d, logF, env, picks, args, out_dir, tag, name,
                                      f"one random trial per target (draw {j + 1} of {args.per_target}, "
                                      f"seed {args.seed}, {blocks}), aligned to cue onset"))
    if not args.no_overview:
        print(overview_figure(d, logF, env, args, out_dir, tag))


if __name__ == "__main__":
    main()
