"""
Decoders for the closed loop: feature vector in, cursor velocity (vx, vy) out.

A decoder is a JSON file holding the model, the channels it uses, and the feature
settings it was trained with (see live_features.py):

{
    "kind": "linear",
    "channels": [0, 1, 3, ...],
    "features": {"fs": 1994.0, "win_s": 0.2, ...},
    "coef": [[...], [...]],      # 2 x nInputs
    "intercept": [0.0, 0.0],
    "trained_on": {...}          # free-form, copied into the session file
}

"kind": "kalman" files (a Kalman filter, see KalmanDecoder) hold "A", "W", "C", "d", "Q",
"P0", "readout" and "clip" instead of "coef" and "intercept"; tools/train_linear_decoders.py
writes both kinds.

A CNN checkpoint with a "kalman" entry (tools/train_latent_kalman.py) loads as LatentKalmanDecoder:
the CNN's last hidden layer is the observation of a Kalman filter that gives the velocity.

A checkpoint with "rnn_config" instead of "cnn_config" (analysis/rnn_decoder.py save) loads as RnnDecoder:
a GRU/LSTM network (analysis/recurrent.py) stepped once per window, its state carried between windows.

To add a model: write a Decoder subclass and add it to DECODER_KINDS. The rest of the
closed loop only calls predict(). A CNN checkpoint (.pt, from
analysis/decoder_quickstart.py --save-model) can be used directly as a decoder path.

Pure Python + numpy, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import json
import pickle
from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from .live_features import LiveFeatures


class Decoder(ABC):
    """Interface of a decoder."""

    kind: str = ""
    # Decoders that also detect jaw clenches: the latest clench probability (0-1), set by
    # predict(), and the click settings {"threshold", "hold_ms", "rearm_windows"}. None otherwise.
    clench: float | None = None
    clickSettings: dict | None = None

    @abstractmethod
    def predict(self, x: np.ndarray) -> tuple[float, float]:
        """Cursor velocity (workspace units per second) from one feature vector."""

    def reset(self) -> None:
        """Forget any state carried between windows (decoders with memory)."""


class LinearDecoder(Decoder):
    """velocity = coef @ x + intercept (e.g. ridge regression)."""

    kind = "linear"

    def __init__(self, bundle: dict) -> None:
        self.coef = np.asarray(bundle["coef"], dtype=np.float64)
        self.intercept = np.asarray(bundle["intercept"], dtype=np.float64)
        if self.coef.ndim != 2 or self.coef.shape[0] != 2 or self.intercept.shape != (2,):
            raise ValueError("'coef' must be 2 x nInputs and 'intercept' must have 2 values")

    @property
    def inputSize(self) -> int:
        return self.coef.shape[1]

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        v = self.coef @ x + self.intercept
        return float(v[0]), float(v[1])


class CnnDecoder(Decoder):
    """
    Causal CNN from a checkpoint (analysis/decoder_quickstart.py --save-model).

    The CNN maps a sequence of windows to one velocity per window, and each output only
    depends on the last `receptive` windows, so predict() keeps those in a buffer and
    returns the newest output. That equals one pass over the whole sequence. PyTorch is
    only imported when a CNN is loaded, so open loop and the linear decoder don't need it.
    """

    kind = "cnn"

    def __init__(self, checkpoint: dict) -> None:
        import torch

        self._torch = torch
        torch.set_num_threads(1)  # this runs on BIOGUI's main thread, between frames
        config = checkpoint["cnn_config"]
        # A clench checkpoint (analysis/clench_detect.py --save-model) has a third output, the
        # clench logit; its click settings travel with it.
        self.clickSettings = checkpoint.get("clench")
        if self.clickSettings is not None:
            from analysis.clench_detect import ClenchCNN as Net
        else:
            from analysis.decoder_quickstart import CNN as Net
        self.model = Net(**config)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self._mu = checkpoint["mu"].numpy()
        self._sd = checkpoint["sd"].numpy()
        self._ymu = checkpoint["ymu"].numpy()
        self._ysd = checkpoint["ysd"].numpy()
        self.inputSize = len(self._mu)
        self.receptive = 1 + (config["kernel"] - 1) * sum(config["dilations"])
        self._buffer: deque = deque(maxlen=self.receptive)

    @property
    def warm(self) -> bool:
        """
        The buffer holds a full receptive field. Before that the CNN sees less history than
        in training, and its first outputs can be off (on subject2's replay the clench
        probability rose to 0.96 over the first ~1.5 s with no clench), so clicks wait for it.
        """
        return len(self._buffer) == self.receptive

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        self._buffer.append((x - self._mu) / self._sd)
        seq = np.array(self._buffer, dtype=np.float32).T[None]  # (1, C, T)
        with self._torch.no_grad():
            out = self.model(self._torch.from_numpy(seq))[0, :, -1].numpy()
        v = out[:2] * self._ysd + self._ymu
        if self.clickSettings is not None:
            self.clench = float(1 / (1 + np.exp(-out[2])))
        return float(v[0]), float(v[1])


class _KalmanFilter:
    """
    s_k = A s_{k-1} + w (W);  z_k = C s_k + d + q (Q);  velocity = readout @ s. The entries listed
    in "clip" are kept >= 0 after each update. Starts from s = 0 with covariance P0.
    """

    def __init__(self, params: dict) -> None:
        f = lambda k: np.asarray(params[k], dtype=np.float64)  # noqa: E731
        self.A, self.W, self.C, self.d, self.Q, self.P0, self.readout = (
            f(k) for k in ("A", "W", "C", "d", "Q", "P0", "readout"))
        self.clip = list(params.get("clip", []))
        self._A0, self._W0 = self.A.copy(), self.W.copy()
        self.tau_s: float | None = params.get("tau_s")
        self.processScale = 1.0
        m, n = self.A.shape[0], self.C.shape[0]
        if (self.A.shape != (m, m) or self.W.shape != (m, m) or self.P0.shape != (m, m) or self.C.shape != (n, m)
                or self.d.shape != (n,) or self.Q.shape != (n, n) or self.readout.shape != (2, m)):
            raise ValueError("inconsistent Kalman matrices")
        self.reset()

    def reset(self) -> None:
        self.s = np.zeros(self.A.shape[0])
        self.P = self.P0.copy()

    def setDynamics(self, tau_s: float | None = None, processScale: float | None = None, dt: float = 0.05) -> None:
        """
        Change the dynamics while running. tau_s: memory, A = exp(-dt / tau_s) I and W = (1 - a^2) P0 (the
        velocity spread stays that of training, as analysis/kalman.fit_kalman sets it); processScale: a factor
        on W. None keeps the current value. The state and its covariance carry on.
        """
        if tau_s is not None:
            a = float(np.exp(-dt / tau_s))
            self._A0 = a * np.eye(len(self._A0))
            self._W0 = (1 - a * a) * self.P0
            self.tau_s = float(tau_s)
        if processScale is not None:
            self.processScale = float(processScale)
        self.A = self._A0
        self.W = self.processScale * self._W0 + 1e-12 * np.eye(len(self._W0))

    def step(self, z: np.ndarray) -> tuple[float, float]:
        s = self.A @ self.s
        P = self.A @ self.P @ self.A.T + self.W
        S = self.C @ P @ self.C.T + self.Q
        K = np.linalg.solve((S + S.T) / 2, self.C @ P).T
        s = s + K @ (np.asarray(z, dtype=np.float64) - self.C @ s - self.d)
        self.P = (np.eye(len(s)) - K @ self.C) @ P
        if self.clip:
            s[self.clip] = np.maximum(s[self.clip], 0.0)
        self.s = s
        v = self.readout @ s
        return float(v[0]), float(v[1])


class KalmanDecoder(Decoder):
    """
    Kalman filter on the feature vector (fitted by analysis/kalman.py, file written by
    tools/train_linear_decoders.py). The state is the velocity split into positive and negative
    parts (see analysis/kalman.py). The filter runs on through the session: its memory is short
    (tau_s, ~0.1-0.2 s), so it forgets between trials without a reset.
    """

    kind = "kalman"

    def __init__(self, bundle: dict) -> None:
        self.filter = _KalmanFilter(bundle)

    def __getattr__(self, name):  # A, C, s, P, ... of the filter, as before the refactor
        if name == "filter":
            raise AttributeError(name)
        return getattr(self.filter, name)

    @property
    def inputSize(self) -> int:
        return self.filter.C.shape[0]

    def reset(self) -> None:
        self.filter.reset()

    def setDynamics(self, tau_s=None, processScale=None, dt=0.05) -> None:
        self.filter.setDynamics(tau_s, processScale, dt)

    @property
    def dynamics(self) -> dict:
        return {"tau_s": self.filter.tau_s, "processScale": self.filter.processScale}

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        return self.filter.step(x)


class LatentKalmanDecoder(CnnDecoder):
    """
    A CNN (or clench CNN) checkpoint with a "kalman" entry (tools/train_latent_kalman.py): the CNN's
    trunk turns the feature windows into its last hidden layer h (as CnnDecoder does before its output
    layer), and a Kalman filter observing h gives the velocity. The clench probability still comes from
    the CNN's own output layer, so clicks work as with the CNN.
    """

    kind = "latent_kalman"

    def __init__(self, checkpoint: dict) -> None:
        super().__init__(checkpoint)
        self.filter = _KalmanFilter(checkpoint["kalman"])
        if self.filter.C.shape[0] != self.model.config["nHidden"]:
            raise ValueError(f"the Kalman filter observes {self.filter.C.shape[0]} values, the CNN's hidden layer has "
                             f"{self.model.config['nHidden']}")

    def reset(self) -> None:
        self.filter.reset()

    def setDynamics(self, tau_s=None, processScale=None, dt=0.05) -> None:
        self.filter.setDynamics(tau_s, processScale, dt)

    @property
    def dynamics(self) -> dict:
        return {"tau_s": self.filter.tau_s, "processScale": self.filter.processScale}

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        self._buffer.append((x - self._mu) / self._sd)
        seq = self._torch.from_numpy(np.array(self._buffer, dtype=np.float32).T[None])  # (1, C, T)
        with self._torch.no_grad():
            h = self.model.inp(seq)
            for blk in self.model.blocks:
                h = h + blk(h)
            out = self.model.out(h)[0, :, -1].numpy()
            h = h[0, :, -1].numpy()
        if self.clickSettings is not None:
            self.clench = float(1 / (1 + np.exp(-out[2])))
        return self.filter.step(h)


class RnnDecoder(Decoder):
    """
    Recurrent network from a checkpoint (analysis/rnn_decoder.py save): one step per feature window,
    the recurrent state carried to the next, which equals one pass over the whole sequence. Optional
    conv blocks before the recurrent layer keep a buffer of their receptive field. Clench output and
    click settings as CnnDecoder.
    """

    kind = "rnn"
    WARM_WINDOWS = 10  # the training loss skipped each crop's first 10 windows (state from 0): clicks wait as long

    def __init__(self, checkpoint: dict) -> None:
        import torch

        from analysis.recurrent import RecurrentDecoder

        self._torch = torch
        torch.set_num_threads(1)
        self.clickSettings = checkpoint.get("clench")
        self.model = RecurrentDecoder(**checkpoint["rnn_config"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self._mu = checkpoint["mu"].numpy()
        self._sd = checkpoint["sd"].numpy()
        self._ymu = checkpoint["ymu"].numpy()
        self._ysd = checkpoint["ysd"].numpy()
        self.inputSize = len(self._mu)
        self._buffer: deque = deque(maxlen=self.model.convReceptive)
        self.reset()

    def reset(self) -> None:
        self._state = None
        self._steps = 0
        self._buffer.clear()

    @property
    def warm(self) -> bool:
        return self._steps >= max(self.WARM_WINDOWS, self.model.convReceptive)

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        self._buffer.append((x - self._mu) / self._sd)
        seq = self._torch.from_numpy(np.array(self._buffer, dtype=np.float32).T[None])  # (1, C, T)
        with self._torch.no_grad():
            h = self.model.inp(seq)
            for blk in self.model.blocks:
                h = h + blk(h)
            h = h[:, :, -1:].transpose(1, 2)
            y, self._state = self.model.rnn(h, self._state)
            out = self.model.readout(y, h)[0, -1].numpy()
        self._steps += 1
        v = out[:2] * self._ysd + self._ymu
        if self.clickSettings is not None:
            self.clench = float(1 / (1 + np.exp(-out[2])))
        return float(v[0]), float(v[1])


class RnnLatentKalmanDecoder(RnnDecoder):
    """
    A recurrent checkpoint with a "kalman" entry (tools/train_latent_kalman.py): a Kalman filter observing
    the recurrent output y (nHidden values per window) gives the velocity; the clench probability still
    comes from the network's own readout, so clicks work as with RnnDecoder.
    """

    kind = "rnn_latent_kalman"

    def __init__(self, checkpoint: dict) -> None:
        super().__init__(checkpoint)
        self.filter = _KalmanFilter(checkpoint["kalman"])
        if self.filter.C.shape[0] != self.model.config["nHidden"]:
            raise ValueError(f"the Kalman filter observes {self.filter.C.shape[0]} values, the recurrent output has "
                             f"{self.model.config['nHidden']}")

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "filter"):
            self.filter.reset()

    def setDynamics(self, tau_s=None, processScale=None, dt=0.05) -> None:
        self.filter.setDynamics(tau_s, processScale, dt)

    @property
    def dynamics(self) -> dict:
        return {"tau_s": self.filter.tau_s, "processScale": self.filter.processScale}

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        self._buffer.append((x - self._mu) / self._sd)
        seq = self._torch.from_numpy(np.array(self._buffer, dtype=np.float32).T[None])  # (1, C, T)
        with self._torch.no_grad():
            h = self.model.inp(seq)
            for blk in self.model.blocks:
                h = h + blk(h)
            h = h[:, :, -1:].transpose(1, 2)
            y, self._state = self.model.rnn(h, self._state)
            out = self.model.readout(y, h)[0, -1].numpy()
            y = y[0, -1].numpy().astype(np.float64)
        self._steps += 1
        if self.clickSettings is not None:
            self.clench = float(1 / (1 + np.exp(-out[2])))
        return self.filter.step(y)


DECODER_KINDS = {"linear": LinearDecoder, "kalman": KalmanDecoder}


def _loadCheckpoint(filePath: str) -> tuple[Decoder, LiveFeatures, dict]:
    """A CNN checkpoint (.pt), with features as it was trained on: log of the normalized envelopes, with the
    checkpoint's filter and channel-ratio settings."""
    try:
        import torch

        checkpoint = torch.load(filePath, map_location="cpu", weights_only=True)
        f = checkpoint["features"]
        # Filter and ratio settings are absent from older checkpoints, which used the defaults
        spec = {"fs": f["fs"], "win_s": f["win_s"], "step_s": f["step_s"], "level_tau_s": f["running_level_tau_s"],
                "log_inputs": f["log"], "highpass_hz": f.get("highpass_hz", 20.0), "lowpass_hz": f.get("lowpass_hz"),
                "notch_hz": f.get("notch_hz", 60.0), "n_harmonics": f.get("n_harmonics", 8),
                "ratios": f.get("ratios", False), "level_input": f.get("level_input", False),
                "bands": f.get("bands", []), "td_features": f.get("td_features", [])}
        features = LiveFeatures(f["channels"], spec)
        if "rnn_config" in checkpoint:
            decoder = RnnLatentKalmanDecoder(checkpoint) if "kalman" in checkpoint else RnnDecoder(checkpoint)
        else:
            decoder = LatentKalmanDecoder(checkpoint) if "kalman" in checkpoint else CnnDecoder(checkpoint)
    except (ImportError, OSError, RuntimeError, KeyError, TypeError, pickle.UnpicklingError) as e:
        raise ValueError(f"could not load CNN checkpoint {filePath}: {e!r}") from e
    if decoder.inputSize != features.inputSize:
        raise ValueError(f"the CNN takes {decoder.inputSize} channels but its features give {features.inputSize}")
    bundle = {"kind": decoder.kind, "channels": f["channels"], "trained_on": checkpoint.get("training"),
              "clench": checkpoint.get("clench")}
    return decoder, features, bundle


def loadDecoder(filePath: str) -> tuple[Decoder, LiveFeatures, dict]:
    """
    Load a decoder file: JSON (see above) or a CNN checkpoint (.pt).

    Returns
    -------
    (decoder, its feature pipeline, the file's contents)

    Raises
    ------
    ValueError if the file is unreadable or inconsistent.
    """
    if filePath.endswith(".pt"):
        return _loadCheckpoint(filePath)
    try:
        with open(filePath, encoding="utf-8") as f:
            bundle = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"could not read decoder {filePath}: {e}") from e
    if not isinstance(bundle, dict):
        raise ValueError("a decoder file must be a JSON object")
    missing = {"kind", "channels", "features"} - set(bundle)
    if missing:
        raise ValueError(f"decoder file is missing: {', '.join(sorted(missing))}")
    if bundle["kind"] not in DECODER_KINDS:
        raise ValueError(f"unknown decoder kind {bundle['kind']!r}; known: {', '.join(DECODER_KINDS)}")
    try:
        decoder = DECODER_KINDS[bundle["kind"]](bundle)
        features = LiveFeatures(bundle["channels"], bundle["features"])
    except (KeyError, TypeError) as e:
        raise ValueError(f"invalid decoder file: {e!r}") from e
    size = getattr(decoder, "inputSize", features.inputSize)
    if size != features.inputSize:
        raise ValueError(f"decoder takes {size} inputs but its features give {features.inputSize}")
    return decoder, features, bundle
