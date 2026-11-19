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


DECODER_KINDS = {"linear": LinearDecoder}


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
        decoder = CnnDecoder(checkpoint)
    except (ImportError, OSError, RuntimeError, KeyError, TypeError, pickle.UnpicklingError) as e:
        raise ValueError(f"could not load CNN checkpoint {filePath}: {e!r}") from e
    if decoder.inputSize != features.inputSize:
        raise ValueError(f"the CNN takes {decoder.inputSize} channels but its features give {features.inputSize}")
    bundle = {"kind": CnnDecoder.kind, "channels": f["channels"], "trained_on": checkpoint.get("training"),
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
