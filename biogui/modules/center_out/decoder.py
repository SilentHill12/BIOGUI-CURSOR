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

To add a model (an MLP, a CNN): write a Decoder subclass and add it to DECODER_KINDS.
The rest of the closed loop only calls predict().

Pure Python + numpy, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod

import numpy as np

from .live_features import LiveFeatures


class Decoder(ABC):
    """Interface of a decoder."""

    kind: str = ""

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


DECODER_KINDS = {"linear": LinearDecoder}


def loadDecoder(filePath: str) -> tuple[Decoder, LiveFeatures, dict]:
    """
    Load a decoder file.

    Returns
    -------
    (decoder, its feature pipeline, the file's contents)

    Raises
    ------
    ValueError if the file is unreadable or inconsistent.
    """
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
