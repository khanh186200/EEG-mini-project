"""Shared synthetic EEG fixture for fitting the classical latency models."""

import numpy as np


N_TRAIN = 128
N_VALIDATION = 32
TIMES_S = np.linspace(-0.2, 0.8, 251)


def make_synthetic_eeg(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return balanced train/validation epochs and one held-out epoch, in volts."""
    n_epochs = N_TRAIN + N_VALIDATION + 1
    labels = np.arange(n_epochs) % 2
    epochs = np.random.default_rng(seed).standard_normal(
        (n_epochs, 127, len(TIMES_S)), dtype=np.float32,
    )
    peak = np.exp(-0.5 * ((TIMES_S - 0.3) / 0.06) ** 2).astype(np.float32)
    epochs[labels == 1] += peak
    epochs *= 10e-6
    return epochs, labels
