"""Loss shared by model tuning and validation scoring."""

import numpy as np

from .config import TAUS


def pinball(y, prediction, taus=TAUS):
    error = y - prediction
    return np.maximum(np.asarray(taus) * error, (np.asarray(taus) - 1) * error)
