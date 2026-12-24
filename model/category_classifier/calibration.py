"""Probability calibration (Temperature Scaling) and open-set threshold selection."""

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.optimize import minimize_scalar


class TemperatureScaler:
    """Fits scalar temperature T > 0 on independent calibration logits to minimize NLL."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    @staticmethod
    def _softmax(logits: np.ndarray, T: float) -> np.ndarray:
        z = logits / T
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        def nll(t: float) -> float:
            p = np.clip(self._softmax(logits, t), 1e-12, 1.0)
            return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return self._softmax(logits, self.temperature)


def select_rejection_threshold(
    known_calib_scores: np.ndarray,
    dev_unknown_scores: np.ndarray,
    score_direction: str,
    target_known_acceptance: float = 0.95,
) -> Dict[str, float]:
    """Select global rejection threshold on known_calib + dev_unknown at target known acceptance."""
    if score_direction == "higher_is_known":
        th = float(np.quantile(known_calib_scores, 1.0 - target_known_acceptance))
        known_acc_rate = float((known_calib_scores >= th).mean())
        unk_rej_rate = float((dev_unknown_scores < th).mean())
    else:
        th = float(np.quantile(known_calib_scores, target_known_acceptance))
        known_acc_rate = float((known_calib_scores <= th).mean())
        unk_rej_rate = float((dev_unknown_scores > th).mean())

    return {
        "threshold": round(th, 6),
        "target_known_acceptance": target_known_acceptance,
        "calib_known_acceptance": round(known_acc_rate, 4),
        "dev_unknown_rejection": round(unk_rej_rate, 4),
    }

