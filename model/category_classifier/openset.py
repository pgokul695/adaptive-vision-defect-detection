"""Open-set novelty scoring methods for Stage 1 product routing."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class OpenSetScorer:
    """Computes open-set novelty/knownness scores from embeddings, logits, and probabilities.

    All methods follow an explicit score direction:
      - 'higher_is_known': higher score => more likely known (e.g. MSP, Margin, Energy_neg)
      - 'higher_is_unknown': higher score => more likely unknown (e.g. CosineDist, EuclideanDist, Mahalanobis)
    """

    METHODS = (
        "msp",
        "margin",
        "cosine_distance",
        "euclidean_distance",
        "mahalanobis",
        "energy",
    )

    def __init__(self, reg_cov: float = 1e-2) -> None:
        self.reg_cov = reg_cov
        self.class_means_: Optional[np.ndarray] = None
        self.class_means_norm_: Optional[np.ndarray] = None
        self.inv_cov_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "OpenSetScorer":
        """Fit class prototypes and regularized shared precision matrix on permitted training data only."""
        classes = np.sort(np.unique(y_train))
        self.classes_ = classes
        means = []
        centered_parts = []
        for c in classes:
            Xc = X_train[y_train == c]
            mu = Xc.mean(axis=0)
            means.append(mu)
            centered_parts.append(Xc - mu)

        self.class_means_ = np.stack(means, axis=0)  # [C, D]
        norms = np.linalg.norm(self.class_means_, axis=1, keepdims=True) + 1e-12
        self.class_means_norm_ = self.class_means_ / norms

        centered = np.vstack(centered_parts)
        cov = np.cov(centered, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        reg = self.reg_cov * np.trace(cov) / max(1, cov.shape[0])
        cov_reg = cov + max(reg, 1e-6) * np.eye(cov.shape[0])
        self.inv_cov_ = np.linalg.pinv(cov_reg)
        return self

    def score(
        self,
        method: str,
        X: np.ndarray,
        probs: Optional[np.ndarray] = None,
        logits: Optional[np.ndarray] = None,
        temperature: float = 1.0,
    ) -> Tuple[np.ndarray, str]:
        """Return (scores, score_direction)."""
        if method == "msp":
            if probs is None:
                raise ValueError("MSP requires valid probabilities.")
            return np.max(probs, axis=1), "higher_is_known"

        elif method == "margin":
            if probs is None or probs.shape[1] < 2:
                raise ValueError("Margin requires >=2 class probabilities.")
            part = np.sort(probs, axis=1)
            return part[:, -1] - part[:, -2], "higher_is_known"

        elif method == "cosine_distance":
            assert self.class_means_norm_ is not None
            X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
            sims = X_norm @ self.class_means_norm_.T
            return 1.0 - np.max(sims, axis=1), "higher_is_unknown"

        elif method == "euclidean_distance":
            assert self.class_means_ is not None
            dists = np.linalg.norm(X[:, None, :] - self.class_means_[None, :, :], axis=2)
            return np.min(dists, axis=1), "higher_is_unknown"

        elif method == "mahalanobis":
            assert self.class_means_ is not None and self.inv_cov_ is not None
            min_d = np.full(X.shape[0], np.inf, dtype=np.float64)
            for c_idx in range(self.class_means_.shape[0]):
                diff = X - self.class_means_[c_idx]
                d = np.einsum("nd,dd,nd->n", diff, self.inv_cov_, diff)
                min_d = np.minimum(min_d, np.sqrt(np.maximum(d, 0.0)))
            return min_d, "higher_is_unknown"

        elif method == "energy":
            if logits is None:
                raise ValueError("Energy score requires classifier logits.")
            # Negative energy: higher = more likely known
            t = float(temperature)
            scaled = logits / t
            m = np.max(scaled, axis=1, keepdims=True)
            energy_known = t * (m.squeeze(1) + np.log(np.sum(np.exp(scaled - m), axis=1)))
            return energy_known, "higher_is_known"

        else:
            raise ValueError(f"Unknown open-set method: {method}")

