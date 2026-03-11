"""Online ridge regression learner for estimating a latent target vector.

This module contains the core learning algorithm used by play mode to
incrementally learn the target word's embedding direction from user guesses.

Data flow:
  For each guess -> build observation (vec, target, weights) -> partial_fit
  Pairwise constraints -> partial_fit on direction differences
  Repulsion from negative guesses -> partial_fit on negated vectors
  Result: target_vector() returns estimated direction, confidence() returns reliability
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OnlineObservation:
    """One processed guess observation for the online learner."""

    vec: np.ndarray
    target: float
    abs_weight: float
    pair_weight: float
    has_explicit_rank: bool
    negativity: float


@dataclass
class OnlineTargetLearner:
    """Lightweight online ridge learner for a latent target vector.

    Uses weighted recursive least-squares (RLS) to incrementally learn
    a direction in embedding space from noisy similarity observations.
    """

    dim: int
    ridge_lambda: float = 2.0

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.a_inv = (np.eye(self.dim, dtype=np.float32) / float(self.ridge_lambda)).astype(np.float32)
        self.b = np.zeros(self.dim, dtype=np.float32)
        self.update_count = 0
        self.signal_mass = 0.0

    def partial_fit(self, x: np.ndarray, y: float, weight: float = 1.0) -> None:
        """One-step weighted recursive least-squares update."""
        if weight <= 0:
            return

        x = np.asarray(x, dtype=np.float32)
        scale = float(np.sqrt(weight))
        xw = x * scale
        yw = float(y) * scale

        ax = self.a_inv @ xw
        denom = float(1.0 + xw @ ax)
        if denom <= 1e-9:
            return

        self.a_inv -= np.outer(ax, ax).astype(np.float32) / denom
        self.b += xw * yw
        self.update_count += 1
        self.signal_mass += min(float(weight), 1.5)

    def target_vector(self) -> np.ndarray | None:
        z = self.a_inv @ self.b
        norm = float(np.linalg.norm(z))
        if norm <= 1e-9:
            return None
        return (z / norm).astype(np.float32)

    def candidate_uncertainties(self, X: np.ndarray) -> np.ndarray:
        """Posterior predictive variance for each candidate direction.

        X: (n_candidates, dim) matrix of unit candidate vectors.
        Returns: (n_candidates,) array of variances (higher = more uncertain).

        This is the diagonal of X @ a_inv @ X.T, computed efficiently as
        row-wise dot products: sum(X * (X @ a_inv), axis=1).
        """
        X = np.asarray(X, dtype=np.float32)
        return np.sum(X * (X @ self.a_inv), axis=1).astype(np.float32)

    def confidence(self) -> float:
        if self.signal_mass <= 1e-9:
            return 0.0

        sample_conf = 1.0 - float(np.exp(-self.signal_mass / 7.0))
        mean_var = float(np.trace(self.a_inv)) / float(self.dim)
        precision_conf = 1.0 / (1.0 + 8.0 * mean_var)
        return float(np.clip(0.65 * sample_conf + 0.35 * precision_conf, 0.0, 1.0))
