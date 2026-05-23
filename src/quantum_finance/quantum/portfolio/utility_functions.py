"""Utility functions for portfolio evaluation and transformations."""

from typing import Dict, Tuple, List
import numpy as np


def mean_variance_utility(weights: np.ndarray,
                          expected_returns: np.ndarray,
                          covariance: np.ndarray,
                          risk_aversion: float = 1.0) -> float:
    """U(w) = mu^T w - (lambda/2) w^T Sigma w (sign convention utility)."""
    mu = float(np.dot(expected_returns, weights))
    risk = float(weights @ covariance @ weights)
    return mu - 0.5 * risk_aversion * risk


def certainty_equivalent(utility: float,
                         risk_aversion: float = 1.0,
                         variance: float = 0.0) -> float:
    """CE for quadratic utility approximation."""
    return utility + 0.5 * risk_aversion * variance


def risk_contributions(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Marginal risk contributions: (Sigma w) * w."""
    sigma_w = covariance @ weights
    total_var = float(weights @ sigma_w)
    if total_var <= 1e-16:
        return np.zeros_like(weights)
    return (weights * sigma_w) / total_var


def risk_parity_target(weights_init: np.ndarray,
                       covariance: np.ndarray,
                       tol: float = 1e-6,
                       max_iter: int = 1000) -> np.ndarray:
    """
    Simple fixed-point iteration for risk parity (equal contributions).
    Not convex; use as heuristic initialisation.
    """
    w = np.abs(weights_init.copy())
    w = w / max(np.sum(w), 1e-12)
    n = len(w)
    target = np.ones(n) / n
    for _ in range(max_iter):
        rc = risk_contributions(w, covariance)
        if np.linalg.norm(rc - target, 1) < tol:
            break
        adjust = target / np.clip(rc, 1e-8, None)
        w = w * np.sqrt(adjust)
        w = w / max(np.sum(w), 1e-12)
    return w


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    s = float(np.sum(weights))
    if abs(s) < 1e-12:
        return np.zeros_like(weights)
    return weights / s


def bitstring_to_equal_weights(bitstring: str, num_assets: int) -> np.ndarray:
    """Map binary selection to equal allocation across selected assets."""
    w = np.zeros(num_assets)
    sel = [i for i, b in enumerate(bitstring[:num_assets]) if b == '1']
    if sel:
        w[sel] = 1.0 / len(sel)
    return w


def discretize_weights_to_bits(weights: np.ndarray, threshold: float = 1e-3) -> str:
    """Discretize continuous weights to selection bits by thresholding."""
    return ''.join('1' if w > threshold else '0' for w in weights)
