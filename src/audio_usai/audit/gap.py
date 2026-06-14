"""Sim-real gap computation.

Given the per-clip distribution of a metric on the simulator candidate vs
the real-audio reference, we report a single scalar ``g`` that locates the
simulator's central tendency in pooled-real-IQR units:

    g = (median_sim - median_real) / IQR_real

``|g| > 2`` means the distributions are essentially disjoint and the
simulator should not be relied upon as a regression-test source on that
metric. ``|g| < 1`` is the band of "looks like real call audio" we
report in the paper.

The same gap formula applies to Layer 2 routing metrics, with the
``threshold_iqr_mult=2.5`` convention used in the paper for the more
relaxed "routing-disjoint" check.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def median_and_iqr(values: list[float]) -> tuple[Optional[float], Optional[float]]:
    """Return ``(median, IQR)`` or ``(None, None)`` if empty / all None."""
    finite = [v for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return None, None
    arr = np.asarray(finite, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 75) - np.percentile(arr, 25))


def gap(sim_values: list[float], real_values: list[float]) -> Optional[float]:
    """Compute ``g = (median_sim - median_real) / IQR_real``.

    Returns ``None`` if either side is empty or the real IQR is zero.
    """
    med_sim, _ = median_and_iqr(sim_values)
    med_real, iqr_real = median_and_iqr(real_values)
    if med_sim is None or med_real is None:
        return None
    if iqr_real is None or iqr_real == 0:
        return None
    return (med_sim - med_real) / iqr_real


def asfs_disjoint(g_values: list[Optional[float]], threshold: float = 2.0) -> int:
    """Count Layer 1 metrics with ``|g| > threshold`` (default 2).

    ``ASFS-disjoint = 0`` means the simulator's signal distributions sit
    within one pooled-real-IQR of real on every panel metric.
    """
    return sum(1 for g in g_values if g is not None and abs(g) > threshold)


def routing_disjoint(g_values: list[Optional[float]], threshold: float = 2.5) -> int:
    """Count Layer 2 metrics outside ``IQR_real * threshold`` of real median.

    Slightly more relaxed than Layer 1 because routing metrics inherit
    additional sampling variance from the downstream model.
    """
    return asfs_disjoint(g_values, threshold)
