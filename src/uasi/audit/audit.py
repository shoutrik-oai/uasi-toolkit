"""Top-level audit orchestration.

Loads sim + reference manifests, computes per-clip Layer 1 (signal panel)
and Layer 2 (routing panel, across the available VAD ensemble), aggregates
per-metric distributions, computes the sim-real gap, and emits a Report
whose verdict is UASI-safe iff ``ASFS-disjoint == 0`` AND
``routing-disjoint == 0``.

Layer 2 cross-model rule: a Layer 2 metric is "FAIL" only if every
available VAD agrees ``|g| > threshold``. One-VAD disagreement → WARN.
Converts the audit from "Silero says so" into "the streaming-VAD paradigm
says so".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .audio_io import read_mono_f32
from .gap import asfs_disjoint, gap, median_and_iqr
from .layer1_signal import LAYER1_METRICS
from .layer2_routing import L2_DIST_METRICS, L2_GT_METRICS
from .reference import download_reference
from .vads import FRAME_S as VAD_FRAME_S
from .vads import VAD_FUNCTIONS, get_available_vads

L1_GAP_THRESHOLD = 2.0
L2_GAP_THRESHOLD = 2.5


# ----------------------------------------------------------------------------
# Result types
# ----------------------------------------------------------------------------

@dataclass
class MetricResult:
    name: str
    layer: str
    sim_median: Optional[float] = None
    real_median: Optional[float] = None
    real_iqr: Optional[float] = None
    g: Optional[float] = None
    passed: Optional[bool] = None
    warn: bool = False
    per_model: dict[str, dict[str, Optional[float]]] = field(default_factory=dict)
    notes: str = ""


@dataclass
class Report:
    sim_manifest: str
    reference: str
    n_sim: int
    n_ref: int
    metrics: list[MetricResult]
    available_vads: list[str] = field(default_factory=list)
    asfs_disjoint: int = 0
    routing_disjoint: int = 0

    def is_safe(self) -> bool:
        return self.asfs_disjoint == 0 and self.routing_disjoint == 0

    def to_dict(self) -> dict:
        return {
            "sim_manifest": self.sim_manifest,
            "reference": self.reference,
            "n_sim": self.n_sim, "n_ref": self.n_ref,
            "available_vads": self.available_vads,
            "asfs_disjoint": self.asfs_disjoint,
            "routing_disjoint": self.routing_disjoint,
            "verdict": "UASI-safe" if self.is_safe() else "UASI-unsafe",
            "metrics": [
                {
                    "name": m.name, "layer": m.layer,
                    "sim_median": m.sim_median, "real_median": m.real_median,
                    "real_iqr": m.real_iqr, "g": m.g,
                    "passed": m.passed, "warn": m.warn,
                    "per_model": m.per_model, "notes": m.notes,
                }
                for m in self.metrics
            ],
        }

    def format_text(self) -> str:
        lines = [
            f"UASI report for {Path(self.sim_manifest).stem} "
            f"(n_sim={self.n_sim}, n_ref={self.n_ref})",
            f"VAD ensemble: {self.available_vads or '(none available)'}",
            "─" * 60,
        ]
        for label, layer in (("Layer 1 (signal faithfulness)", "signal"),
                             ("Layer 2 (routing faithfulness)", "routing")):
            block = [m for m in self.metrics if m.layer == layer]
            if not block:
                continue
            n_fail = sum(1 for m in block if m.passed is False)
            n_warn = sum(1 for m in block if m.warn)
            verdict = ("PASS" if n_fail == 0 else f"FAIL on {n_fail} of {len(block)}")
            lines.append(f"{label}: {verdict}"
                         + (f" (+{n_warn} WARN)" if n_warn else ""))
            for m in block:
                gstr = f"g = {m.g:+.2f}" if m.g is not None else "  -  "
                mark = "—"
                if m.passed is True and m.warn:
                    mark = "⚠"
                elif m.passed is True:
                    mark = "✅"
                elif m.passed is False:
                    mark = "❌"
                detail = ""
                if m.per_model:
                    parts = []
                    for v, vals in m.per_model.items():
                        g_v = vals.get("g")
                        if g_v is None:
                            continue
                        parts.append(f"{v}:{g_v:+.2f}")
                    if parts:
                        detail = " [" + " ".join(parts) + "]"
                lines.append(f"  {m.name:<28s} {gstr}  {mark}{detail}")
            lines.append("")
        lines += [
            "━" * 60,
            f"VERDICT: {'UASI-SAFE' if self.is_safe() else 'UASI-UNSAFE'}",
            f"ASFS-disjoint = {self.asfs_disjoint}, "
            f"routing-disjoint = {self.routing_disjoint}",
            "━" * 60,
        ]
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Per-clip computation
# ----------------------------------------------------------------------------

_REQUIRED_SAMPLE_FIELDS = ("wav_path",)


def _validate_manifest(manifest: dict, source: Path) -> dict:
    """Validate against the schema documented in docs/MANIFEST.md.

    Raises ValueError with a pointer to the schema doc on any structural
    problem, so the user sees a real error rather than a silent 0-clip run.
    """
    if not isinstance(manifest, dict):
        raise ValueError(
            f"{source}: manifest must be a JSON object with a 'samples' list "
            f"(see docs/MANIFEST.md). Got top-level type {type(manifest).__name__}."
        )
    samples = manifest.get("samples")
    if samples is None:
        raise ValueError(
            f"{source}: manifest is missing the required 'samples' field "
            f"(see docs/MANIFEST.md)."
        )
    if not isinstance(samples, list):
        raise ValueError(
            f"{source}: 'samples' must be a JSON list "
            f"(see docs/MANIFEST.md). Got type {type(samples).__name__}."
        )
    if len(samples) == 0:
        raise ValueError(
            f"{source}: 'samples' is empty. At least 1 clip is required; "
            f"50 is recommended (see docs/MANIFEST.md)."
        )
    for i, s in enumerate(samples):
        if not isinstance(s, dict):
            raise ValueError(
                f"{source}: samples[{i}] is not a JSON object "
                f"(see docs/MANIFEST.md)."
            )
        for field in _REQUIRED_SAMPLE_FIELDS:
            if not s.get(field):
                raise ValueError(
                    f"{source}: samples[{i}] is missing required field "
                    f"'{field}' (see docs/MANIFEST.md)."
                )
    return manifest


def _load_manifest(p: Path) -> dict:
    return _validate_manifest(json.loads(p.read_text()), p)


def _per_clip_compute(samples_list: list[dict], available_vads: list[str]):
    """Walk per clip and return:
        L1: {metric_name -> [per-clip values]}
        L2: {metric_name -> {vad_name -> [per-clip values]}}
    """
    l1: dict[str, list[Optional[float]]] = {n: [] for n in LAYER1_METRICS}
    l2: dict[str, dict[str, list[Optional[float]]]] = {
        n: {v: [] for v in available_vads}
        for n in (list(L2_GT_METRICS) + list(L2_DIST_METRICS))
    }
    for s in samples_list:
        try:
            samples, sr = read_mono_f32(s["wav_path"])
        except Exception:
            for name in LAYER1_METRICS:
                l1[name].append(None)
            for name in l2:
                for v in available_vads:
                    l2[name][v].append(None)
            continue
        for name, fn in LAYER1_METRICS.items():
            try:
                l1[name].append(fn(samples, sr))
            except Exception:
                l1[name].append(None)
        gt_timeline = (s.get("ground_truth") or {}).get("timeline") or []
        duration = float(s.get("duration_s") or (len(samples) / sr))
        for vad_name in available_vads:
            try:
                mask = VAD_FUNCTIONS[vad_name](samples, sr)
            except Exception:
                mask = None
            for m_name, fn in L2_GT_METRICS.items():
                if mask is None:
                    l2[m_name][vad_name].append(None)
                else:
                    try:
                        l2[m_name][vad_name].append(
                            fn(mask, gt_timeline, duration, VAD_FRAME_S)
                        )
                    except Exception:
                        l2[m_name][vad_name].append(None)
            for m_name, fn in L2_DIST_METRICS.items():
                if mask is None:
                    l2[m_name][vad_name].append(None)
                else:
                    try:
                        l2[m_name][vad_name].append(fn(mask, VAD_FRAME_S))
                    except Exception:
                        l2[m_name][vad_name].append(None)
    return l1, l2


# ----------------------------------------------------------------------------
# Top-level
# ----------------------------------------------------------------------------

def audit_simulator(sim_manifest, reference=None) -> Report:
    sim_path = Path(sim_manifest)
    sim = _load_manifest(sim_path)
    sim_samples = sim.get("samples") or []

    if reference is None:
        reference = download_reference("hvb")
    ref_path = Path(reference)
    ref = _load_manifest(ref_path)
    ref_samples = ref.get("samples") or []

    available_vads = get_available_vads()
    print(f"[uasi] VAD ensemble: {available_vads}")

    print(f"[uasi] per-clip metrics on {len(sim_samples)} sim clips...")
    sim_l1, sim_l2 = _per_clip_compute(sim_samples, available_vads)
    print(f"[uasi] per-clip metrics on {len(ref_samples)} reference clips...")
    ref_l1, ref_l2 = _per_clip_compute(ref_samples, available_vads)

    metrics: list[MetricResult] = []
    l1_g_values: list[Optional[float]] = []

    for name in LAYER1_METRICS:
        sim_med, _ = median_and_iqr(sim_l1[name])
        real_med, real_iqr = median_and_iqr(ref_l1[name])
        g = gap(sim_l1[name], ref_l1[name])
        passed = (g is None) or (abs(g) <= L1_GAP_THRESHOLD)
        m = MetricResult(name=name, layer="signal",
                         sim_median=sim_med, real_median=real_med,
                         real_iqr=real_iqr, g=g, passed=passed)
        if g is None:
            m.notes = "metric unavailable (Praat missing or clip too short)"
        metrics.append(m)
        l1_g_values.append(g)

    for name in list(L2_GT_METRICS) + list(L2_DIST_METRICS):
        per_model: dict[str, dict[str, Optional[float]]] = {}
        outside_count = 0
        valid_models = 0
        any_g: Optional[float] = None
        for v in available_vads:
            sim_vals = sim_l2[name][v]
            ref_vals = ref_l2[name][v]
            sim_med, _ = median_and_iqr(sim_vals)
            real_med, real_iqr = median_and_iqr(ref_vals)
            g_v = gap(sim_vals, ref_vals)
            per_model[v] = {
                "sim_median": sim_med, "real_median": real_med,
                "real_iqr": real_iqr, "g": g_v,
            }
            if g_v is None:
                continue
            valid_models += 1
            if any_g is None or abs(g_v) > abs(any_g):
                any_g = g_v
            if abs(g_v) > L2_GAP_THRESHOLD:
                outside_count += 1
        if valid_models == 0:
            passed: Optional[bool] = None
            warn = False
            notes = "no available VAD produced a finite gap (missing GT?)"
        elif outside_count == valid_models:
            passed = False
            warn = False
            notes = f"all {valid_models} VADs say |g| > {L2_GAP_THRESHOLD}"
        elif outside_count > 0:
            passed = True
            warn = True
            notes = f"{outside_count} of {valid_models} VADs flag |g| > {L2_GAP_THRESHOLD}"
        else:
            passed = True
            warn = False
            notes = ""
        m = MetricResult(name=name, layer="routing",
                         sim_median=None, real_median=None, real_iqr=None,
                         g=any_g, passed=passed, warn=warn,
                         per_model=per_model, notes=notes)
        metrics.append(m)

    asfs = asfs_disjoint(l1_g_values, threshold=L1_GAP_THRESHOLD)
    routing = sum(
        1 for m in metrics
        if m.layer == "routing" and m.passed is False
    )

    return Report(
        sim_manifest=str(sim_path),
        reference=str(ref_path),
        n_sim=len(sim_samples),
        n_ref=len(ref_samples),
        metrics=metrics,
        available_vads=available_vads,
        asfs_disjoint=asfs,
        routing_disjoint=routing,
    )
