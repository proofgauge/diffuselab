"""Declarative preset table and simulation driver for diffuselab."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .diffusion import (
    GMM,
    SAMPLERS,
    MixtureModel,
    SampleResult,
    chamfer_distance,
    distance_to_manifold,
    fit_reflow,
    get_distribution,
    mode_coverage,
    path_lengths,
    sample_flow,
    sample_rectified,
    sample_vp,
    sliced_wasserstein,
    straightness_ratio,
)


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    distribution: str
    sampler: str
    steps: int
    particles: int = 900
    seed: int = 11
    cfg_scale: float = 1.0
    class_modes: tuple[int, ...] | None = None
    cfg_sweep: tuple[float, ...] = ()
    view: str = "trajectories"  # trajectories | sweep | field
    extent: float = 3.4


PRESET_LIST: tuple[Preset, ...] = (
    Preset("ddpm-eight-gaussians", "DDPM · Eight Gaussians",
           "50-step stochastic reverse SDE coalescing Gaussian noise into 8 glowing modes",
           "eight-gaussians", "ddpm", 50, particles=1000, seed=3),
    Preset("ddim-two-moons", "DDIM · Two Moons",
           "Deterministic 20-step probability-flow ODE carving crisp interlocking crescents",
           "two-moons", "ddim", 20, particles=1100, seed=5),
    Preset("flow-matching-spiral", "Flow Matching · Double Spiral",
           "Optimal-transport velocity field carrying noise along smooth streamlines",
           "double-spiral", "flow-matching", 24, particles=1100, seed=8),
    Preset("rectified-flow-4step", "Rectified Flow · Checkerboard",
           "Reflow-straightened trajectories generating a sharp checkerboard in 4 Euler steps",
           "checkerboard", "rectified-flow", 4, particles=1200, seed=2, extent=3.2),
    Preset("cfg-guidance-sweep", "Classifier-Free Guidance · w = 1 → 7.5",
           "Guided DDIM: stronger guidance sharpens the conditioned mode, trading diversity",
           "eight-gaussians", "ddim", 30, particles=700, seed=4, cfg_scale=1.0,
           class_modes=(0,), cfg_sweep=(1.0, 2.5, 5.0, 7.5), view="sweep"),
    Preset("score-vector-field", "Score Field · Concentric Rings",
           "High-resolution quiver and streamlines of ∇ₓ log pₜ(x) with DDIM samples",
           "concentric-rings", "ddim", 40, particles=900, seed=6, view="field"),
)
PRESETS = {p.key: p for p in PRESET_LIST}
PRESET_KEYS = tuple(PRESETS)
DEFAULT_PRESET = PRESET_LIST[0].key

SAMPLER_LABELS = {
    "ddpm": "DDPM reverse SDE",
    "ddim": "DDIM prob-flow ODE",
    "flow-matching": "Flow Matching (OT)",
    "rectified-flow": "Rectified Flow (reflow)",
}


def get_preset(key: str) -> Preset:
    if key not in PRESETS:
        raise KeyError(f"unknown preset {key!r}; choose from {list(PRESET_KEYS)}")
    return PRESETS[key]


def list_presets() -> tuple[Preset, ...]:
    return PRESET_LIST


@lru_cache(maxsize=8)
def _reflow(distribution: str):
    return fit_reflow(MixtureModel(get_distribution(distribution)), n_pairs=3000, bandwidth=0.05)


@dataclass
class RunResult:
    preset: Preset
    gmm: GMM
    runs: list[SampleResult]  # one per sweep entry, else a single run
    labels: list[str]
    reference: np.ndarray
    metrics: dict
    per_run: list[dict]


def _run_one(p: Preset, x0: np.ndarray, sampler: str, steps: int, cfg: float,
             rng: np.random.Generator) -> SampleResult:
    gmm = get_distribution(p.distribution)
    model = MixtureModel(gmm, p.class_modes)
    uncond = MixtureModel(gmm) if p.class_modes is not None else None
    if sampler == "ddpm":
        return sample_vp(model, x0, steps, True, cfg, uncond, rng)
    if sampler == "ddim":
        return sample_vp(model, x0, steps, False, cfg, uncond, rng)
    if sampler == "flow-matching":
        return sample_flow(model, x0, steps, cfg, uncond)
    if sampler == "rectified-flow":
        return sample_rectified(_reflow(p.distribution), x0, steps)
    raise ValueError(f"unknown sampler {sampler!r}; choose from {list(SAMPLERS)}")


def _metrics_for(res: SampleResult, gmm: GMM, reference: np.ndarray, class_modes) -> dict:
    final = res.final
    target = gmm
    if class_modes is not None:
        mask = np.isin(gmm.labels, class_modes)
        sub_means = gmm.means[mask]
        d = np.sqrt(((final[:, None, :] - sub_means[None]) ** 2).sum(-1)).min(axis=1)
        spread = float(d.mean())
    else:
        spread = None
    m = {
        "nfe": res.nfe,
        "steps": int(len(res.times) - 1),
        "straightness": straightness_ratio(res.trajectory),
        "chamfer": chamfer_distance(final, reference),
        "sliced_wasserstein": sliced_wasserstein(final, reference),
        "mode_coverage_pct": mode_coverage(final, target),
    }
    if spread is not None:
        m["class_spread"] = spread
        c = final.mean(axis=0)
        m["cluster_rms"] = float(np.sqrt(((final - c) ** 2).sum(-1).mean()))
    return m


def simulate(key: str = DEFAULT_PRESET, *, steps: int | None = None, cfg_scale: float | None = None,
             particles: int | None = None, seed: int | None = None,
             sampler: str | None = None) -> RunResult:
    p = get_preset(key)
    over = {}
    if steps is not None:
        over["steps"] = int(min(max(steps, 1), 400))
    if cfg_scale is not None:
        over["cfg_scale"] = float(min(max(cfg_scale, 0.0), 15.0))
    if particles is not None:
        over["particles"] = int(min(max(particles, 50), 3000))
    if seed is not None:
        over["seed"] = int(seed)
    if sampler is not None:
        if sampler not in SAMPLERS:
            raise ValueError(f"unknown sampler {sampler!r}; choose from {list(SAMPLERS)}")
        over["sampler"] = sampler
    p = replace(p, **over)

    gmm = get_distribution(p.distribution)
    rng = np.random.default_rng(p.seed)
    x0 = rng.standard_normal((p.particles, 2))
    ref_rng = np.random.default_rng(1234)
    reference, ref_labels = gmm.sample(max(p.particles, 800), ref_rng)
    metric_ref = reference
    if p.class_modes is not None:
        metric_ref = reference[np.isin(ref_labels, p.class_modes)]

    runs: list[SampleResult] = []
    labels: list[str] = []
    per_run: list[dict] = []
    if p.view == "sweep" and p.cfg_sweep:
        sweep = p.cfg_sweep
        if cfg_scale is not None and p.cfg_scale not in sweep:
            sweep = tuple(sorted(set(sweep) | {p.cfg_scale}))
        for w in sweep:
            r = _run_one(replace(p, class_modes=p.class_modes), x0, p.sampler, p.steps, w,
                         np.random.default_rng(p.seed + 1))
            runs.append(r)
            labels.append(f"w = {w:g}")
            mm = _metrics_for(r, gmm, metric_ref, p.class_modes)
            mm["cfg_scale"] = w
            per_run.append(mm)
        metrics = dict(per_run[0])
        metrics["cfg_scale"] = sweep[-1]
        metrics["sweep"] = list(sweep)
    else:
        r = _run_one(p, x0, p.sampler, p.steps, p.cfg_scale, np.random.default_rng(p.seed + 1))
        runs.append(r)
        labels.append(SAMPLER_LABELS[p.sampler])
        metrics = _metrics_for(r, gmm, metric_ref, p.class_modes)
        metrics["cfg_scale"] = p.cfg_scale
        per_run.append(metrics)

    # curves for the bottom strip: mean distance to manifold & cumulative straightness vs t
    main = runs[-1] if p.view == "sweep" else runs[0]
    ref_small = reference[:400]
    dist_curve = [float(distance_to_manifold(main.trajectory[i], ref_small).mean())
                  for i in range(len(main.times))]
    plen = path_lengths(main.trajectory)
    disp = np.linalg.norm(main.trajectory - main.trajectory[0], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(disp > 0.15, plen / np.maximum(disp, 1e-9), np.nan)
    straight_curve = [float(np.nanmean(ratio[i])) if np.isfinite(ratio[i]).any() else 1.0
                      for i in range(len(main.times))]
    metrics["distance_curve"] = dist_curve
    metrics["straightness_curve"] = straight_curve
    metrics["times"] = [float(t) for t in main.times]
    metrics["sampler"] = p.sampler
    metrics["particles"] = p.particles
    metrics["seed"] = p.seed
    return RunResult(p, gmm, runs, labels, reference, metrics, per_run)


def telemetry(run: RunResult) -> dict:
    p = run.preset
    m = run.metrics
    out = {
        "preset": p.key,
        "distribution": p.distribution,
        "sampler": p.sampler,
        "steps": m["steps"],
        "nfe": m["nfe"],
        "straightness": round(m["straightness"], 4),
        "chamfer": round(m["chamfer"], 4),
        "sliced_wasserstein": round(m["sliced_wasserstein"], 4),
        "mode_coverage_pct": round(m["mode_coverage_pct"], 1),
        "cfg_scale": m["cfg_scale"],
        "particles": p.particles,
        "seed": p.seed,
    }
    if p.view == "sweep":
        out["sweep"] = [
            {"cfg_scale": r["cfg_scale"], "cluster_rms": round(r["cluster_rms"], 4),
             "class_spread": round(r["class_spread"], 4),
             "mode_coverage_pct": round(r["mode_coverage_pct"], 1)}
            for r in run.per_run
        ]
    return out


def analysis_json(run: RunResult) -> dict:
    out = telemetry(run)
    out["times"] = [round(t, 4) for t in run.metrics["times"]]
    out["distance_curve"] = [round(v, 4) for v in run.metrics["distance_curve"]]
    out["straightness_curve"] = [round(v, 4) for v in run.metrics["straightness_curve"]]
    stride = max(1, run.preset.particles // 150)
    out["trajectories"] = [
        {"label": lab, "points": np.round(r.trajectory[:: max(1, len(r.times) // 24), ::stride], 4).tolist()}
        for lab, r in zip(run.labels, run.runs, strict=True)
    ]
    return out


__all__ = [
    "DEFAULT_PRESET", "PRESETS", "PRESET_KEYS", "PRESET_LIST", "SAMPLER_LABELS", "Preset",
    "RunResult", "analysis_json", "get_preset", "list_presets", "simulate", "telemetry",
]
