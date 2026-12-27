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
           "Linear flow-matching field carrying noise along smooth streamlines",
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
    "flow-matching": "Flow Matching (linear)",
    "rectified-flow": "Rectified Flow (reflow)",
}


def get_preset(key: str) -> Preset:
    if key not in PRESETS:
        raise KeyError(f"unknown preset {key!r}; choose from {list(PRESET_KEYS)}")
    return PRESETS[key]


def list_presets() -> tuple[Preset, ...]:
    return PRESET_LIST


@lru_cache(maxsize=8)
def _reflow(distribution: str, class_modes: tuple[int, ...] | None, cfg_scale: float):
    gmm = get_distribution(distribution)
    return fit_reflow(
        MixtureModel(gmm, class_modes), n_pairs=3000, bandwidth=0.05,
        uncond=MixtureModel(gmm) if class_modes is not None else None, cfg_scale=cfg_scale,
    )


@dataclass
class RunResult:
    preset: Preset
    gmm: GMM
    runs: list[SampleResult]  # one per sweep entry, else a single run
    labels: list[str]
    reference: np.ndarray
    metrics: dict
    per_run: list[dict]
    metric_reference: np.ndarray
    summary_run: int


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
        field = _reflow(p.distribution, p.class_modes, cfg if p.class_modes is not None else 1.0)
        result = sample_rectified(field, x0, steps)
        result.guided = p.class_modes is not None and cfg != 1.0
        return result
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
        if not np.isfinite(cfg_scale):
            raise ValueError("cfg_scale must be finite")
        if p.class_modes is not None:
            over["cfg_scale"] = float(min(max(cfg_scale, 0.0), 15.0))
    if particles is not None:
        over["particles"] = int(min(max(particles, 50), 3000))
    if seed is not None:
        if seed < 0:
            raise ValueError("seed must be non-negative")
        over["seed"] = int(seed)
    if sampler is not None:
        if sampler not in SAMPLERS:
            raise ValueError(f"unknown sampler {sampler!r}; choose from {list(SAMPLERS)}")
        over["sampler"] = sampler
    base = p
    p = replace(base, **over)
    if p.view != "sweep" and (p.sampler, p.steps) != (base.sampler, base.steps):
        title = "VP Score Field" if p.view == "field" else SAMPLER_LABELS[p.sampler]
        target = p.distribution.replace("-", " ").title()
        p = replace(
            p, title=f"{title} · {target}",
            tagline=f"{SAMPLER_LABELS[p.sampler]} · {p.steps} integration steps · seed {p.seed}",
        )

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
    sweep = tuple(sorted(set(p.cfg_sweep) | {p.cfg_scale}))
    if p.view == "sweep":
        p = replace(
            p, cfg_sweep=sweep,
            title=f"Classifier-Free Guidance · w = {sweep[0]:g} → {sweep[-1]:g}",
            tagline=f"{SAMPLER_LABELS[p.sampler]} · highlighted panel supplies both curves",
        )
    for w in sweep:
        # Common random numbers isolate the effect of guidance in a stochastic sweep.
        result = _run_one(p, x0, p.sampler, p.steps, w, np.random.default_rng(p.seed + 1))
        runs.append(result)
        labels.append(f"w = {w:g}" if p.view == "sweep" else SAMPLER_LABELS[p.sampler])
        row = _metrics_for(result, gmm, metric_ref, p.class_modes)
        row["cfg_scale"] = w
        per_run.append(row)

    # The selected panel supplies every headline metric and both curves.
    summary_run = sweep.index(p.cfg_scale)
    main = runs[summary_run]
    metrics = dict(per_run[summary_run])
    if p.view == "sweep":
        metrics["sweep"] = list(sweep)
    ref_small = metric_ref[:400]
    dist_curve = [float(distance_to_manifold(points, ref_small).mean()) for points in main.trajectory]
    plen = path_lengths(main.trajectory)
    disp = np.linalg.norm(main.trajectory - main.trajectory[0], axis=-1)
    straight_curve = []
    for length, displacement in zip(plen, disp, strict=True):
        moving = displacement > 1e-6
        straight_curve.append(
            float(np.mean(length[moving] / displacement[moving])) if moving.any() else 1.0
        )
    metrics["distance_curve"] = dist_curve
    metrics["straightness_curve"] = straight_curve
    metrics["times"] = [float(t) for t in main.times]
    metrics["sampler"] = p.sampler
    metrics["particles"] = p.particles
    metrics["seed"] = p.seed
    return RunResult(p, gmm, runs, labels, reference, metrics, per_run, metric_ref, summary_run)


def _summary(m: dict) -> dict:
    result = {
        "steps": m["steps"],
        "nfe": m["nfe"],
        "straightness": round(m["straightness"], 4),
        "chamfer": round(m["chamfer"], 4),
        "sliced_wasserstein": round(m["sliced_wasserstein"], 4),
        "mode_coverage_pct": round(m["mode_coverage_pct"], 1),
        "cfg_scale": m["cfg_scale"],
    }
    if "class_spread" in m:
        result["class_spread"] = round(m["class_spread"], 4)
        result["cluster_rms"] = round(m["cluster_rms"], 4)
    return result


def step_index(progress: float, steps: int) -> int:
    """Select the latest completed step on the uniform integration grid."""
    if not np.isfinite(progress) or not 0 <= progress <= 1:
        raise ValueError("progress must be finite and between 0 and 1")
    # Multiplication can move a boundary to either side of the integer.
    # Compare with the same quotients used by Studio's discrete slider.
    index = int(progress * steps)
    if index < steps and (index + 1) / steps <= progress:
        return index + 1
    if index / steps > progress:
        return index - 1
    return index


def step_metrics(run: RunResult, panel: int, index: int) -> dict:
    """Measure the displayed prefix against the original reference cloud."""
    result = run.runs[panel]
    if index == run.preset.steps:
        return run.per_run[panel]
    # Each sampler has a fixed evaluation cost per integration step. Slicing
    # the existing path preserves its time grid and stochastic increments.
    prefix = replace(
        result, trajectory=result.trajectory[:index + 1], times=result.times[:index + 1],
        nfe=result.nfe * index // run.preset.steps,
    )
    row = _metrics_for(prefix, run.gmm, run.metric_reference, run.preset.class_modes)
    row["cfg_scale"] = run.per_run[panel]["cfg_scale"]
    return row


def telemetry(run: RunResult, *, progress: float | None = None) -> dict:
    p = run.preset
    out = {
        "preset": p.key,
        "distribution": p.distribution,
        "sampler": p.sampler,
        **_summary(run.metrics),
        "particles": p.particles,
        "seed": p.seed,
        "summary_run": run.summary_run,
        "reference_particles": len(run.metric_reference),
    }
    if p.view == "sweep":
        out["sweep"] = [_summary(row) for row in run.per_run]
    if progress is not None:
        step = step_index(progress, p.steps)
        rows = [_summary(step_metrics(run, i, step)) for i in range(len(run.runs))]
        frame = dict(rows[run.summary_run])
        frame["step"] = frame.pop("steps")
        frame["time"] = step / p.steps
        frame["requested_progress"] = float(progress)
        if p.view == "sweep":
            frame["sweep"] = rows
        out["frame"] = frame
    return out


def analysis_json(run: RunResult, *, progress: float | None = None) -> dict:
    """Export complete curves and an indexed preview including both endpoints."""
    out = telemetry(run, progress=progress)
    out["times"] = [round(t, 4) for t in run.metrics["times"]]
    out["distance_curve"] = [round(v, 4) for v in run.metrics["distance_curve"]]
    out["straightness_curve"] = [round(v, 4) for v in run.metrics["straightness_curve"]]
    n, steps = run.preset.particles, run.preset.steps
    particle_ids = np.linspace(0, n - 1, min(n, 150), dtype=int)
    step_ids = np.linspace(0, steps, min(steps + 1, 25), dtype=int)
    if progress is not None and (step := out["frame"]["step"]) not in step_ids:
        # Reserve one preview slot for the displayed frame without dropping
        # either endpoint or exceeding the existing 25-frame export budget.
        nearest = int(np.argmin(np.abs(step_ids[1:-1] - step))) + 1
        step_ids[nearest] = step
        step_ids.sort()
    out["trajectories"] = [
        {
            "label": lab,
            "step_indices": step_ids.tolist(),
            "particle_indices": particle_ids.tolist(),
            "times": [out["times"][i] for i in step_ids],
            "points": np.round(r.trajectory[np.ix_(step_ids, particle_ids)], 4).tolist(),
        }
        for lab, r in zip(run.labels, run.runs, strict=True)
    ]
    return out


__all__ = [
    "DEFAULT_PRESET", "PRESETS", "PRESET_KEYS", "PRESET_LIST", "SAMPLER_LABELS", "Preset",
    "RunResult", "analysis_json", "get_preset", "list_presets", "simulate", "telemetry",
]
