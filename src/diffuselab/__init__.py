"""diffuselab: CPU-only 2D generative diffusion & flow-matching trajectory simulator."""

from .diffusion import (
    DISTRIBUTIONS,
    GMM,
    SAMPLERS,
    MixtureModel,
    chamfer_distance,
    fit_reflow,
    get_distribution,
    mode_coverage,
    sample_flow,
    sample_rectified,
    sample_vp,
    sliced_wasserstein,
    straightness_ratio,
)
from .presets import PRESET_KEYS, PRESETS, Preset, get_preset, list_presets, simulate, telemetry
from .renderer import render_demo_gif, render_frame, render_proof_sheet, render_run

__version__ = "1.0.0"

__all__ = [
    "DISTRIBUTIONS", "PRESETS", "PRESET_KEYS", "SAMPLERS", "GMM", "MixtureModel", "Preset",
    "__version__", "chamfer_distance", "fit_reflow", "get_distribution", "get_preset",
    "list_presets", "mode_coverage", "render_demo_gif", "render_frame", "render_proof_sheet",
    "render_run", "sample_flow", "sample_rectified", "sample_vp", "simulate",
    "sliced_wasserstein", "straightness_ratio", "telemetry",
]
