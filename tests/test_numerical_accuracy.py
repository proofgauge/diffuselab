"""Independent oracles for empirical distances, integration and experiment exports."""

from __future__ import annotations

import json

import numpy as np
import pytest

import diffuselab.presets as presets
from diffuselab import (
    MixtureModel,
    chamfer_distance,
    get_distribution,
    mode_coverage,
    render_run,
    sample_flow,
    sample_vp,
    simulate,
    sliced_wasserstein,
    straightness_ratio,
    telemetry,
)
from diffuselab.cli import main
from diffuselab.diffusion import distance_to_manifold, vp_alpha_bar
from diffuselab.presets import analysis_json
from diffuselab.studio import parse_params


def test_unequal_empirical_w1_uses_every_point():
    a = np.array([[0, 0]])
    b = np.array([[0, 0], [4, 0]])
    angles = np.random.default_rng(0).uniform(0, np.pi, 64)
    expected = 2 * np.abs(np.cos(angles)).mean()
    assert sliced_wasserstein(a, b) == pytest.approx(expected)
    assert sliced_wasserstein(a, b[::-1]) == pytest.approx(expected)
    assert sliced_wasserstein(b, a) == pytest.approx(expected)


@pytest.mark.parametrize("n, m", [(3, 7), (4, 10), (8, 8)])
def test_w1_matches_equal_mass_replication(n, m):
    rng = np.random.default_rng(51)
    a, b = rng.normal(size=(n, 2)), rng.normal(size=(m, 2))
    expected = sliced_wasserstein(np.repeat(a, m, axis=0), np.repeat(b, n, axis=0))
    assert sliced_wasserstein(a, b) == pytest.approx(expected, abs=1e-13)
    assert sliced_wasserstein(a[::-1], b[::-1]) == pytest.approx(expected, abs=1e-13)


def test_blockwise_neighbours_match_full_matrix():
    rng = np.random.default_rng(23)
    a, b = rng.normal(size=(700, 2)), rng.normal(size=(511, 2))
    distances = np.linalg.norm(a[:, None] - b, axis=2)
    expected = distances.min(axis=0).mean() + distances.min(axis=1).mean()
    assert chamfer_distance(a, b) == pytest.approx(expected, abs=1e-14)
    np.testing.assert_allclose(distance_to_manifold(a, b), distances.min(axis=1))
    assert chamfer_distance(a, a) == 0.0


@pytest.mark.parametrize("bad", [[], [[np.inf, 1]], [[1, 2, 3]]])
def test_rejects_invalid_point_clouds(bad):
    for metric in (chamfer_distance, distance_to_manifold, sliced_wasserstein):
        with pytest.raises(ValueError, match="finite 2D"):
            metric(np.zeros((5, 2)), bad)


def test_coverage_separates_nested_and_interleaved_modes():
    g = get_distribution("concentric-rings")
    assert mode_coverage(np.zeros((50, 2)), g) == 0
    assert mode_coverage(g.means[g.labels == 0], g) == pytest.approx(100 / 3)
    assert mode_coverage(g.means, g) == 100
    spiral = get_distribution("double-spiral")
    assert mode_coverage(spiral.means[spiral.labels == 1], spiral) == 50


def test_coverage_uses_component_mass_for_uneven_rings():
    g = get_distribution("concentric-rings")
    # 120 points. The 1:2:3 mixture gives coverage thresholds 5, 10 and 15.
    points = np.repeat(g.means[[0, 14, 42]], [5, 101, 14], axis=0)
    assert mode_coverage(points, g) == pytest.approx(200 / 3)
    at_boundary = np.repeat(g.means[[0, 14, 42]], [5, 100, 15], axis=0)
    assert mode_coverage(at_boundary, g) == 100


def test_probability_flow_has_a_finite_exact_gaussian_endpoint():
    g = get_distribution("eight-gaussians")
    model = MixtureModel(g, (0,))
    z = np.array([[0.0, 0.0], [-1.0, 0.0], [2.0, 2.0]])
    assert vp_alpha_bar(1.0) == 0
    np.testing.assert_array_equal(model.vp_score(z, 1.0), -z)
    assert np.isfinite(model.vp_velocity(z, 1.0)).all()
    # A scalar Gaussian transport preserves each normal quantile exactly.
    expected = g.means[0] + g.std * z
    errors = []
    for steps in (80, 160, 320):
        run = sample_vp(model, z, steps, stochastic=False)
        errors.append(np.max(np.abs(run.final - expected)))
    assert errors[-1] < 1e-5
    assert errors[0] / errors[1] > 3.5
    assert errors[1] / errors[2] > 3.5


@pytest.mark.parametrize(
    "sampler, field", [("ddpm", "vp_score"), ("ddim", "vp_velocity"), ("flow", "fm_velocity")]
)
@pytest.mark.parametrize("weight", [1.0, 2.5])
def test_nfe_counts_actual_field_calls(monkeypatch, sampler, field, weight):
    g = get_distribution("eight-gaussians")
    conditioned, base = MixtureModel(g, (0,)), MixtureModel(g)
    initial = np.zeros((5, 2))
    calls = []
    real = getattr(MixtureModel, field)

    def measured(self, x, t):
        calls.append(t)
        return real(self, x, t)

    monkeypatch.setattr(MixtureModel, field, measured)
    if sampler == "flow":
        r = sample_flow(conditioned, initial, 7, weight, base)
    else:
        r = sample_vp(conditioned, initial, 7, sampler == "ddpm", weight, base)
    assert r.nfe == len(calls) == 7 * (1 if sampler == "ddpm" else 2) * (1 if weight == 1 else 2)


@pytest.mark.parametrize("weight", [None, 0, 2, 5, 10])
def test_sweep_summary_and_curves_describe_the_selected_run(weight):
    run = simulate("cfg-guidance-sweep", steps=12, particles=90, cfg_scale=weight)
    data = analysis_json(run)
    index = data["summary_run"]
    selected = run.runs[index]
    assert data["cfg_scale"] == (1 if weight is None else weight)
    assert data["sweep"][index].items() <= data.items()
    assert data["straightness"] == data["straightness_curve"][-1]
    assert data["chamfer"] == round(chamfer_distance(selected.final, run.metric_reference), 4)
    expected_dist = distance_to_manifold(selected.final, run.metric_reference[:400]).mean()
    assert data["distance_curve"][-1] == round(float(expected_dist), 4)
    for other in run.runs:
        np.testing.assert_array_equal(other.trajectory[0], selected.trajectory[0])


def test_sweep_progress_reveals_particles_at_the_requested_time():
    run = simulate("cfg-guidance-sweep", steps=30, particles=100)
    prior = np.asarray(render_run(run, 480, 300, progress=0.0))
    final = np.asarray(render_run(run, 480, 300))
    assert not np.array_equal(prior, final)


def test_reflow_sweep_uses_distinct_conditioned_teachers(monkeypatch):
    original = presets.fit_reflow

    def small_fit(*args, **kwargs):
        return original(*args, **{**kwargs, "n_pairs": 100, "teacher_steps": 12})

    monkeypatch.setattr(presets, "fit_reflow", small_fit)
    presets._reflow.cache_clear()
    try:
        run = simulate("cfg-guidance-sweep", sampler="rectified-flow", steps=4, particles=50)
        teacher = original(MixtureModel(run.gmm, (0,)), n_pairs=100, teacher_steps=12,
                           bandwidth=0.05, cfg_scale=7.5, uncond=MixtureModel(run.gmm))
        expected = presets.sample_rectified(teacher, run.runs[0].trajectory[0], 4)
        np.testing.assert_array_equal(run.runs[-1].final, expected.final)
        assert not np.allclose(run.runs[0].final, expected.final)
        assert run.runs[-1].nfe == 4
    finally:
        presets._reflow.cache_clear()


def test_override_labels_and_plot_clipping():
    run = simulate("ddim-two-moons", sampler="ddpm", particles=150, steps=11)
    assert "DDPM" in run.preset.title and "DDIM" not in run.preset.title
    assert "11 integration steps" in run.preset.tagline
    # Even excursions outside the plot must leave the metric curves readable.
    prior = np.asarray(render_run(run, progress=0.0))
    partial = np.asarray(render_run(run, progress=0.5))
    np.testing.assert_array_equal(prior[-104:], partial[-104:])


def test_sampled_trajectory_indices_include_the_final_odd_step():
    run = simulate("ddim-two-moons", steps=51, particles=299)
    data = analysis_json(run)
    preview = data["trajectories"][0]
    frames, ids = preview["step_indices"], preview["particle_indices"]
    assert frames[0] == 0 and frames[-1] == 51 and len(frames) == 25
    assert ids[0] == 0 and ids[-1] == 298 and len(ids) == 150
    assert preview["times"] == [data["times"][i] for i in frames]
    expected = run.runs[0].trajectory[np.ix_(frames, ids)]
    np.testing.assert_array_equal(preview["points"], np.round(expected, 4))


def test_stationary_trajectory_is_finite():
    assert straightness_ratio(np.zeros((5, 10, 2))) == 1.0


def test_trajectory_json_replays_exactly(capsys):
    args = [
        "sample",
        "--preset",
        "cfg-guidance-sweep",
        "--cfg",
        "2",
        "--steps",
        "9",
        "--particles",
        "50",
        "--seed",
        "7",
        "--trajectory",
    ]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert main(args) == 0
    assert text == capsys.readouterr().out
    run = simulate("cfg-guidance-sweep", steps=9, particles=50, seed=7, cfg_scale=2)
    assert json.loads(text)["sweep"] == telemetry(run)["sweep"]
    assert json.loads(text) == analysis_json(run)


@pytest.mark.parametrize("key, value", [("cfg", "nan"), ("particles", "inf"), ("seed", "nan")])
def test_invalid_studio_parameters(key, value):
    with pytest.raises(ValueError):
        parse_params({key: [value]})


@pytest.mark.parametrize("flag, value", [("--cfg", "nan"), ("--seed", "-1")])
def test_cli_fails_before_overwriting_file(flag, value, tmp_path):
    output = tmp_path / "sample.json"
    output.write_text("previous", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["sample", flag, value, "-o", str(output)])
    assert exc.value.code == 2
    assert output.read_text(encoding="utf-8") == "previous"
