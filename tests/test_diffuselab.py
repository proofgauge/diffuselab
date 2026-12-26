"""Test suite for diffuselab."""

from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image

from diffuselab import (
    DISTRIBUTIONS,
    PRESET_KEYS,
    MixtureModel,
    get_distribution,
    sample_flow,
    sample_vp,
    simulate,
    telemetry,
)
from diffuselab.cli import main
from diffuselab.diffusion import (
    chamfer_distance,
    fit_reflow,
    mode_coverage,
    sample_rectified,
    straightness_ratio,
    vp_alpha_bar,
)
from diffuselab.renderer import render_demo_gif, render_proof_sheet, render_run
from diffuselab.studio import create_server, parse_params, studio_html


def _setup(dist: str, n: int = 800, seed: int = 1):
    g = get_distribution(dist)
    x0 = np.random.default_rng(seed).standard_normal((n, 2))
    ref, _ = g.sample(n, np.random.default_rng(99))
    return g, MixtureModel(g), x0, ref


def test_schedule_monotone():
    s = np.linspace(0, 1, 11)
    ab = vp_alpha_bar(s)
    assert ab[0] == pytest.approx(1.0, abs=1e-3)
    assert np.all(np.diff(ab) < 0)
    assert ab[-1] < 0.01


def test_score_matches_finite_difference():
    g, m, _, _ = _setup("eight-gaussians")
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, (20, 2))
    s = 0.4
    a = np.sqrt(float(vp_alpha_bar(s)))
    var = float(vp_alpha_bar(s)) * g.std**2 + (1 - float(vp_alpha_bar(s)))

    def logp(xx):
        d2 = ((xx[:, None, :] - a * g.means[None]) ** 2).sum(-1)
        return np.log(np.exp(-d2 / (2 * var)).mean(axis=1))

    eps = 1e-5
    num = np.zeros_like(x)
    for k in range(2):
        e = np.zeros(2)
        e[k] = eps
        num[:, k] = (logp(x + e) - logp(x - e)) / (2 * eps)
    assert np.allclose(num, m.vp_score(x, s), atol=1e-4)


@pytest.mark.parametrize("dist", sorted(DISTRIBUTIONS))
def test_particles_converge_to_target(dist):
    g, m, x0, ref = _setup(dist)
    for res in (sample_vp(m, x0, 50, True, rng=np.random.default_rng(2)),
                sample_vp(m, x0, 20, False), sample_flow(m, x0, 20)):
        assert chamfer_distance(res.final, ref) < 0.2
        assert mode_coverage(res.final, g) == 100.0


def test_flow_and_rectified_straighter_than_ddpm():
    _, m, x0, ref = _setup("checkerboard", 1000)
    ddpm = sample_vp(m, x0, 50, True, rng=np.random.default_rng(2))
    fm = sample_flow(m, x0, 20)
    rf = sample_rectified(fit_reflow(m, n_pairs=3000, bandwidth=0.05), x0, 4)
    s_ddpm = straightness_ratio(ddpm.trajectory)
    assert straightness_ratio(fm.trajectory) < s_ddpm
    assert straightness_ratio(rf.trajectory) < straightness_ratio(fm.trajectory)
    assert straightness_ratio(rf.trajectory) < 1.03
    assert rf.nfe == 4
    assert chamfer_distance(rf.final, ref) < 0.2


def test_higher_cfg_concentrates_samples():
    g = get_distribution("eight-gaussians")
    cond, un = MixtureModel(g, (0,)), MixtureModel(g)
    x0 = np.random.default_rng(4).standard_normal((1000, 2))
    rms = []
    for w in (1.0, 2.5, 5.0, 7.5):
        f = sample_vp(cond, x0, 30, False, cfg_scale=w, uncond=un).final
        rms.append(float(np.sqrt(((f - f.mean(axis=0)) ** 2).sum(-1).mean())))
    assert all(b < a for a, b in zip(rms, rms[1:], strict=False))
    uncond = sample_vp(un, x0, 30, False).final
    assert mode_coverage(uncond, g) == 100.0
    assert mode_coverage(sample_vp(cond, x0, 30, False).final, g) < 100.0


def test_ddim_deterministic_and_seed_reproducible():
    a = simulate("ddim-two-moons")
    b = simulate("ddim-two-moons")
    assert np.array_equal(a.runs[0].trajectory, b.runs[0].trajectory)
    c = simulate("ddim-two-moons", seed=77)
    assert not np.array_equal(a.runs[0].final, c.runs[0].final)
    d1 = simulate("ddpm-eight-gaussians", particles=300)
    d2 = simulate("ddpm-eight-gaussians", particles=300)
    assert np.array_equal(d1.runs[0].final, d2.runs[0].final)
    d3 = simulate("ddpm-eight-gaussians", particles=300, seed=5)
    assert not np.array_equal(d1.runs[0].final, d3.runs[0].final)


def test_ddpm_is_stochastic_across_noise_draws():
    _, m, x0, _ = _setup("eight-gaussians", 300)
    a = sample_vp(m, x0, 30, True, rng=np.random.default_rng(1)).final
    b = sample_vp(m, x0, 30, True, rng=np.random.default_rng(2)).final
    assert not np.allclose(a, b)


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_all_presets_simulate(key):
    run = simulate(key)
    t = telemetry(run)
    assert t["preset"] == key
    assert t["chamfer"] < 0.25
    assert t["straightness"] >= 1.0
    assert len(run.metrics["distance_curve"]) == len(run.metrics["times"])
    assert np.isfinite(run.runs[0].trajectory).all()


def test_preset_expectations():
    assert len(PRESET_KEYS) == 6
    rf = telemetry(simulate("rectified-flow-4step"))
    assert rf["steps"] == 4 and rf["nfe"] == 4 and rf["straightness"] < 1.03
    ddpm = telemetry(simulate("ddpm-eight-gaussians"))
    fm = telemetry(simulate("flow-matching-spiral"))
    assert ddpm["straightness"] > fm["straightness"] > rf["straightness"]
    sweep = telemetry(simulate("cfg-guidance-sweep"))
    rms = [r["cluster_rms"] for r in sweep["sweep"]]
    assert rms == sorted(rms, reverse=True)
    with pytest.raises(KeyError):
        simulate("nope")
    with pytest.raises(ValueError):
        simulate("ddim-two-moons", sampler="magic")


def test_overrides_clamp():
    run = simulate("ddim-two-moons", steps=0, particles=10, cfg_scale=99)
    assert run.preset.steps == 1 and run.preset.particles == 50
    run = simulate("flow-matching-spiral", sampler="ddim", steps=8)
    assert run.metrics["sampler"] == "ddim" and run.metrics["steps"] == 8


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_renderer_all_presets(key):
    img = render_run(simulate(key, particles=200), 480, 300)
    assert img.size == (480, 300)
    arr = np.asarray(img)
    assert arr.std() > 5


def test_renderer_progress():
    run = simulate("ddpm-eight-gaussians", particles=200)
    a = np.asarray(render_run(run, 480, 300, progress=0.0))
    b = np.asarray(render_run(run, 480, 300, progress=1.0))
    assert not np.array_equal(a, b)


def test_proof_sheet_and_demo(tmp_path):
    sheet = render_proof_sheet(tmp_path / "sheet.png")
    with Image.open(sheet) as image:
        assert image.size == (2880, 1200)
    gif = render_demo_gif(tmp_path / "demo.gif")
    with Image.open(gif) as im:
        assert im.size == (480, 270)
    assert gif.stat().st_size < 8 * 1024 * 1024


def test_cli_list_sample_render(tmp_path, capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert all(k in out for k in PRESET_KEYS)
    assert main(["list", "--distributions"]) == 0
    assert "swiss-roll" in capsys.readouterr().out
    assert main(["sample", "--preset", "rectified-flow-4step"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["steps"] == 4
    j = tmp_path / "a.json"
    assert main(["sample", "--preset", "ddim-two-moons", "--trajectory", "-o", str(j)]) == 0
    assert "trajectories" in json.loads(j.read_text())
    png = tmp_path / "r.png"
    assert main(["render", "--preset", "score-vector-field", "--particles", "200", "-o", str(png),
                 "--width", "480", "--height", "300"]) == 0
    with Image.open(png) as image:
        assert image.size == (480, 300)
    assert main(["sheet", "-o", str(tmp_path / "s.png")]) == 0
    assert (tmp_path / "s.png").exists()


def test_studio_html_and_params():
    html = studio_html()
    for k in PRESET_KEYS:
        assert k in html
    for label in ("Integration steps", "CFG Scale w", "Particles", "Noise Seed", "Export PNG", "Export JSON"):
        assert label in html
    p = parse_params({"preset": ["ddim-two-moons"], "steps": ["999"], "particles": ["5"]})
    assert p["steps"] == 400 and p["particles"] == 50
    with pytest.raises(KeyError):
        parse_params({"preset": ["bad"]})


def test_studio_server_endpoints():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"DIFFUSELAB STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render.png?preset=cfg-guidance-sweep&particles=150").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        data = json.loads(urllib.request.urlopen(
            base + "/api/analyze?preset=flow-matching-spiral&sampler=ddpm&steps=10").read())
        assert data["sampler"] == "ddpm" and data["steps"] == 10
        js = json.loads(urllib.request.urlopen(base + "/api/analysis.json?preset=ddim-two-moons").read())
        assert "distance_curve" in js
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/analyze?preset=bad")
        with e.value as response:
            assert response.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/missing")
        with e.value as response:
            assert response.code == 404
    finally:
        server.shutdown()
        server.server_close()
