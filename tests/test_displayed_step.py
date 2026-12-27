"""Rendered points, diagnostics and saved records must describe the same step."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from diffuselab import cli, renderer, simulate, studio, telemetry
from diffuselab.presets import analysis_json


@pytest.fixture(scope="module")
def run():
    return simulate("ddim-two-moons", steps=10, particles=50, seed=44)


@pytest.mark.parametrize("progress,index", [(0, 0), (np.nextafter(0.5, 0), 4), (0.5, 5), (1, 10)])
def test_hud_uses_current_points_and_evaluation_count(run, monkeypatch, progress, index):
    points = run.runs[0].trajectory[index]
    distances = np.linalg.norm(points[:, None] - run.metric_reference[None], axis=-1)
    expected = distances.min(axis=1).mean() + distances.min(axis=0).mean()
    texts = []
    draw = ImageDraw.ImageDraw.text

    def record(self, position, text, *args, **kwargs):
        texts.append(text)
        return draw(self, position, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    renderer.render_run(run, 480, 300, progress)
    assert texts[texts.index("Steps / NFE") + 1] == f"{index} / {index * 2}"
    assert texts[texts.index("Chamfer Dist") + 1] == f"{expected:.3f}"
    frame = telemetry(run, progress=progress)["frame"]
    assert (frame["step"], frame["nfe"], frame["chamfer"]) == (index, index * 2, round(expected, 4))


def test_sweep_exports_selected_step_within_preview_budget():
    run = simulate("cfg-guidance-sweep", steps=51, particles=50, cfg_scale=2)
    previous = analysis_json(run)
    assert 7 not in previous["trajectories"][0]["step_indices"]
    data = analysis_json(run, progress=7 / 51)
    frame = data["frame"]
    assert (data["nfe"], frame["nfe"], frame["step"]) == (204, 28, 7)
    assert frame["sweep"][0]["nfe"] == 14
    for result, preview, row in zip(run.runs, data["trajectories"], frame["sweep"], strict=True):
        indices = preview["step_indices"]
        assert sorted(set(indices)) == indices
        assert (indices[0], indices[-1], len(indices)) == (0, 51, 25)
        xy = result.trajectory[7]
        np.testing.assert_array_equal(preview["points"][indices.index(7)], np.round(xy, 4))
        assert row["cluster_rms"] == round(float(np.sqrt(xy.var(axis=0).sum())), 4)
    assert previous == analysis_json(run)


def _get(route, progress):
    handler = object.__new__(studio.StudioHandler)
    handler.path = (
        f"/api/{route}?preset=ddim-two-moons&particles=50&steps=10&seed=44&progress={progress}"
    )
    response = []
    handler._send = lambda status, kind, data, **kw: response.append((status, data, kw))
    handler.do_GET()
    return response[0]


def test_studio_matches_cli_image_and_json(tmp_path):
    options = [
        "--preset",
        "ddim-two-moons",
        "--steps",
        "10",
        "--particles",
        "50",
        "--seed",
        "44",
        "--progress",
        "0.5",
    ]
    png, record = tmp_path / "step.png", tmp_path / "step.json"
    assert cli.main(["render", *options, "-o", str(png)]) == 0
    assert cli.main(["sample", *options, "--trajectory", "-o", str(record)]) == 0
    status, data, headers = _get("render.png", 0.5)
    assert status == 200 and data == png.read_bytes()
    assert headers["report"] == json.loads(_get("analyze", 0.5)[1])
    analysis = json.loads(record.read_text(encoding="utf-8"))
    assert analysis == json.loads(_get("analysis.json", 0.5)[1])
    assert headers["report"]["frame"] == analysis["frame"]
    assert _get("render.png", "nan")[0] == 400


@pytest.mark.parametrize("command,suffix", [("render", ".png"), ("sample", ".json")])
def test_interrupted_write_leaves_existing_export_intact(
    tmp_path, monkeypatch, run, command, suffix
):
    out = tmp_path / ("existing" + suffix)
    out.write_bytes(b"previous")

    def stop(path):
        Path(path).write_bytes(b"incomplete")
        raise OSError("simulated full disk")

    monkeypatch.setattr(cli, "simulate", lambda *a, **kw: run)
    monkeypatch.setattr(Image.Image, "save", lambda self, path, **kw: stop(path))
    monkeypatch.setattr(Path, "write_text", lambda path, *a, **kw: stop(path))
    with pytest.raises(SystemExit) as error:
        cli.main([command, "-o", str(out)])
    assert error.value.code == 2
    assert out.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [out]


def test_short_demo_reaches_the_last_step_without_distorting_the_axes(monkeypatch, run):
    monkeypatch.setattr(renderer, "simulate", lambda *a, **kw: run)
    colors = []

    def panel(_run, t, _label):
        colors.append(t)
        return Image.new("RGB", (240, 270))

    assert renderer._demo_panel(run, 0.5, "test").size == (240, 270)
    monkeypatch.setattr(renderer, "_demo_panel", panel)
    assert len(renderer.demo_frames(7)) == 7
    assert colors == sorted(colors)
    assert (colors[0], colors[-1]) == (0, 1)
