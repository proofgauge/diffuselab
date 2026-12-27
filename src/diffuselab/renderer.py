"""Dark generative-AI renderer, 3x2 proof sheet and demo GIF for diffuselab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ._output import staged_output
from .diffusion import MixtureModel, sample_vp
from .presets import PRESET_LIST, SAMPLER_LABELS, RunResult, simulate, step_index, step_metrics

BG = (6, 7, 12)
PANEL = (12, 14, 22)
TEXT = (232, 236, 244)
MUTED = (132, 142, 164)
GOLD = (255, 200, 90)
CYAN = (70, 225, 245)
MAGENTA = (240, 90, 210)
GRID = (28, 33, 48)
REF = (70, 80, 104)

TRAJ_CMAP = [(70, 150, 255), (90, 225, 245), (240, 110, 215), (255, 205, 95)]


def _font(size: float, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + name)
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _mono(size: float):
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + "DejaVuSansMono.ttf")
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _lerp(c0, c1, t: float):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1, strict=True))


def _traj_color(t: float):
    t = min(max(t, 0.0), 1.0) * (len(TRAJ_CMAP) - 1)
    i = min(int(t), len(TRAJ_CMAP) - 2)
    return _lerp(TRAJ_CMAP[i], TRAJ_CMAP[i + 1], t - i)


def _add_glow(img: Image.Image, layer: Image.Image, blur: float, gain: float = 1.0) -> None:
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img).astype(np.float32) + gain * np.asarray(layer).astype(np.float32)
    img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))


class View:
    """Square data window mapped into a pixel rectangle."""

    def __init__(self, rect: tuple[float, float, float, float], extent: float):
        x0, y0, x1, y1 = rect
        self.cx, self.cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        self.scale = 0.5 * min(x1 - x0, y1 - y0) / extent
        self.rect = rect

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        out = np.empty_like(pts)
        out[..., 0] = self.cx + pts[..., 0] * self.scale
        out[..., 1] = self.cy - pts[..., 1] * self.scale
        return out


def _grid(d: ImageDraw.ImageDraw, view: View, s: float) -> None:
    x0, y0, x1, y1 = view.rect
    ext = int(np.ceil(max(x1 - x0, y1 - y0) / view.scale))
    for k in range(-ext, ext + 1):
        gx = view.cx + k * view.scale
        gy = view.cy + k * view.scale
        col = (40, 47, 66) if k == 0 else GRID
        if x0 <= gx <= x1:
            d.line([(gx, y0), (gx, y1)], fill=col, width=1)
        if y0 <= gy <= y1:
            d.line([(x0, gy), (x1, gy)], fill=col, width=1)
    d.rectangle([x0, y0, x1, y1], outline=(44, 52, 74), width=max(1, int(s)))


def _plot_panel(rect, extent: float, s: float) -> tuple[Image.Image, View, tuple[int, int]]:
    """Clip large excursions to this panel, away from adjacent plots and axes."""
    x0, y0, x1, y1 = map(round, rect)
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    panel = Image.new("RGB", (w + 1, h + 1), BG)
    view = View((0, 0, w, h), extent)
    _grid(ImageDraw.Draw(panel), view, s)
    return panel, view, (x0, y0)


def _reference(img: Image.Image, view: View, ref: np.ndarray, s: float) -> None:
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    pts = view(ref)
    r = 2.2 * s
    for x, y in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=(34, 40, 58))
    _add_glow(img, layer, 3.0 * s)
    d = ImageDraw.Draw(img)
    for x, y in pts[::3]:
        d.point((x, y), fill=REF)


def _trajectories(img: Image.Image, view: View, traj: np.ndarray, times: np.ndarray, s: float,
                  n_show: int = 70) -> None:
    if len(times) < 2:
        return
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    idx = np.linspace(0, traj.shape[1] - 1, min(n_show, traj.shape[1])).astype(int)
    px = view(traj[:, idx])
    steps = len(times) - 1
    sub = max(1, int(np.ceil(steps / 60)))
    segs = []
    for j in range(px.shape[1]):
        for i in range(0, steps, sub):
            k = min(i + sub, steps)
            t = 0.5 * (times[i] + times[k])
            segs.append((tuple(px[i, j]), tuple(px[k, j]), t))
    for a, b, t in segs:
        d.line([a, b], fill=tuple(int(c * 0.6) for c in _traj_color(t)), width=max(1, int(round(1.6 * s))))
    _add_glow(img, layer, 2.2 * s, 0.9)
    d = ImageDraw.Draw(img)
    for a, b, t in segs:
        d.line([a, b], fill=tuple(int(c * 0.5) for c in _traj_color(t)), width=1)


def _particles(img: Image.Image, view: View, pts: np.ndarray, s: float, color=GOLD,
               radius: float = 2.0, alpha: float = 1.0) -> None:
    px = view(pts)
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    r = radius * 2.2 * s
    glow = tuple(int(c * 0.55 * alpha) for c in color)
    for x, y in px:
        d.ellipse([x - r, y - r, x + r, y + r], fill=glow)
    _add_glow(img, layer, 3.2 * s)
    d = ImageDraw.Draw(img)
    r = radius * s
    core = _lerp(color, (255, 255, 255), 0.35)
    core = tuple(int(c * alpha + b * (1 - alpha)) for c, b in zip(core, BG, strict=True))
    for x, y in px:
        d.ellipse([x - r, y - r, x + r, y + r], fill=core)


def _vector_field(img: Image.Image, view: View, model: MixtureModel, s: float, t_gen: float = 0.5,
                  n: int = 23) -> None:
    d = ImageDraw.Draw(img)
    ext = 3.0
    g = np.linspace(-ext, ext, n)
    gx, gy = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    score = model.vp_score(pts, 1.0 - t_gen)
    mag = np.linalg.norm(score, axis=1)
    unit = score / np.maximum(mag[:, None], 1e-9)
    spacing = 2 * ext / (n - 1) * view.scale
    lm = np.log1p(mag)
    length = spacing * 0.42 * np.clip(lm / np.log1p(np.percentile(mag, 95)), 0.15, 1.0)
    base = view(pts)
    tip = base + np.stack([unit[:, 0], -unit[:, 1]], axis=1) * length[:, None]
    for (bx, by), (tx, ty), m in zip(base, tip, lm, strict=True):
        c = _traj_color(float(np.clip(m / lm.max(), 0, 1)))
        c = tuple(int(v * 0.7) for v in c)
        d.line([(bx, by), (tx, ty)], fill=c, width=max(1, int(s)))
        ang = np.arctan2(ty - by, tx - bx)
        h = 3.2 * s
        d.polygon([(tx, ty), (tx - h * np.cos(ang - 0.45), ty - h * np.sin(ang - 0.45)),
                   (tx - h * np.cos(ang + 0.45), ty - h * np.sin(ang + 0.45))], fill=c)
    seeds = []
    for rr in (2.7, 1.7):
        for a in np.linspace(0, 2 * np.pi, 18, endpoint=False) + 0.07 * rr:
            seeds.append((rr * np.cos(a), rr * np.sin(a)))
    streamlines = sample_vp(model, np.array(seeds), steps=120, stochastic=False)
    lines = streamlines.trajectory
    s_grid = 1.0 - streamlines.times
    layer = Image.new("RGB", img.size, (0, 0, 0))
    dl = ImageDraw.Draw(layer)
    for j in range(lines.shape[1]):
        p = view(lines[:, j])
        dl.line([tuple(q) for q in p], fill=(190, 190, 205), width=max(1, int(1.6 * s)))
    _add_glow(img, layer, 2.0 * s, 0.8)
    d = ImageDraw.Draw(img)
    for j in range(lines.shape[1]):
        p = view(lines[:, j])
        for i in range(len(p) - 1):
            t = 1.0 - 0.5 * (s_grid[i] + s_grid[i + 1])
            d.line([tuple(p[i]), tuple(p[i + 1])], fill=tuple(int(v * 0.9) for v in _traj_color(t)),
                   width=max(1, int(1.2 * s)))


def _hud(d: ImageDraw.ImageDraw, run: RunResult, x: float, y: float, s: float, step: int) -> None:
    p, m = run.preset, step_metrics(run, run.summary_run, step)
    rows = [
        ("Sampler", SAMPLER_LABELS[p.sampler]),
        ("Steps / NFE", f"{m['steps']} / {m['nfe']}"),
        ("Straightness", f"{m['straightness']:.3f}"),
        ("Chamfer Dist", f"{m['chamfer']:.3f}"),
        ("Mode Coverage", f"{m['mode_coverage_pct']:.0f}%"),
    ]
    rows.append(("Seed", str(p.seed)))
    fs = _mono(10.5 * s)
    lw = max(d.textlength(k, font=fs) for k, _ in rows)
    vw = max(d.textlength(v, font=fs) for _, v in rows)
    w = lw + vw + 26 * s
    h = len(rows) * 15 * s + 10 * s
    d.rounded_rectangle([x, y, x + w, y + h], radius=5 * s, fill=(9, 11, 18), outline=(48, 56, 78))
    for i, (k, v) in enumerate(rows):
        yy = y + 6 * s + i * 15 * s
        d.text((x + 8 * s, yy), k, fill=MUTED, font=fs)
        d.text((x + 18 * s + lw, yy), v, fill=GOLD if k in ("Straightness", "Cluster RMS") else TEXT, font=fs)


def _strip(img: Image.Image, run: RunResult, rect, s: float) -> None:
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = rect
    d.rounded_rectangle([x0, y0, x1, y1], radius=5 * s, fill=PANEL, outline=(40, 47, 66))
    m = run.metrics
    t = np.array(m["times"])
    dist = np.array(m["distance_curve"])
    st = np.array(m["straightness_curve"])
    px0, px1 = x0 + 40 * s, x1 - 44 * s
    py0, py1 = y0 + 20 * s, y1 - 16 * s

    def X(tt):
        return px0 + (px1 - px0) * tt

    dmax = max(float(dist.max()), 1e-3) * 1.1
    smax = max(float(st.max()), 1.2) * 1.08
    for k in range(5):
        gx = X(k / 4)
        d.line([(gx, py0), (gx, py1)], fill=GRID, width=1)
        d.text((gx, py1 + 2 * s), f"{k / 4:.2f}", fill=MUTED, font=_mono(8 * s), anchor="ma")
    for series, vmax, col, side in ((dist, dmax, CYAN, "l"), (st, smax, MAGENTA, "r")):
        baseline = 0 if side == "l" else 1
        pts = [
            (X(tt), py1 - (py1 - py0) * (v - baseline) / (vmax - baseline))
            for tt, v in zip(t, series, strict=True)
        ]
        if len(pts) > 1:
            d.line(pts, fill=col, width=max(1, int(1.6 * s)))
        for xx, yy in pts:
            d.ellipse([xx - 1.3 * s, yy - 1.3 * s, xx + 1.3 * s, yy + 1.3 * s], fill=col)
        if side == "l":
            d.text((px0 - 5 * s, py0), f"{vmax:.1f}", fill=col, font=_mono(8 * s), anchor="rm")
            d.text((px0 - 5 * s, py1), "0", fill=col, font=_mono(8 * s), anchor="rm")
        else:
            d.text((px1 + 5 * s, py0), f"{vmax:.1f}", fill=col, font=_mono(8 * s), anchor="lm")
            d.text((px1 + 5 * s, py1), "1", fill=col, font=_mono(8 * s), anchor="lm")
    fb = _font(9.5 * s, bold=True)
    d.text((x0 + 8 * s, y0 + 4 * s), "Distance to reference", fill=CYAN, font=fb)
    lab = "Path straightness"
    d.text((x1 - 8 * s - d.textlength(lab, font=fb), y0 + 4 * s), lab, fill=MAGENTA, font=fb)
    mid = "generative time  t   ·   0 = Gaussian prior   →   1 = data"
    if run.preset.view == "sweep":
        mid = f"generative time  t   ·   curves for {run.labels[run.summary_run]}"
    d.text(((x0 + x1) / 2, y0 + 4 * s), mid, fill=MUTED, font=_font(9 * s), anchor="ma")


def _header(d: ImageDraw.ImageDraw, run: RunResult, width: int, s: float) -> float:
    p = run.preset
    d.text((18 * s, 8 * s), p.title, fill=TEXT, font=_font(21 * s, bold=True))
    d.text((18 * s, 35 * s), p.tagline, fill=MUTED, font=_font(11 * s))
    brand = "proofgauge / diffuselab"
    bf = _font(12.5 * s, bold=True)
    d.text((width - 18 * s - d.textlength(brand, font=bf), 11 * s), brand, fill=GOLD, font=bf)
    return 56 * s


def _sweep_panels(img: Image.Image, run: RunResult, rect, s: float, k: int) -> None:
    x0, y0, x1, y1 = rect
    n = len(run.runs)
    gap = 10 * s
    pw = (x1 - x0 - gap * (n - 1)) / n
    d = ImageDraw.Draw(img)
    centers = run.gmm.mode_centers()
    for i, (r, lab) in enumerate(zip(run.runs, run.labels, strict=True)):
        points = r.trajectory[k]
        rms = float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(-1).mean()))
        px0 = x0 + i * (pw + gap)
        sub = (px0, y0 + 22 * s, px0 + pw, y1)
        panel, view, offset = _plot_panel(sub, run.preset.extent, s)
        _reference(panel, view, run.reference, s * 0.8)
        _trajectories(panel, view, r.trajectory[:k + 1], r.times[:k + 1], s * 0.8, n_show=45)
        _particles(panel, view, r.trajectory[0], s * 0.6, CYAN, 1.2, 0.3)
        _particles(panel, view, points, s * 0.8, GOLD, 1.8)
        img.paste(panel, offset)
        c = view(centers[run.preset.class_modes[0]][None])[0]
        c += offset
        rr = 0.55 * view.scale
        d.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], outline=(255, 120, 120), width=max(1, int(s)))
        if i == run.summary_run:
            d.rectangle(sub, outline=GOLD, width=max(1, round(1.5 * s)))
        d.text((px0 + 4 * s, y0 + 2 * s), lab, fill=GOLD, font=_font(13 * s, bold=True))
        d.text((px0 + pw - 4 * s, y0 + 4 * s), f"RMS {rms:.3f}", fill=CYAN,
               font=_mono(10 * s), anchor="ra")


def render_run(run: RunResult, width: int = 960, height: int = 600, progress: float = 1.0) -> Image.Image:
    """Render one preset. `progress` in [0, 1] reveals the transport up to that generative time."""
    s = min(width / 960.0, height / 600.0)
    p = run.preset
    k = step_index(progress, p.steps)
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    top = _header(d, run, width, s)
    strip_h = 104 * s
    area = (18 * s, top, width - 18 * s, height - strip_h - 12 * s)
    _strip(img, run, (18 * s, height - strip_h - 4 * s, width - 18 * s, height - 6 * s), s)
    d = ImageDraw.Draw(img)

    if p.view == "sweep":
        _sweep_panels(img, run, area, s, k)
        if k < p.steps:
            d.text((width - 18 * s, 35 * s), f"Step {k}/{p.steps} · t = {k / p.steps:.4f} · full curves",
                   fill=TEXT, font=_mono(10 * s), anchor="ra")
        return img

    panel, view, offset = _plot_panel(area, p.extent, s)
    _reference(panel, view, run.reference, s)
    main = run.runs[0]
    traj, times = main.trajectory, main.times

    if p.view == "field":
        _vector_field(panel, view, MixtureModel(run.gmm), s, t_gen=float(times[k]))
        _particles(panel, view, traj[k], s, GOLD, 1.7)
    else:
        _trajectories(panel, view, traj[: k + 1], times[: k + 1], s,
                      n_show=90 if p.sampler != "ddpm" else 60)
        if k == 0:
            _particles(panel, view, traj[0], s, CYAN, 1.6, 0.8)
        else:
            _particles(panel, view, traj[0], s, CYAN, 1.3, 0.25)
            _particles(panel, view, traj[k], s, _lerp(CYAN, GOLD, float(times[k])), 1.9)

    img.paste(panel, offset)
    d = ImageDraw.Draw(img)
    _hud(d, run, area[0] + 10 * s, area[1] + 10 * s, s, k)
    lx, ly = area[2] - 10 * s, area[3] - 10 * s
    items = [("prior  x₀ ~ N(0, I)", CYAN), ("transported particles", GOLD), ("target samples", (110, 122, 150))]
    if p.view == "field":
        items.insert(2, ("score quiver / PF streamlines", MAGENTA))
    f = _font(9.5 * s)
    for i, (lab, col) in enumerate(reversed(items)):
        yy = ly - i * 14 * s
        tw = d.textlength(lab, font=f)
        d.ellipse([lx - tw - 14 * s, yy - 11 * s, lx - tw - 6 * s, yy - 3 * s], fill=col)
        d.text((lx - tw, yy - 14 * s), lab, fill=MUTED, font=f)
    stamp = f"t = {float(times[k]):.2f}"
    if k < p.steps:
        stamp = f"Step {k}/{p.steps} · t = {k / p.steps:.4f}"
        d.text((area[2] - 10 * s, area[1] + 24 * s), "Curves show full run", fill=MUTED,
               font=_mono(10 * s), anchor="ra")
    d.text((area[2] - 10 * s, area[1] + 8 * s), stamp, fill=TEXT, font=_mono(11 * s), anchor="ra")
    return img


def render_frame(key: str, width: int = 960, height: int = 600, *, progress: float = 1.0, **kw) -> Image.Image:
    return render_run(simulate(key, **kw), width, height, progress)


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png") -> Path:
    tw, th = 960, 600
    sheet = Image.new("RGB", (tw * 3, th * 2), BG)
    for i, p in enumerate(PRESET_LIST):
        tile = render_run(simulate(p.key), tw, th)
        sheet.paste(tile, ((i % 3) * tw, (i // 3) * th))
    out = Path(output)
    with staged_output(out, ".png") as staged:
        sheet.save(staged, format="PNG", optimize=True)
    return out


def _demo_panel(run: RunResult, progress: float, label: str) -> Image.Image:
    """Render at twice the final 240x270 size so both axes keep the same scale."""
    width, height = 480, 540
    s = 1.0
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    area = (10, 44, width - 10, height - 10)
    view = View(area, run.preset.extent)
    _grid(d, view, s)
    _reference(img, view, run.reference, s)
    main = run.runs[0]
    traj, times = main.trajectory, main.times
    k = step_index(progress, len(times) - 1)
    _trajectories(img, view, traj[: k + 1], times[: k + 1], s, n_show=70)
    if k == 0:
        _particles(img, view, traj[0], s, CYAN, 1.8, 0.8)
    else:
        _particles(img, view, traj[k], s, _lerp(CYAN, GOLD, float(times[k])), 2.2)
    d = ImageDraw.Draw(img)
    d.text((14, 10), label, fill=TEXT, font=_font(22, bold=True))
    d.text((width - 14, 12), f"t = {float(times[k]):.2f}", fill=GOLD, font=_mono(20), anchor="ra")
    return img.resize((240, 270), Image.Resampling.LANCZOS)


def demo_frames(n_frames: int = 56) -> list[Image.Image]:
    if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)) or n_frames < 1:
        raise ValueError("n_frames must be a positive integer")
    left = simulate("ddpm-eight-gaussians", particles=700)
    right = simulate("flow-matching-spiral", particles=700)
    frames = []
    hold = min(6, n_frames // 8)
    for f in range(n_frames):
        u = min(1.0, f / max(1, n_frames - hold - 1))
        prog = u * u * (3 - 2 * u)
        a = _demo_panel(left, prog, "DDPM · reverse SDE")
        b = _demo_panel(right, prog, "Flow Matching · linear")
        canvas = Image.new("RGB", (480, 270), BG)
        canvas.paste(a, (0, 0))
        canvas.paste(b, (240, 0))
        ImageDraw.Draw(canvas).line([(240, 0), (240, 270)], fill=(40, 47, 66), width=1)
        frames.append(canvas)
    return frames


def render_demo_gif(output: str | Path = "docs/demo.gif") -> Path:
    imgs = demo_frames()
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    out = Path(output)
    with staged_output(out, ".gif") as staged:
        pal[0].save(staged, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    return out


__all__ = ["demo_frames", "render_demo_gif", "render_frame", "render_proof_sheet", "render_run"]
