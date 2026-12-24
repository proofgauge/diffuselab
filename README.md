# diffuselab

**2D generative diffusion & flow-matching trajectory simulator** — DDPM, DDIM, Flow Matching, Rectified Flow and Classifier-Free Guidance, with *exact* closed-form scores. CPU-only, pure Python + NumPy, MIT licensed.

![diffuselab demo: DDPM reverse SDE vs Flow Matching](docs/demo.gif)

## Why exact scores?

Every target distribution (eight Gaussians, two moons, checkerboard, double spiral, concentric rings, Swiss roll) is a Gaussian mixture. A noised Gaussian mixture is again a Gaussian mixture, so the score $\nabla_x \log p_t(x)$ and the optimal-transport marginal velocity $v_t(x) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$ are available in closed form. There is no training error, so every difference you see between samplers comes from the *sampler itself*: stochasticity, curvature of the probability-flow ODE, path straightening, or guidance.

Generative time $t$ runs from $0$ (standard Gaussian prior) to $1$ (data manifold).

| Sampler | Equation integrated | Character |
|---|---|---|
| **DDPM** | reverse VP SDE (Euler–Maruyama), cosine schedule | stochastic, wiggly paths |
| **DDIM** | VP probability-flow ODE (midpoint RK2) | deterministic, smooth |
| **Flow Matching** | linear / OT conditional path velocity (midpoint RK2) | smooth, gently curved |
| **Rectified Flow** | reflow: FM ODE pairs $(z, y)$ + Nadaraya–Watson regression of $y - z$ | near-straight, few-step |
| **CFG** | $\tilde s = s_\varnothing + w\,(s_c - s_\varnothing)$ | sharper conditional modes |

## Presets

| Preset | Sampler | Target | What it shows |
|---|---|---|---|
| `ddpm-eight-gaussians` | DDPM, 50 steps | 8 Gaussians | stochastic reverse SDE coalescing noise into 8 modes |
| `ddim-two-moons` | DDIM, 20 steps | two moons | deterministic ODE carving interlocking crescents |
| `flow-matching-spiral` | Flow Matching, 24 steps | double spiral | OT velocity transport along smooth streamlines |
| `rectified-flow-4step` | Rectified Flow, 4 Euler steps | checkerboard | straightened paths, straightness ≈ 1.007 |
| `cfg-guidance-sweep` | guided DDIM | 8 Gaussians, class = mode 0 | $w = 1 \to 7.5$: cluster RMS 0.19 → 0.06 |
| `score-vector-field` | DDIM, 40 steps | concentric rings | quiver of $\nabla_x \log p_t(x)$ + probability-flow streamlines |

![3x2 proof sheet of all six presets](docs/proof-sheet.png)

## Metrics

- **Chamfer distance** between generated particles and reference target samples.
- **Sliced Wasserstein distance** (64 random projections).
- **Trajectory straightness ratio**: path length divided by straight-line displacement (1 = perfectly straight). Typical values: DDPM ≈ 12, Flow Matching ≈ 3.2, DDIM ≈ 1.5, Rectified Flow ≈ 1.007.
- **NFE**: number of function evaluations.
- **Mode coverage %**: share of target modes that receive at least a quarter of their fair share of samples.

## Install & use

```bash
pip install .
diffuselab list
diffuselab render --preset flow-matching-spiral -o spiral.png
diffuselab render --preset ddpm-eight-gaussians --progress 0.5 -o halfway.png
diffuselab sample --preset rectified-flow-4step
diffuselab sample --preset ddim-two-moons --sampler ddpm --steps 50 --trajectory -o traj.json
diffuselab sheet          # docs/proof-sheet.png
diffuselab demo           # docs/demo.gif (480x270, 10 fps)
diffuselab studio         # http://127.0.0.1:8765
```

Common overrides: `--sampler {ddpm,ddim,flow-matching,rectified-flow}`, `--steps`, `--cfg`, `--particles`, `--seed`.

The dark-mode studio offers sliders for preset, sampler, steps, CFG scale, particle count and noise seed, with one-click PNG / JSON export.

## Python API

```python
from diffuselab import simulate, telemetry

run = simulate("rectified-flow-4step", steps=2)
print(telemetry(run))
traj = run.runs[0].trajectory   # (steps + 1, N, 2), index 0 = Gaussian prior
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT © 2026 proofgauge
