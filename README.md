# diffuselab

Explore how a cloud of 2D Gaussian noise becomes a target distribution under DDPM, DDIM, Flow Matching, Rectified Flow or Classifier-Free Guidance (CFG). All examples use synthetic points and run locally on a CPU with Python 3.11+, NumPy and Pillow.

![DDPM reverse SDE and Flow Matching trajectories](docs/demo.gif)

## Run a first experiment

From the repository root, in a Python virtual environment, run the following.

```bash
python -m pip install .
diffuselab list
diffuselab render --preset flow-matching-spiral -o build/spiral.png
diffuselab render --preset ddpm-eight-gaussians --progress 0.5 -o build/halfway.png
diffuselab sample --preset rectified-flow-4step
diffuselab studio
```

Open [the local studio](http://127.0.0.1:8765) to adjust a preset and export PNG or JSON. Stop the server with Ctrl+C. The CLI accepts `--sampler`, `--steps`, `--particles` and a nonnegative `--seed`. The CFG sweep also accepts `--cfg`. Steps are clamped to 1–400, particles to 50–3000 and CFG to 0–15. JSON records the effective parameters. Use modest particle counts for interactive work, especially with reflow.

## Match a figure to its points

In Studio, use **Preview step** to move from step 0 (the original noise) to the last integration step. The preview and its readout come from one simulation. The PNG download uses those exact preview bytes. When a setting changes, both export links stay unavailable until the new image is ready.

Use the same settings in the CLI to save an intermediate step and its data.

```bash
diffuselab render --preset ddim-two-moons --steps 10 --particles 50 --seed 44 \
  --progress 0.5 -o build/step-5.png
diffuselab sample --preset ddim-two-moons --steps 10 --particles 50 --seed 44 \
  --progress 0.5 --trajectory -o build/step-5.json
```

This example shows **step 5 of 10**. The image reports 10 field evaluations and a Chamfer distance of about 0.455. The full run takes 20 evaluations and ends near 0.208. The two bottom curves always span the full run so different snapshots share the same axes.

```python
import json
from pathlib import Path

data = json.loads(Path("build/step-5.json").read_text())
frame = data["frame"]
assert (frame["step"], frame["time"], frame["nfe"]) == (5, 0.5, 10)
assert data["nfe"] == 20
preview = data["trajectories"][data["summary_run"]]
xy = preview["points"][preview["step_indices"].index(frame["step"])]
assert len(xy) == 50
```

- `--progress` takes a finite value between 0 and 1. It selects the last completed step, with no interpolation. For exact selection use `step / steps`. The example uses the first five steps of the ten-step run. Running the solver with `--steps 5` changes the integration grid.
- With a selection, `frame` records the requested progress, displayed time, step and metrics of the displayed points. For a guidance comparison, `frame.sweep` records each panel at that step. The top-level fields retain the final metrics. Omitting `--progress` preserves the original JSON layout.
- The trajectory preview reserves space for the selected step, the prior and the final step, including in long runs. On the Python side, pass the same `progress` value to `render_run`, `telemetry` and `diffuselab.presets.analysis_json`.

File exports use a temporary file next to the output and replace an existing regular file only after encoding succeeds. Use `.png` for a figure or sheet, `.json` for data and `.gif` for the demo. Extensionless paths are accepted. Conflicting extensions and symbolic link destinations are rejected.

## Reproduce a guidance sweep

How does a tighter cluster affect agreement with the desired distribution? Use identical inputs for the data export and figure.

```bash
diffuselab sample --preset cfg-guidance-sweep --cfg 2 --steps 51 --particles 100 --seed 4 --trajectory -o build/sweep.json
diffuselab render --preset cfg-guidance-sweep --cfg 2 --steps 51 --particles 100 --seed 4 -o build/sweep.png
```

The default sweep uses weights 1, 2.5, 5 and 7.5. A requested weight selects a panel and adds it in sorted order when needed. The gold border, headline metrics and both curves refer to that panel. All panels use the same prior and, for DDPM, the same random increments. The pink circle marks the conditioned mode. Faint reference points show the whole mixture.

| Weight | Sampling evaluations | Cluster RMS | Chamfer to mode 0 |
|---|---:|---:|---:|
| 1 | 102 | 0.1826 | 0.0609 |
| 2 | 204 | 0.1098 | 0.0990 |
| 7.5 | 204 | 0.0664 | 0.6024 |

In this run, increasing guidance shrinks the cloud while moving it away from the target. Cluster RMS measures dispersion around the generated centroid. `class_spread` measures mean distance to the target component centre. The target itself has nonzero width.

Check the export from Python.

```python
import json
from pathlib import Path

data = json.loads(Path("build/sweep.json").read_text())
i = data["summary_run"]                 # zero-based index, default weight 1
assert data["sweep"][i]["cfg_scale"] == data["cfg_scale"] == 2
assert data["nfe"] == 204
assert len(data["times"]) == 52
preview = data["trajectories"][i]
assert preview["step_indices"][-1] == 51
assert preview["times"][-1] == 1.0
```

`--trajectory` includes curves for every step and a preview of each run with up to 25 frames and 150 particles. It always includes the prior and final frame. Coordinates and times are rounded to four decimal places. Use `step_indices`, `particle_indices` and the per-preview `times` to align points. For complete arrays at native precision, use the Python API.

```python
from diffuselab import simulate, telemetry

run = simulate("cfg-guidance-sweep", cfg_scale=2, steps=51, particles=100, seed=4)
print(telemetry(run))
traj = run.runs[run.summary_run].trajectory
assert traj.shape == (52, 100, 2)
```

## Model and numerical checks

Each target is an isotropic Gaussian mixture. Adding Gaussian noise gives another mixture, so the score $\nabla_x \log p_t(x)$ is available in closed form. Generative time runs from 0 (standard Gaussian) to 1 (target). VP diffusion uses noise time $s=1-t$.

| Preset | Method | Default steps |
|---|---|---:|
| `ddpm-eight-gaussians` | Reverse VP SDE with Euler–Maruyama | 50 |
| `ddim-two-moons` | VP probability-flow ODE with midpoint RK2 | 20 |
| `flow-matching-spiral` | Linear interpolation of independent endpoints with midpoint RK2 | 24 |
| `rectified-flow-4step` | Kernel regression on Flow Matching pairs, then Euler integration | 4 |
| `cfg-guidance-sweep` | DDIM conditioned on mode 0 of eight Gaussians | 30 |
| `score-vector-field` | Concentric rings with VP score arrows and probability-flow paths | 40 |

DDIM evaluates the finite limit of the probability-flow drift at the noise endpoint. With $a=\sqrt{\bar\alpha(s)}$, the mixture score lets us cancel $a$ in $(a'/a)(x+\nabla_x\log p_s(x))$ before evaluation. For a single component with mean $\mu$ and standard deviation $\sigma$, the exact final map is $z\mapsto\mu+\sigma z$. This gives a direct convergence check independent of reference sampling.

```python
import numpy as np
from diffuselab import MixtureModel, get_distribution, sample_vp

g = get_distribution("eight-gaussians")
model = MixtureModel(g, (0,))
z = np.array([[0., 0.], [-1., 0.], [2., 2.]])
for n in (80, 160, 320):
    sample = sample_vp(model, z, n, stochastic=False)
    error = np.max(np.abs(sample.final - (g.means[0] + g.std * z)))
    print(n, f"{error:.3g}")  # about 1.26e-4, 2.96e-5, 7.19e-6
```

The fields are analytic, but the integrators have discretization error. DDPM caps the cosine rate at 20 near the prior. Linear Flow Matching uses the conditional mean velocity of independent endpoint pairs and makes no global optimal transport guarantee. Rectified Flow fits a kernel to 3,000 simulated pairs with teacher seed 7, 50 teacher steps and bandwidth 0.05. A guided reflow run fits its teacher at the requested weight.

### Check narrow mixtures

Linear Flow Matching uses the component variance
$(1-t)^2 + t^2 \sigma^2$ all the way to the target. At $t=1$ the velocity
equals the observed point and the posterior agrees with VP at $s=0$.
The following two components are only four standard deviations apart.

```python
import numpy as np
from diffuselab import GMM, MixtureModel

g = GMM(np.array([[0., 0.], [4e-4, 0.]]), 1e-4,
        np.array([0.6, 0.4]), np.array([0, 1]))
model = MixtureModel(g)
x = np.array([[1e-4, 1e-4]])
p, _, var = model.fm_posterior(x, 1)
print(var, p[0])  # 1e-08 [0.98793687 0.01206313]
np.testing.assert_allclose(p, model.vp_posterior(x, 0)[0])
np.testing.assert_array_equal(model.fm_velocity(x, 1), x)
```

A custom mixture needs a positive finite component standard deviation and
positive probability mass in the selected class. Zero-weight components
receive zero posterior probability. Times must be in [0, 1]. Narrow targets
may require finer integration even when the analytic field is exact.

The field routines process point-to-component distances in blocks and
reduce each block to posterior mean centres. Explicit posterior calls still
return the full probability matrix. The samplers allocate one array of
`(steps + 1, particles, 2)` doubles per trajectory. Cached reflow teachers
keep the endpoint pairs only.

## Interpreting the measurements

- **NFE** counts batched field evaluations during sampling. DDPM and rectified Euler use one per step. DDIM and linear Flow Matching use two. Combining conditioned and unconditioned fields at a weight other than 1 doubles those calls. Reflow fitting and rendering are excluded.
- **Chamfer** sums the two mean nearest-neighbour distances in the original coordinates. **Sliced Wasserstein** averages empirical W1 over 64 directions with seed 0. Every point contributes, including when the clouds differ in size.
- **Reference samples** use seed 1234 and a total draw of `max(particles, 800)`. CFG uses only the draws from the selected class for distance metrics. The JSON field `reference_particles` reports the resulting count. The distance curve averages one-way nearest distances to at most the first 400 reference points.
- **Mode coverage** measures diversity across the full target, even in a conditioned experiment. A point votes for its nearest component only within four standard deviations. A mode needs at least one vote and at least a quarter of its expected population by mixture weight. One covered mode among eight gives 12.5%.
- **Straightness** averages path length divided by displacement, excluding displacements up to $10^{-6}$. A straight path scores 1. The initial frame also uses 1.
- **Progress** reveals the latest available frame at or before the requested time. Panel RMS and score arrows follow the frame. The curves, final summary and field streamlines describe complete paths.

The images checked into `docs/` illustrate the initial release and retain its original labels and measurements. To generate current versions without overwriting them, run the following.

```bash
diffuselab sheet -o build/proof-sheet.png
diffuselab demo -o build/demo.gif
```

![Six initial preset illustrations](docs/proof-sheet.png)

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest tests/test_numerical_accuracy.py tests/test_mixture_fields.py
pytest
```

The focused suite checks analytic convergence, empirical distances, mode assignments, evaluation counts and reproducible exports. The full suite also renders the proof sheet and GIF and checks the local HTTP server.

## License

MIT © 2026 proofgauge

### Using Studio in a narrow window

At widths up to 800 px, use the Settings and Preview links to move between the controls and a full-width image. The browser test checks both links, the rendered preview width and the form labels at eight window sizes. It also checks that the selected step, downloaded PNG and JSON agree and that stale downloads are disabled while a new image loads. Run `python -m pytest tests/test_displayed_step.py` for the corresponding offline checks.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.
