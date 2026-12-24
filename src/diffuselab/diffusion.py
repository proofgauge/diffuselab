"""Exact analytic score / velocity core for 2D Gaussian-mixture generative models.

Conventions
-----------
* Generative time `t` runs from 0 (standard Gaussian prior) to 1 (data manifold).
* Variance-preserving (VP) diffusion uses noise time `s = 1 - t` with the cosine
  schedule `alpha_bar(s)`; `x_s = sqrt(alpha_bar) x_1 + sqrt(1 - alpha_bar) eps`.
* Linear (optimal-transport) flow matching interpolates `x_t = (1 - t) x_0 + t x_1`.

Every target distribution is a Gaussian mixture, so the noised marginal is again a
Gaussian mixture and the score `grad log p_t(x)` and the marginal velocity field
`v_t(x) = E[x_1 - x_0 | x_t = x]` are available in closed form (no training error).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


# --------------------------------------------------------------------------------------
# Target distributions (Gaussian mixtures)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GMM:
    """Isotropic Gaussian mixture in 2D. `labels` groups components into modes."""

    means: Array
    std: float
    weights: Array
    labels: Array
    name: str = "gmm"
    mode_names: tuple[str, ...] = ()

    @property
    def n_modes(self) -> int:
        return int(self.labels.max()) + 1

    def mode_centers(self) -> Array:
        return np.array([self.means[self.labels == m].mean(axis=0) for m in range(self.n_modes)])

    def sample(self, n: int, rng: np.random.Generator) -> tuple[Array, Array]:
        k = rng.choice(len(self.means), size=n, p=self.weights)
        x = self.means[k] + self.std * rng.standard_normal((n, 2))
        return x, self.labels[k]


def _gmm(means: Array, std: float, labels: Array, name: str, mode_names: tuple[str, ...] = ()) -> GMM:
    means = np.asarray(means, dtype=float)
    labels = np.asarray(labels, dtype=int)
    w = np.full(len(means), 1.0 / len(means))
    return GMM(means, std, w, labels, name, mode_names)


def eight_gaussians(radius: float = 2.2, std: float = 0.13) -> GMM:
    ang = np.arange(8) * np.pi / 4
    means = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
    return _gmm(means, std, np.arange(8), "eight-gaussians")


def two_moons(std: float = 0.11, per_moon: int = 28) -> GMM:
    u = np.linspace(0.0, np.pi, per_moon)
    upper = np.stack([np.cos(u), np.sin(u)], axis=1)
    lower = np.stack([1.0 - np.cos(u), 0.5 - np.sin(u)], axis=1)
    means = np.concatenate([upper, lower]) * 1.55 + np.array([-0.78, -0.38])
    labels = np.concatenate([np.zeros(per_moon), np.ones(per_moon)])
    return _gmm(means, std, labels, "two-moons", ("upper moon", "lower moon"))


def checkerboard(std: float = 0.12, per_cell: int = 3) -> GMM:
    means, labels = [], []
    cell = 0
    for i in range(4):
        for j in range(4):
            if (i + j) % 2 == 0:
                cx, cy = -1.5 + i, -1.5 + j
                offs = np.linspace(-0.28, 0.28, per_cell)
                for a in offs:
                    for b in offs:
                        means.append((cx + a, cy + b))
                        labels.append(cell)
                cell += 1
    return _gmm(np.array(means) * 1.15, std, np.array(labels), "checkerboard")


def double_spiral(std: float = 0.09, per_arm: int = 40) -> GMM:
    u = np.linspace(0.35, 3.4 * np.pi, per_arm)
    r = 0.2 + 0.2 * u
    a = np.stack([r * np.cos(u), r * np.sin(u)], axis=1)
    b = np.stack([r * np.cos(u + np.pi), r * np.sin(u + np.pi)], axis=1)
    means = np.concatenate([a, b]) * 1.25
    labels = np.concatenate([np.zeros(per_arm), np.ones(per_arm)])
    return _gmm(means, std, labels, "double-spiral", ("arm A", "arm B"))


def concentric_rings(std: float = 0.08) -> GMM:
    means, labels = [], []
    for m, (rad, n) in enumerate(((0.75, 14), (1.55, 28), (2.35, 42))):
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.1 * m
        means.append(np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1))
        labels += [m] * n
    return _gmm(np.concatenate(means), std, np.array(labels), "concentric-rings",
                ("inner ring", "middle ring", "outer ring"))


def swiss_roll(std: float = 0.09, n: int = 60) -> GMM:
    u = np.linspace(1.5 * np.pi, 4.5 * np.pi, n)
    means = np.stack([u * np.cos(u), u * np.sin(u)], axis=1) * 0.17
    return _gmm(means, std, np.zeros(n), "swiss-roll")


DISTRIBUTIONS = {
    "eight-gaussians": eight_gaussians,
    "two-moons": two_moons,
    "checkerboard": checkerboard,
    "double-spiral": double_spiral,
    "concentric-rings": concentric_rings,
    "swiss-roll": swiss_roll,
}


def get_distribution(name: str) -> GMM:
    if name not in DISTRIBUTIONS:
        raise KeyError(f"unknown distribution {name!r}; choose from {sorted(DISTRIBUTIONS)}")
    return DISTRIBUTIONS[name]()


# --------------------------------------------------------------------------------------
# Schedules
# --------------------------------------------------------------------------------------
_COS_S = 0.008


def vp_alpha_bar(s: Array | float) -> Array:
    """Cosine VP schedule in noise time s (0 = data, 1 = noise)."""
    s = np.asarray(s, dtype=float)
    f = np.cos((s + _COS_S) / (1 + _COS_S) * np.pi / 2) ** 2
    f0 = np.cos(_COS_S / (1 + _COS_S) * np.pi / 2) ** 2
    return np.clip(f / f0, 1e-5, 1.0)


def vp_beta(s: Array | float) -> Array:
    """beta(s) = -d log alpha_bar / ds for the cosine schedule."""
    s = np.asarray(s, dtype=float)
    return np.clip(np.pi / (1 + _COS_S) * np.tan((s + _COS_S) / (1 + _COS_S) * np.pi / 2), 0.0, 20.0)


def _softmax_rows(logits: Array) -> Array:
    logits = logits - logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    return w / w.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------------------
# Closed-form fields
# --------------------------------------------------------------------------------------
@dataclass
class MixtureModel:
    """A (possibly class-conditional) Gaussian mixture with closed-form diffusion fields."""

    gmm: GMM
    class_modes: tuple[int, ...] | None = None  # None = unconditional

    def _components(self) -> tuple[Array, Array]:
        if self.class_modes is None:
            return self.gmm.means, self.gmm.weights
        mask = np.isin(self.gmm.labels, self.class_modes)
        w = self.gmm.weights[mask]
        return self.gmm.means[mask], w / w.sum()

    def vp_posterior(self, x: Array, s: float) -> tuple[Array, Array, float]:
        mu, w = self._components()
        ab = float(vp_alpha_bar(s))
        a = np.sqrt(ab)
        var = ab * self.gmm.std**2 + (1.0 - ab)
        d2 = ((x[:, None, :] - a * mu[None, :, :]) ** 2).sum(-1)
        r = _softmax_rows(np.log(w)[None, :] - d2 / (2.0 * var))
        return r, mu, var

    def vp_score(self, x: Array, s: float) -> Array:
        """grad_x log p_s(x) of the VP-noised mixture."""
        r, mu, var = self.vp_posterior(x, s)
        a = np.sqrt(float(vp_alpha_bar(s)))
        comp = -(x[:, None, :] - a * mu[None, :, :]) / var
        return (r[:, :, None] * comp).sum(axis=1)

    def fm_posterior(self, x: Array, t: float) -> tuple[Array, Array, float]:
        mu, w = self._components()
        var = max((1.0 - t) ** 2 + t**2 * self.gmm.std**2, 1e-6)
        d2 = ((x[:, None, :] - t * mu[None, :, :]) ** 2).sum(-1)
        r = _softmax_rows(np.log(w)[None, :] - d2 / (2.0 * var))
        return r, mu, var

    def fm_velocity(self, x: Array, t: float) -> Array:
        """Marginal OT velocity v_t(x) = E[x_1 - x_0 | x_t = x]."""
        r, mu, var = self.fm_posterior(x, t)
        sd2 = self.gmm.std**2
        dev = x[:, None, :] - t * mu[None, :, :]
        e1 = mu[None, :, :] + (t * sd2 / var) * dev
        e0 = ((1.0 - t) / var) * dev
        return (r[:, :, None] * (e1 - e0)).sum(axis=1)

    def fm_score(self, x: Array, t: float) -> Array:
        r, mu, var = self.fm_posterior(x, t)
        comp = -(x[:, None, :] - t * mu[None, :, :]) / var
        return (r[:, :, None] * comp).sum(axis=1)


# --------------------------------------------------------------------------------------
# Samplers.  Trajectories are stored in generative-time order (index 0 = prior).
# --------------------------------------------------------------------------------------
SAMPLERS = ("ddpm", "ddim", "flow-matching", "rectified-flow")


@dataclass
class SampleResult:
    trajectory: Array  # (steps + 1, N, 2)
    times: Array  # (steps + 1,) generative time
    sampler: str
    nfe: int
    guided: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def final(self) -> Array:
        return self.trajectory[-1]


def _guided(cond: Array, uncond: Array, w: float) -> Array:
    return uncond + w * (cond - uncond)


def sample_vp(
    model: MixtureModel,
    x_init: Array,
    steps: int,
    stochastic: bool,
    cfg_scale: float = 1.0,
    uncond: MixtureModel | None = None,
    rng: np.random.Generator | None = None,
) -> SampleResult:
    """Reverse VP process from noise (s=1) to data (s=0).

    `stochastic=True` integrates the reverse SDE (DDPM ancestral sampling, Euler-Maruyama);
    `stochastic=False` integrates the probability-flow ODE (DDIM) with midpoint RK2.
    """
    rng = rng or np.random.default_rng(0)
    s_grid = np.linspace(1.0, 0.0, steps + 1)
    x = np.array(x_init, dtype=float, copy=True)
    traj = [x.copy()]
    use_cfg = uncond is not None and cfg_scale != 1.0

    def score(xx: Array, ss: float) -> Array:
        sc = model.vp_score(xx, ss)
        if use_cfg:
            sc = _guided(sc, uncond.vp_score(xx, ss), cfg_scale)
        return sc

    for i in range(steps):
        s_now, s_next = float(s_grid[i]), float(s_grid[i + 1])
        ds = s_next - s_now
        if stochastic:
            beta = float(vp_beta(s_now))
            drift = -0.5 * beta * x - beta * score(x, s_now)
            x = x + drift * ds + np.sqrt(beta * abs(ds)) * rng.standard_normal(x.shape)
        else:
            s_mid = 0.5 * (s_now + s_next)
            beta = float(vp_beta(s_mid))

            k1 = -0.5 * beta * x - 0.5 * beta * score(x, s_mid)
            xm = x + 0.5 * ds * k1
            x = x + ds * (-0.5 * beta * xm - 0.5 * beta * score(xm, s_mid))
        traj.append(x.copy())
    return SampleResult(np.array(traj), 1.0 - s_grid, "ddpm" if stochastic else "ddim", steps, use_cfg)


def sample_flow(
    model: MixtureModel,
    x_init: Array,
    steps: int,
    cfg_scale: float = 1.0,
    uncond: MixtureModel | None = None,
) -> SampleResult:
    """Midpoint integration of the OT flow-matching velocity from t=0 to t=1."""
    grid = np.linspace(0.0, 1.0, steps + 1)
    x = np.array(x_init, dtype=float, copy=True)
    traj = [x.copy()]
    use_cfg = uncond is not None and cfg_scale != 1.0

    def vel(xx: Array, tt: float) -> Array:
        v = model.fm_velocity(xx, tt)
        if use_cfg:
            v = _guided(v, uncond.fm_velocity(xx, tt), cfg_scale)
        return v

    for i in range(steps):
        t0, t1 = float(grid[i]), float(grid[i + 1])
        h = t1 - t0
        k1 = vel(x, t0)
        x = x + h * vel(x + 0.5 * h * k1, t0 + 0.5 * h)
        traj.append(x.copy())
    return SampleResult(np.array(traj), grid, "flow-matching", 2 * steps, use_cfg)


# --------------------------------------------------------------------------------------
# Rectified flow: reflow on the ODE coupling + Nadaraya-Watson velocity regression
# --------------------------------------------------------------------------------------
@dataclass
class ReflowField:
    z: Array  # prior endpoints of coupled pairs
    y: Array  # generated endpoints
    bandwidth: float

    def velocity(self, x: Array, t: float) -> Array:
        xt = (1.0 - t) * self.z + t * self.y
        u = self.y - self.z
        d2 = ((x[:, None, :] - xt[None, :, :]) ** 2).sum(-1)
        w = _softmax_rows(-d2 / (2.0 * self.bandwidth**2))
        return w @ u


def fit_reflow(model: MixtureModel, n_pairs: int = 1200, teacher_steps: int = 50, seed: int = 7,
               bandwidth: float = 0.22) -> ReflowField:
    """Generate (noise, data) pairs with the flow-matching ODE and fit the rectified field."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_pairs, 2))
    y = sample_flow(model, z, teacher_steps).final
    return ReflowField(z, y, bandwidth)


def sample_rectified(field_: ReflowField, x_init: Array, steps: int) -> SampleResult:
    """Plain Euler integration of the rectified field (NFE = steps)."""
    grid = np.linspace(0.0, 1.0, steps + 1)
    x = np.array(x_init, dtype=float, copy=True)
    traj = [x.copy()]
    for i in range(steps):
        t0, t1 = float(grid[i]), float(grid[i + 1])
        x = x + (t1 - t0) * field_.velocity(x, t0)
        traj.append(x.copy())
    return SampleResult(np.array(traj), grid, "rectified-flow", steps)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def chamfer_distance(a: Array, b: Array) -> float:
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean() + d.min(axis=0).mean())


def sliced_wasserstein(a: Array, b: Array, n_proj: int = 64, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, np.pi, n_proj)
    dirs = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    n = min(len(a), len(b))
    pa = np.sort(a[:n] @ dirs.T, axis=0)
    pb = np.sort(b[:n] @ dirs.T, axis=0)
    return float(np.abs(pa - pb).mean())


def straightness_ratio(traj: Array) -> float:
    """Mean path length divided by straight-line displacement (>= 1; 1 = perfectly straight)."""
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=-1).sum(axis=0)
    disp = np.linalg.norm(traj[-1] - traj[0], axis=-1)
    ok = disp > 1e-6
    return float(np.mean(seg[ok] / disp[ok]))


def path_lengths(traj: Array) -> Array:
    """Cumulative path length per particle, shape (steps + 1, N)."""
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=-1)
    return np.concatenate([np.zeros((1, traj.shape[1])), np.cumsum(seg, axis=0)])


def distance_to_manifold(points: Array, reference: Array) -> Array:
    d = np.sqrt(((points[:, None, :] - reference[None, :, :]) ** 2).sum(-1))
    return d.min(axis=1)


def mode_coverage(points: Array, gmm: GMM, radius_mult: float = 4.0, min_frac: float = 0.25) -> float:
    """Percentage of modes whose neighbourhood holds at least `min_frac` of its fair share."""
    centers = gmm.mode_centers()
    fair = len(points) / gmm.n_modes
    covered = 0
    for m in range(gmm.n_modes):
        comp = gmm.means[gmm.labels == m]
        c = centers[m]
        spread = float(np.linalg.norm(comp - c, axis=1).max())
        rad = spread + radius_mult * gmm.std
        covered += int((np.linalg.norm(points - c, axis=1) <= rad).sum() >= max(1.0, min_frac * fair))
    return float(100.0 * covered / gmm.n_modes)


def mode_spread(points: Array, gmm: GMM) -> float:
    """Mean distance of samples to their nearest mode centre (lower = tighter concentration)."""
    centers = gmm.mode_centers()
    d = np.sqrt(((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean())


__all__ = [
    "DISTRIBUTIONS", "GMM", "MixtureModel", "ReflowField", "SAMPLERS", "SampleResult",
    "chamfer_distance", "checkerboard", "concentric_rings", "distance_to_manifold",
    "double_spiral", "eight_gaussians", "fit_reflow", "get_distribution", "mode_coverage",
    "mode_spread", "path_lengths", "sample_flow", "sample_rectified", "sample_vp",
    "sliced_wasserstein", "straightness_ratio", "swiss_roll", "two_moons", "vp_alpha_bar", "vp_beta",
]
