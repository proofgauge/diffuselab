"""Exact analytic score / velocity core for 2D Gaussian-mixture generative models.

Conventions
-----------
* Generative time `t` runs from 0 (standard Gaussian prior) to 1 (data manifold).
* Variance-preserving (VP) diffusion uses noise time `s = 1 - t` with the cosine
  schedule `alpha_bar(s)`; `x_s = sqrt(alpha_bar) x_1 + sqrt(1 - alpha_bar) eps`.
* Linear flow matching interpolates independent endpoints as `x_t = (1 - t) x_0 + t x_1`.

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
_COS_RATE = np.pi / (2 * (1 + _COS_S))
_COS_NORM = np.cos(_COS_S * _COS_RATE)


def vp_alpha_bar(s: Array | float) -> Array:
    """Cosine VP schedule in noise time s (0 = data, 1 = noise)."""
    s = np.asarray(s, dtype=float)
    a = np.cos((s + _COS_S) * _COS_RATE) / _COS_NORM
    return np.where(s == 1.0, 0.0, a * a)


def vp_beta(s: Array | float) -> Array:
    """Euler–Maruyama rate, capped at 20 near the singular noise endpoint."""
    s = np.asarray(s, dtype=float)
    return np.clip(np.pi / (1 + _COS_S) * np.tan((s + _COS_S) / (1 + _COS_S) * np.pi / 2), 0.0, 20.0)


def _softmax_rows(logits: Array) -> Array:
    """Normalize a scratch matrix in place."""
    logits -= logits.max(axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=1, keepdims=True)
    return logits


# --------------------------------------------------------------------------------------
# Closed-form fields
# --------------------------------------------------------------------------------------
@dataclass
class MixtureModel:
    """A (possibly class-conditional) Gaussian mixture with closed-form diffusion fields."""

    gmm: GMM
    class_modes: tuple[int, ...] | None = None  # None = unconditional

    def _components(self) -> tuple[Array, Array]:
        mu, w = _points(self.gmm.means), np.asarray(self.gmm.weights, dtype=float)
        if w.shape != (len(mu),) or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("expected one finite nonnegative weight per component")
        if self.class_modes is not None:
            mask = np.isin(self.gmm.labels, self.class_modes)
            mu, w = mu[mask], w[mask]
        if not np.any(w > 0):
            raise ValueError("selected mixture must have positive mass")
        return mu, w

    def _variance(self) -> float:
        sd = float(self.gmm.std)
        if not (sd > 0 and 0 < sd * sd < np.inf):
            raise ValueError("expected a positive standard deviation with finite nonzero variance")
        return sd * sd

    def _vp_params(self, s: float) -> tuple[float, float]:
        if not 0 <= s <= 1:
            raise ValueError("noise time must be in [0, 1]")
        sd2 = self._variance()
        if s == 1:
            return 0.0, 1.0
        ab = float(vp_alpha_bar(s))
        # Evaluate 1 - alpha_bar without subtracting near-equal numbers at s=0.
        noise = np.sin(s * _COS_RATE) * np.sin((s + 2 * _COS_S) * _COS_RATE) / _COS_NORM**2
        return np.sqrt(ab), ab * sd2 + noise

    def _fm_params(self, t: float) -> tuple[float, float]:
        if not 0 <= t <= 1:
            raise ValueError("generative time must be in [0, 1]")
        return t, (1.0 - t) ** 2 + t**2 * self._variance()

    def _posterior(
        self, x: Array, scale: float, var: float, *, mean: bool = False,
    ) -> tuple[Array, Array, float]:
        """Return component probabilities or reduce each block to E[mu | x]."""
        mu, w = self._components()
        log_w = np.log(w, out=np.full_like(w, -np.inf), where=w > 0)
        values = np.empty((len(x), 2 if mean else len(mu)))
        inactive = w == 0
        for rows, d2 in _squared_blocks(x, scale * mu):
            # Remove the common distance before scaling. Adding log weights
            # to very large negative exponents would erase unequal priors.
            d2[:, inactive] = np.inf
            d2 -= d2.min(axis=1, keepdims=True)
            d2 *= -0.5
            with np.errstate(over="ignore"):
                d2 /= var  # far components may legitimately have zero posterior
            d2 += log_w
            probs = _softmax_rows(d2)
            values[rows] = probs @ mu if mean else probs
        return values, mu, var

    def vp_posterior(self, x: Array, s: float) -> tuple[Array, Array, float]:
        return self._posterior(_points(x), *self._vp_params(s))

    def vp_score(self, x: Array, s: float) -> Array:
        """grad_x log p_s(x) of the VP-noised mixture."""
        x = _points(x)
        a, var = self._vp_params(s)
        mean, _, _ = self._posterior(x, a, var, mean=True)
        return (a * mean - x) / var

    def vp_velocity(self, x: Array, s: float) -> Array:
        """Probability-flow velocity in noise time, including its finite limit at s=1.

        With a = sqrt(alpha_bar), the drift is a'/a * (x + score). Cancel a
        analytically before evaluating the mixture, avoiding an infinite rate
        times a vanishing residual at the Gaussian prior.
        """
        x = _points(x)
        a, var = self._vp_params(s)
        mean, _, _ = self._posterior(x, a, var, mean=True)
        da = -_COS_RATE * np.sin((s + _COS_S) * _COS_RATE) / _COS_NORM
        return da * (mean - a * x + a * float(self.gmm.std)**2 * x) / var

    def fm_posterior(self, x: Array, t: float) -> tuple[Array, Array, float]:
        return self._posterior(_points(x), *self._fm_params(t))

    def fm_velocity(self, x: Array, t: float) -> Array:
        """Marginal velocity v_t(x) = E[x_1 - x_0 | x_t = x]."""
        x = _points(x)
        _, var = self._fm_params(t)
        if t == 1.0:
            self._components()
            return x.copy()
        mean, _, _ = self._posterior(x, t, var, mean=True)
        # All components have the same conditional covariance. Average their
        # centres first to avoid materializing two (points, components, 2) tensors.
        return mean + ((t * float(self.gmm.std)**2 - (1.0 - t)) / var) * (x - t * mean)

    def fm_score(self, x: Array, t: float) -> Array:
        x = _points(x)
        _, var = self._fm_params(t)
        mean, _, _ = self._posterior(x, t, var, mean=True)
        return (t * mean - x) / var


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


def _trajectory(x_init: Array, steps: int) -> Array:
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    initial = _points(x_init)
    traj = np.empty((steps + 1, *initial.shape))
    traj[0] = initial
    return traj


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
    traj = _trajectory(x_init, steps)
    s_grid = np.linspace(1.0, 0.0, steps + 1)
    x = traj[0]
    if not np.isfinite(cfg_scale):
        raise ValueError("cfg_scale must be finite")
    use_cfg = uncond is not None and cfg_scale != 1.0

    def evaluate(xx: Array, ss: float) -> Array:
        sc = model.vp_score(xx, ss) if stochastic else model.vp_velocity(xx, ss)
        if use_cfg:
            base = uncond.vp_score(xx, ss) if stochastic else uncond.vp_velocity(xx, ss)
            sc = _guided(sc, base, cfg_scale)
        return sc

    for i in range(steps):
        s_now, s_next = float(s_grid[i]), float(s_grid[i + 1])
        ds = s_next - s_now
        if stochastic:
            beta = float(vp_beta(s_now))
            drift = -0.5 * beta * x - beta * evaluate(x, s_now)
            x = x + drift * ds + np.sqrt(beta * abs(ds)) * rng.standard_normal(x.shape)
        else:
            s_mid = 0.5 * (s_now + s_next)
            k1 = evaluate(x, s_now)
            xm = x + 0.5 * ds * k1
            x = x + ds * evaluate(xm, s_mid)
        traj[i + 1] = x
    nfe = steps * (1 if stochastic else 2) * (2 if use_cfg else 1)
    return SampleResult(traj, 1.0 - s_grid, "ddpm" if stochastic else "ddim", nfe, use_cfg)


def sample_flow(
    model: MixtureModel,
    x_init: Array,
    steps: int,
    cfg_scale: float = 1.0,
    uncond: MixtureModel | None = None,
) -> SampleResult:
    """Midpoint integration of the linear flow-matching velocity from t=0 to t=1."""
    traj = _trajectory(x_init, steps)
    grid = np.linspace(0.0, 1.0, steps + 1)
    x = traj[0]
    if not np.isfinite(cfg_scale):
        raise ValueError("cfg_scale must be finite")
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
        traj[i + 1] = x
    return SampleResult(traj, grid, "flow-matching", 2 * steps * (2 if use_cfg else 1), use_cfg)


# --------------------------------------------------------------------------------------
# Rectified flow: reflow on the ODE coupling + Nadaraya-Watson velocity regression
# --------------------------------------------------------------------------------------
@dataclass
class ReflowField:
    z: Array  # prior endpoints of coupled pairs
    y: Array  # generated endpoints
    bandwidth: float

    def __post_init__(self) -> None:
        self.z, self.y = _points(self.z), _points(self.y)
        if self.z.shape != self.y.shape:
            raise ValueError("expected matching prior and target endpoint counts")
        if not 0 < self.bandwidth < np.inf:
            raise ValueError("bandwidth must be positive and finite")

    def velocity(self, x: Array, t: float) -> Array:
        x = _points(x)
        if not 0 <= t <= 1:
            raise ValueError("generative time must be in [0, 1]")
        xt = (1.0 - t) * self.z + t * self.y
        u = self.y - self.z
        result = np.empty(x.shape, dtype=float)
        for rows, d2 in _squared_blocks(x, xt):
            w = _softmax_rows(-d2 / (2.0 * self.bandwidth**2))
            result[rows] = w @ u
        return result


def fit_reflow(model: MixtureModel, n_pairs: int = 1200, teacher_steps: int = 50, seed: int = 7,
               bandwidth: float = 0.22, *, cfg_scale: float = 1.0,
               uncond: MixtureModel | None = None) -> ReflowField:
    """Generate (noise, data) pairs with the flow-matching ODE and fit the rectified field."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_pairs, 2))
    # A view of the last frame would keep the entire teacher trajectory alive
    # for the lifetime of a cached reflow field.
    y = sample_flow(model, z, teacher_steps, cfg_scale, uncond).final.copy()
    return ReflowField(z, y, bandwidth)


def sample_rectified(field_: ReflowField, x_init: Array, steps: int) -> SampleResult:
    """Plain Euler integration of the rectified field (NFE = steps)."""
    traj = _trajectory(x_init, steps)
    grid = np.linspace(0.0, 1.0, steps + 1)
    x = traj[0]
    for i in range(steps):
        t0, t1 = float(grid[i]), float(grid[i + 1])
        x = x + (t1 - t0) * field_.velocity(x, t0)
        traj[i + 1] = x
    return SampleResult(traj, grid, "rectified-flow", steps)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def _points(x: Array) -> Array:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected a nonempty array of finite 2D points")
    return x


def _squared_blocks(a: Array, b: Array):
    """Bound temporary pairwise distance storage to about 2 MiB per matrix."""
    block_size = max(1, 262144 // len(b))
    for start in range(0, len(a), block_size):
        rows = slice(start, start + block_size)
        d2 = (a[rows, None, 0] - b[None, :, 0]) ** 2
        d2 += (a[rows, None, 1] - b[None, :, 1]) ** 2
        yield rows, d2


def chamfer_distance(a: Array, b: Array) -> float:
    """Sum of both mean nearest-neighbour distances in the original coordinates."""
    a, b = _points(a), _points(b)
    a_min = np.empty(len(a))
    b_min = np.full(len(b), np.inf)
    for rows, d2 in _squared_blocks(a, b):
        a_min[rows] = d2.min(axis=1)
        np.minimum(b_min, d2.min(axis=0), out=b_min)
    return float(np.sqrt(a_min).mean() + np.sqrt(b_min).mean())


def sliced_wasserstein(a: Array, b: Array, n_proj: int = 64, seed: int = 0) -> float:
    """Average projected empirical W1, integrating both full quantile functions."""
    a, b = _points(a), _points(b)
    if n_proj < 1:
        raise ValueError("n_proj must be positive")
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, np.pi, n_proj)
    dirs = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    pa = np.sort(a @ dirs.T, axis=0)
    pb = np.sort(b @ dirs.T, axis=0)
    n, m = len(a), len(b)
    if n == m:
        return float(np.abs(pa - pb).mean())
    # Integer breakpoints in units of 1/(n*m) avoid rounding at shared boundaries.
    edges = np.union1d(np.arange(n + 1) * m, np.arange(m + 1) * n)
    left = edges[:-1]
    distances = np.abs(pa[left // m] - pb[left // n]).mean(axis=1)
    return float(np.dot(np.diff(edges), distances) / (n * m))


def straightness_ratio(traj: Array) -> float:
    """Mean path/displacement ratio for moving particles, 1 if none moved."""
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=-1).sum(axis=0)
    disp = np.linalg.norm(traj[-1] - traj[0], axis=-1)
    ok = disp > 1e-6
    return float(np.mean(seg[ok] / disp[ok])) if ok.any() else 1.0


def path_lengths(traj: Array) -> Array:
    """Cumulative path length per particle, shape (steps + 1, N)."""
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=-1)
    return np.concatenate([np.zeros((1, traj.shape[1])), np.cumsum(seg, axis=0)])


def distance_to_manifold(points: Array, reference: Array) -> Array:
    points, reference = _points(points), _points(reference)
    distances = np.empty(len(points))
    for rows, d2 in _squared_blocks(points, reference):
        distances[rows] = np.sqrt(d2.min(axis=1))
    return distances


def mode_coverage(points: Array, gmm: GMM, radius_mult: float = 4.0, min_frac: float = 0.25) -> float:
    """Fraction of modes with enough nearby samples, expressed as a percentage.

    A sample votes for its closest component only, within radius_mult standard
    deviations. Expected mode populations follow the mixture weights.
    """
    points = _points(points)
    counts = np.zeros(gmm.n_modes, dtype=int)
    for _, d2 in _squared_blocks(points, gmm.means):
        closest = d2.argmin(axis=1)
        near = d2[np.arange(len(d2)), closest] <= (radius_mult * gmm.std) ** 2
        counts += np.bincount(gmm.labels[closest[near]], minlength=gmm.n_modes)
    weights = np.bincount(gmm.labels, weights=gmm.weights, minlength=gmm.n_modes)
    threshold = np.maximum(1, min_frac * len(points) * weights / weights.sum())
    # Component weights can sum to a few ulps above an integer vote threshold.
    covered = (counts >= threshold) | np.isclose(counts, threshold, rtol=1e-12, atol=0)
    return float(100 * np.count_nonzero(covered) / gmm.n_modes)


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
