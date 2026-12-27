"""Independent analytic checks of posterior probabilities and sampled fields."""

from dataclasses import replace

import numpy as np
import pytest

import diffuselab.diffusion as core
from diffuselab import GMM, MixtureModel, fit_reflow, get_distribution, sample_flow, sample_vp


def narrow():
    return GMM(
        np.array([[0.0, 0.0], [4e-4, 0.0]]), 1e-4,
        np.array([0.6, 0.4]), np.array([0, 1]),
    )


def test_narrow_data_limit_has_the_unmodified_target_density():
    m = MixtureModel(narrow())
    x = np.array([[1e-4, 1e-4]])
    # The squared Mahalanobis distances are 2 and 10.
    likelihood = np.exp([-1.0, -5.0]) * [0.6, 0.4]
    weights = likelihood / likelihood.sum()
    expected_score = (weights @ m.gmm.means - x) / 1e-8
    for probs, _, var in (m.fm_posterior(x, 1), m.vp_posterior(x, 0)):
        assert var == pytest.approx(1e-8, rel=1e-14)
        np.testing.assert_allclose(probs[0], weights, rtol=1e-14)
    np.testing.assert_allclose(m.fm_score(x, 1), expected_score, rtol=1e-14)
    np.testing.assert_allclose(m.vp_score(x, 0), expected_score, rtol=1e-14)
    np.testing.assert_array_equal(m.fm_velocity(x, 1), x)


def test_vp_resolves_small_noise_and_drift_at_the_component_mean():
    m = MixtureModel(replace(narrow(), std=1e-10), (1,))
    x = m.gmm.means[[1]]
    s = 1e-17
    rate = np.pi / (2 * 1.008)
    a_prime = -rate * np.tan(0.008 * rate)
    _, _, var = m.vp_posterior(x, s)
    # At this precision a first-order Taylor expansion suffices.
    np.testing.assert_allclose(var, 1e-20 - 2 * a_prime * s, rtol=1e-14)
    np.testing.assert_allclose(m.vp_velocity(x, 0), a_prime * x, rtol=1e-14)


def test_distant_tie_preserves_prior_mass_and_ignores_disabled_component():
    g = GMM(np.array([[-1., 0], [1., 0], [0., 0]]), 1e-10,
            np.array([.7, .3, 0]), np.array([0, 1, 2]))
    m = MixtureModel(g)
    x = np.array([[0.0, 0.0]])
    np.testing.assert_allclose(m.fm_posterior(x, 1)[0][0], g.weights)
    np.testing.assert_allclose(m.vp_posterior(x, 0)[0][0], g.weights)
    with pytest.raises(ValueError, match="positive mass"):
        MixtureModel(g, (2,)).vp_score(x, 0.5)


@pytest.mark.parametrize("t", [0.0, 0.3, 0.98, 1.0])
def test_block_fields_match_direct_conditional_gaussians(monkeypatch, t):
    g = get_distribution("two-moons")
    m = MixtureModel(g, (1,))
    x = np.random.default_rng(77).normal(size=(21, 2))
    mu = g.means[g.labels == 1]
    # Exercise several partial blocks without a large fixture.
    real_blocks = core._squared_blocks

    def chunks(a, b):
        for i in range(0, len(a), 4):
            for _, d2 in real_blocks(a[i:i + 4], b):
                yield slice(i, i + 4), d2

    monkeypatch.setattr(core, "_squared_blocks", chunks)
    var = (1 - t) ** 2 + (t * g.std) ** 2
    dev = x[:, None] - t * mu
    logp = -(dev**2).sum(axis=2) / (2 * var)
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    v0 = (1 - t) / var * dev
    v1 = mu + t * g.std**2 / var * dev
    np.testing.assert_allclose(m.fm_posterior(x, t)[0], p, atol=1e-13)
    np.testing.assert_allclose(m.fm_velocity(x, t), (p[..., None] * (v1 - v0)).sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(m.fm_score(x, t), (p[..., None] * (-dev / var)).sum(axis=1), atol=1e-12)


def test_teacher_cache_keeps_only_endpoint_values():
    m = MixtureModel(get_distribution("checkerboard"))
    field = fit_reflow(m, n_pairs=80, teacher_steps=12)
    assert field.y.flags.owndata
    np.testing.assert_array_equal(field.y, sample_flow(m, field.z, 12).final)


@pytest.mark.parametrize("std", [np.inf, np.nan, -0.1, 0])
def test_invalid_component_width(std):
    m = MixtureModel(replace(narrow(), std=std))
    for f in (m.vp_velocity, m.vp_score, m.fm_velocity, m.fm_score):
        with pytest.raises(ValueError, match="standard deviation"):
            f([[0, 0]], 0.3)


@pytest.mark.parametrize("t", [np.inf, np.nan, -0.01, 1.01])
def test_fields_reject_invalid_times(t):
    m = MixtureModel(narrow())
    for f in (m.vp_velocity, m.vp_score, m.fm_velocity, m.fm_score):
        with pytest.raises(ValueError, match="time"):
            f([[0, 0]], t)


def test_invalid_integration_parameters():
    m = MixtureModel(narrow())
    with pytest.raises(ValueError, match="steps"):
        sample_vp(m, [[1., 2.]], 0, True)
    with pytest.raises(ValueError, match="cfg_scale"):
        sample_flow(m, [[1., 2.]], 9, cfg_scale=np.inf)
    with pytest.raises(ValueError, match="bandwidth"):
        fit_reflow(m, n_pairs=2, teacher_steps=1, bandwidth=0)
