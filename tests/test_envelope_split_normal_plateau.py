"""Tests for SplitNormalPlateauEnvelope: Gaussian rise, plateau, Gaussian decay."""

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.special import dawsn

from spotgp.envelope import (
    SkewedGaussianEnvelope,
    SplitNormalPlateauEnvelope,
    _dawson,
    _split_normal_R_Gamma,
)

# (sigma_em, tau_plat, sigma_dec): asymmetric both ways, equal widths, no
# plateau, a plateau shorter than the widths, a long plateau, a sharp rise
CASES = [(2.0, 10.0, 5.0), (5.0, 10.0, 2.0), (3.0, 10.0, 3.0), (2.0, 0.0, 5.0),
         (4.0, 2.0, 4.0), (1.0, 30.0, 8.0), (0.05, 4.0, 6.0)]


def gamma_direct(t, se, tp, sd):
    """The definition, with the plateau on [0, tp]."""
    t = np.asarray(t, dtype=float)
    return np.where(t < 0, np.exp(-t**2 / (2 * se**2)),
                    np.where(t <= tp, 1.0, np.exp(-(t - tp)**2 / (2 * sd**2))))


def grid(se, tp, sd, dt=2e-3):
    t = np.arange(-10 * se, tp + 10 * sd, dt)
    return t, gamma_direct(t, se, tp, sd), dt


def test_dawson():
    x = np.concatenate([np.linspace(-30, 30, 3001), [0.0, 1e-9, 1e3]])
    np.testing.assert_allclose(_dawson(x), dawsn(x), rtol=1e-13, atol=1e-15)


class TestShape:
    @pytest.mark.parametrize("case", CASES)
    def test_gamma(self, case):
        t = np.linspace(-40, 60, 1001)
        np.testing.assert_allclose(
            SplitNormalPlateauEnvelope(*case).Gamma(t - case[1] / 2),
            gamma_direct(t, *case), rtol=1e-12, atol=1e-300)

    def test_invalid_parameters(self):
        for bad in ((0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 0.0)):
            with pytest.raises(ValueError):
                SplitNormalPlateauEnvelope(*bad)


class TestRGamma:
    @pytest.mark.parametrize("case", CASES)
    def test_matches_numerical_autocorrelation(self, case):
        t, g, dt = grid(*case)
        n = 2 * len(t)
        R_num = np.fft.irfft(np.abs(np.fft.rfft(g, n))**2, n)[:len(t)] * dt
        R = np.asarray(SplitNormalPlateauEnvelope(*case).R_Gamma(np.arange(len(t)) * dt))
        np.testing.assert_allclose(R, R_num, rtol=0, atol=1e-6 * R[0])

    def test_zero_lag(self):
        for se, tp, sd in CASES:
            assert float(_split_normal_R_Gamma(0.0, se, tp, sd)) == pytest.approx(
                tp + np.sqrt(np.pi) / 2 * (se + sd), rel=1e-14)

    def test_symmetric_in_rise_and_decay(self):
        lags = jnp.linspace(0, 60, 301)
        np.testing.assert_allclose(_split_normal_R_Gamma(lags, 2.0, 10.0, 5.0),
                                   _split_normal_R_Gamma(lags, 5.0, 10.0, 2.0),
                                   rtol=1e-12, atol=1e-14)

    def test_gaussian_limit(self):
        """Equal widths and no plateau: a Gaussian, the skew-normal's n = 0."""
        lags = jnp.linspace(0, 20, 101)
        R = np.asarray(SplitNormalPlateauEnvelope(3.0, 0.0, 3.0).R_Gamma(lags))
        want = SkewedGaussianEnvelope(sigma_sn=3.0, n_sn=0.0).R_Gamma(lags)
        np.testing.assert_allclose(R, want, atol=1e-13 * R[0])

    def test_decays_within_support(self):
        for case in CASES:
            env = SplitNormalPlateauEnvelope(*case)
            assert float(env.R_Gamma(env.kernel_support())) < 1e-3 * float(env.R_Gamma(0.0))
        bound = env.support_from_bounds(lambda k, f: 2 * f)
        assert bound == pytest.approx(2 * env.kernel_support())


class TestGammaHat:
    @pytest.mark.parametrize("case", CASES)
    def test_power_matches_direct_transform(self, case):
        t, g, dt = grid(*case)
        w = np.linspace(0.0, 6.0, 25)
        ft = np.array([np.sum(g * np.exp(-1j * wi * t)) * dt for wi in w])
        env = SplitNormalPlateauEnvelope(*case)
        np.testing.assert_allclose(env.Gamma_hat_sq(w), np.abs(ft)**2,
                                   rtol=0, atol=1e-6 * np.abs(ft[0])**2)
        np.testing.assert_allclose(env.Gamma_hat(w)**2, env.Gamma_hat_sq(w), rtol=1e-12)


class TestJax:
    def test_r_gamma_jax_follows_theta(self):
        env = SplitNormalPlateauEnvelope(2.0, 10.0, 5.0)
        lags = jnp.linspace(0, 60, 121)
        for case in CASES:
            np.testing.assert_array_equal(
                env.r_gamma_jax(jnp.array(case), lags),
                SplitNormalPlateauEnvelope(*case).R_Gamma(lags))

    @pytest.mark.parametrize("theta", [(2.0, 10.0, 5.0), (3.0, 10.0, 3.0), (2.0, 1.0, 5.0)])
    def test_gradients(self, theta):
        env = SplitNormalPlateauEnvelope(*theta)
        # includes zero lag and the end of the plateau
        lags = jnp.array([0.0, 1.0, theta[1], theta[1] + 2.0, 30.0])
        f = lambda th: env.r_gamma_jax(th, lags)
        th = jnp.array(theta)
        J = np.asarray(jax.jacrev(f)(th))
        assert np.all(np.isfinite(J)) and np.all(np.abs(J).max(0) > 0.1)
        for k in range(3):
            e = jnp.zeros(3).at[k].set(1e-5)
            np.testing.assert_allclose(J[:, k], (f(th + e) - f(th - e)) / 2e-5, atol=2e-5)


class TestIntegration:
    def model(self, env):
        from spotgp.spot_model import SpotEvolutionModel, VisibilityFunction
        vis = VisibilityFunction(peq=10.0, kappa=0.2, inc=np.pi / 4)
        return SpotEvolutionModel(envelope=env, visibility=vis, sigma_k=0.01)

    def test_analytic_kernel(self):
        from spotgp.analytic_kernel import AnalyticKernel
        ak = AnalyticKernel(self.model(SplitNormalPlateauEnvelope(1.0, 5.0, 2.0)))
        assert ak.envelope_type == "split_normal_plateau" and ak.asymmetric
        _, power = ak.compute_psd(jnp.linspace(0.01, 5, 30))
        assert np.all(np.asarray(power) >= 0)

    def test_gp_solver_fit_and_round_trip(self, synthetic_data, tmp_path):
        from spotgp import load_gp, save_gp
        from spotgp.gp_solver import GPSolver
        x, y, yerr = synthetic_data
        env = SplitNormalPlateauEnvelope(1.0, 5.0, 2.0)
        gp = GPSolver(x, y, yerr, self.model(env), matrix_solver="cholesky_full")
        assert {"sigma_em", "tau_plat", "sigma_dec"} <= set(gp.param_keys)
        grad = np.asarray(jax.grad(gp.log_likelihood_fn)(jnp.asarray(gp.theta0)))
        assert np.all(np.isfinite(grad))
        for k in ("sigma_em", "tau_plat", "sigma_dec"):
            assert grad[gp.param_keys.index(k)] != 0
        path = str(tmp_path / "split_normal.h5")
        save_gp(path, gp)
        gp2 = load_gp(path)
        assert isinstance(gp2.spot_model.envelope, SplitNormalPlateauEnvelope)
        assert gp2.spot_model.envelope.param_dict == env.param_dict
        assert float(gp2.log_likelihood()) == pytest.approx(
            float(gp.log_likelihood()), rel=1e-12)
