"""Tests for envelope advanced methods: Gamma_hat_sq, check_functions, SkewedGaussian, Exponential."""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from spotgp.envelope import (
    TrapezoidSymmetricEnvelope,
    TrapezoidAsymmetricEnvelope,
    SkewedGaussianEnvelope,
    ExponentialEnvelope,
    compute_R_Gamma_numerical,
    _skew_normal_envelope_func,
)


class TestTrapezoidSymmetricGammaHat:
    def test_gamma_hat_shape(self):
        env = TrapezoidSymmetricEnvelope(lspot=5.0, tau_spot=1.0)
        omega = jnp.linspace(0, 5, 50)
        Gh = env.Gamma_hat(omega)
        assert Gh.shape == (50,)

    def test_gamma_hat_zero_freq(self):
        env = TrapezoidSymmetricEnvelope(lspot=5.0, tau_spot=1.0)
        Gh0 = float(env.Gamma_hat(jnp.array([0.0]))[0])
        assert Gh0 > 0


class TestTrapezoidAsymmetricGammaHat:
    def test_gamma_hat_shape(self):
        env = TrapezoidAsymmetricEnvelope(lspot=5.0, tau_em=0.5, tau_dec=1.5)
        omega = jnp.linspace(0, 5, 50)
        Gh = env.Gamma_hat(omega)
        assert Gh.shape == (50,)


class TestSkewedGaussianEnvelopeAdvanced:
    def test_gamma_hat_sq(self):
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0)
        omega = jnp.linspace(0, 5, 50)
        Gh_sq = env.Gamma_hat_sq(omega)
        assert Gh_sq.shape == (50,)
        assert np.all(np.array(Gh_sq) >= 0)

    def test_R_Gamma_shape(self):
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0)
        lags = jnp.linspace(0, 20, 50)
        R = env.R_Gamma(lags)
        assert R.shape == (50,)

    def test_param_dict_has_no_lspot(self):
        """lspot does not enter Gamma or R_Gamma, so it is not a parameter
        (it used to be sampled as a flat extra dimension)."""
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0)
        assert tuple(env.param_dict) == ("sigma_sn", "n_sn")
        # still accepted, so models saved with an lspot attribute load
        old = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0, lspot=7.0)
        assert tuple(old.param_dict) == ("sigma_sn", "n_sn")

    def test_R_Gamma_decays(self):
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0)
        R0 = float(env.R_Gamma(jnp.array([0.0]))[0])
        R10 = float(env.R_Gamma(jnp.array([10.0]))[0])
        assert R0 > R10

    @pytest.mark.parametrize("sigma_sn, n_sn", [
        (2.0, -3.0), (5.0, -3.0), (2.0, 4.0), (3.5, 0.0), (1.0, 0.2),
        (4.0, 60.0)])
    def test_r_gamma_jax_follows_theta(self, sigma_sn, n_sn):
        """R_Gamma comes from theta, not from the instance's own values."""
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0)
        lags, want = compute_R_Gamma_numerical(
            _skew_normal_envelope_func(sigma_sn, n_sn), tau_ref=sigma_sn,
            n_grid=16384)
        got = env.r_gamma_jax(jnp.array([sigma_sn, n_sn, 0.0]), lags)
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-5 * want[0])
        at_theta = SkewedGaussianEnvelope(sigma_sn=sigma_sn, n_sn=n_sn)
        np.testing.assert_allclose(at_theta.R_Gamma(lags), got, rtol=1e-12)

    @pytest.mark.parametrize("n_sn", [-3.0, 0.0, 0.5, 8.0])
    def test_r_gamma_jax_gradients(self, n_sn):
        """First and second derivatives against central differences."""
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0)
        lags = jnp.linspace(0, 12, 25)
        f = lambda th: env.r_gamma_jax(th, lags)
        theta = jnp.array([2.5, n_sn, 0.0])
        jac, hess = jax.jacfwd(f), jax.jacfwd(jax.jacfwd(f))
        np.testing.assert_allclose(jax.jacrev(f)(theta), jac(theta), atol=1e-12)
        for i in range(2):
            e = jnp.zeros(3).at[i].set(1e-4)
            np.testing.assert_allclose(
                jac(theta)[:, i], (f(theta + e) - f(theta - e)) / 2e-4, atol=1e-6)
            np.testing.assert_allclose(
                hess(theta)[:, :, i], (jac(theta + e) - jac(theta - e)) / 2e-4,
                atol=1e-6)
        assert np.abs(jac(theta)[:, 0]).max() > 0.1

    def test_sign_of_skewness(self):
        """n_sn > 0 rises faster than it decays; n_sn < 0 is the reverse."""
        t = np.linspace(-10, 10, 4001)
        for n_sn in (4.0, -4.0):
            g = np.array(SkewedGaussianEnvelope(2.0, n_sn).Gamma(t))
            above = t[g > 0.1]
            rise = t[g.argmax()] - above[0]
            decay = above[-1] - t[g.argmax()]
            assert (decay > 2 * rise) if n_sn > 0 else (rise > 2 * decay)

    def test_gaussian_case(self):
        """n_sn=0 gives a Gaussian envelope."""
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=0.0)
        assert env.tau_spot == pytest.approx(2.0)
        g = float(env.Gamma(jnp.array(0.0)))
        assert g == pytest.approx(1.0)

    def test_kernel_support(self):
        env = SkewedGaussianEnvelope(sigma_sn=2.0, n_sn=-3.0)
        ks = env.kernel_support()
        assert ks > 0


class TestExponentialEnvelopeAdvanced:
    def test_Gamma_hat_sq(self):
        env = ExponentialEnvelope(tau_spot=2.0)
        omega = jnp.linspace(0, 5, 50)
        Gh_sq = env.Gamma_hat_sq(omega)
        assert Gh_sq.shape == (50,)
        assert np.all(np.array(Gh_sq) >= 0)

    def test_R_Gamma_shape(self):
        env = ExponentialEnvelope(tau_spot=2.0)
        lags = jnp.linspace(0, 20, 50)
        R = env.R_Gamma(lags)
        assert R.shape == (50,)

    def test_R_Gamma_zero_lag_max(self):
        env = ExponentialEnvelope(tau_spot=2.0)
        lags = jnp.linspace(0, 10, 100)
        R = np.array(env.R_Gamma(lags))
        assert R[0] >= np.max(R) - 1e-10

    def test_param_dict(self):
        env = ExponentialEnvelope(tau_spot=2.0)
        pd = env.param_dict
        assert "tau_spot" in pd
        assert pd["tau_spot"] == 2.0

    def test_kernel_support(self):
        env = ExponentialEnvelope(tau_spot=2.0)
        ks = env.kernel_support()
        assert ks > 0


class TestCheckFunctions:
    @pytest.fixture(autouse=True)
    def _disable_tex(self):
        """Disable LaTeX rendering so tests work without a TeX installation."""
        import matplotlib
        matplotlib.rcParams["text.usetex"] = False
        yield
        matplotlib.rcParams["text.usetex"] = False

    def test_trapezoid_symmetric(self):
        env = TrapezoidSymmetricEnvelope(lspot=5.0, tau_spot=1.0)
        result = env.check_functions(show=False)
        assert "R_Gamma" in result
        assert "Gamma_hat" in result
        # Max error should be reasonable for the closed-form
        assert result["R_Gamma"]["rmse"] < 0.1
        assert result["Gamma_hat"]["rmse"] < 0.1

    def test_trapezoid_asymmetric(self):
        env = TrapezoidAsymmetricEnvelope(lspot=5.0, tau_em=0.5, tau_dec=1.5)
        result = env.check_functions(show=False)
        assert "R_Gamma" in result
        assert "rmse" in result["R_Gamma"]

    def test_exponential(self):
        env = ExponentialEnvelope(tau_spot=2.0)
        result = env.check_functions(show=False)
        assert isinstance(result, dict)
