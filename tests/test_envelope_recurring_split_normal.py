"""Tests for RecurringSplitNormalEnvelope: split-normal generations of one spot
re-emerging at the same longitude."""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from spotgp.envelope import (
    RecurringSplitNormalEnvelope,
    SplitNormalPlateauEnvelope,
    _split_normal_R_Gamma,
)

# (sigma_em, tau_plat, sigma_dec, t_rec, a_rec, n_gen): separated generations,
# overlapping ones, decaying amplitudes, a short plateau, three and four
# generations, equal amplitudes
CASES = [(2.0, 10.0, 5.0, 40.0, 1.0, 2), (2.0, 10.0, 5.0, 15.0, 1.0, 2),
         (3.0, 20.0, 3.0, 60.0, 0.6, 2), (4.0, 0.0, 6.0, 25.0, 0.8, 3),
         (1.0, 30.0, 8.0, 70.0, 0.5, 4), (2.0, 5.0, 2.0, 20.0, 1.0, 3)]


def gamma_direct(t, se, tp, sd, tr, a, n):
    """The definition: generation k has its plateau on [k tr, k tr + tp]."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    for k in range(n):
        u = t - k * tr
        out += a**k * np.where(u < 0, np.exp(-u**2 / (2 * se**2)),
                               np.where(u <= tp, 1.0, np.exp(-(u - tp)**2 / (2 * sd**2))))
    return out


def grid(se, tp, sd, tr, a, n, dt=5e-3):
    t = np.arange(-10 * se, (n - 1) * tr + tp + 10 * sd, dt)
    return t, gamma_direct(t, se, tp, sd, tr, a, n), dt


class TestShape:
    @pytest.mark.parametrize("case", CASES)
    def test_gamma_is_the_train(self, case):
        env = RecurringSplitNormalEnvelope(*case)
        t, g, _ = grid(*case, dt=0.05)
        # Gamma centres the train on t = 0
        shift = 0.5 * ((case[5] - 1) * case[3] + case[1])
        np.testing.assert_allclose(env.Gamma(t - shift), g, rtol=1e-12, atol=1e-14)

    def test_invalid(self):
        for bad in [(0.0, 1.0, 1.0, 10.0), (1.0, -1.0, 1.0, 10.0), (1.0, 1.0, 1.0, 0.0),
                    (1.0, 1.0, 1.0, 10.0, 1.5), (1.0, 1.0, 1.0, 10.0, -0.1),
                    (1.0, 1.0, 1.0, 10.0, 1.0, 1)]:
            with pytest.raises(ValueError):
                RecurringSplitNormalEnvelope(*bad)


class TestRGamma:
    @pytest.mark.parametrize("case", CASES)
    def test_matches_numerical_autocorrelation(self, case):
        t, g, dt = grid(*case)
        n = len(t)
        f = np.fft.rfft(g, 2 * n)
        R_num = np.fft.irfft(np.abs(f)**2, 2 * n)[:n] * dt
        lags = np.arange(n) * dt
        R = np.asarray(RecurringSplitNormalEnvelope(*case).R_Gamma(lags))
        np.testing.assert_allclose(R, R_num, rtol=0, atol=2e-4 * R_num[0])

    def test_one_generation_limits(self):
        lags = jnp.linspace(0, 120, 241)
        single = _split_normal_R_Gamma(lags, 2.0, 10.0, 5.0)
        # a_rec = 0: later generations vanish
        R0 = RecurringSplitNormalEnvelope(2.0, 10.0, 5.0, 40.0, 0.0, 3).R_Gamma(lags)
        np.testing.assert_allclose(R0, single, rtol=1e-14)
        # two separated equal generations: 2 R(lag) + R(lag - t_rec) + R(lag + t_rec)
        R2 = RecurringSplitNormalEnvelope(2.0, 10.0, 5.0, 40.0, 1.0, 2).R_Gamma(lags)
        want = (2 * single + _split_normal_R_Gamma(lags - 40.0, 2.0, 10.0, 5.0)
                + _split_normal_R_Gamma(lags + 40.0, 2.0, 10.0, 5.0))
        np.testing.assert_allclose(R2, want, rtol=1e-13)

    def test_recurrence_bump(self):
        env = RecurringSplitNormalEnvelope(2.0, 10.0, 5.0, 60.0, 0.7, 3)
        lags = np.linspace(0, 160, 3201)
        R = np.asarray(env.R_Gamma(lags))
        # local maxima of R at 0, t_rec and 2 t_rec, in falling height
        near = [R[np.abs(lags - c) < 8].max() for c in (0.0, 60.0, 120.0)]
        assert near[0] > near[1] > near[2] > 0
        assert R[np.argmin(np.abs(lags - 30.0))] < 1e-3 * near[1]

    def test_decays_within_support(self):
        for case in CASES:
            env = RecurringSplitNormalEnvelope(*case)
            assert float(env.R_Gamma(env.kernel_support())) < 1e-3 * float(env.R_Gamma(0.0))
        env = RecurringSplitNormalEnvelope(*CASES[0])
        bound = env.support_from_bounds(lambda k, f: 2 * f)
        assert bound == pytest.approx(2 * env.kernel_support())


class TestGammaHat:
    @pytest.mark.parametrize("case", CASES)
    def test_power_matches_direct_transform(self, case):
        t, g, dt = grid(*case, dt=2e-2)
        w = np.linspace(0.0, 1.5, 31)
        ft = np.array([np.sum(g * np.exp(-1j * wi * t)) * dt for wi in w])
        env = RecurringSplitNormalEnvelope(*case)
        np.testing.assert_allclose(env.Gamma_hat_sq(w), np.abs(ft)**2,
                                   rtol=0, atol=2e-4 * np.abs(ft[0])**2)
        np.testing.assert_allclose(env.Gamma_hat(w)**2, env.Gamma_hat_sq(w), rtol=1e-12)


class TestJax:
    def test_r_gamma_jax_follows_theta(self):
        lags = jnp.linspace(0, 200, 201)
        for n in (2, 3):
            env = RecurringSplitNormalEnvelope(2.0, 10.0, 5.0, 40.0, 1.0, n)
            for case in [c for c in CASES if c[5] == n]:
                np.testing.assert_array_equal(
                    env.r_gamma_jax(jnp.array(case[:5]), lags),
                    RecurringSplitNormalEnvelope(*case).R_Gamma(lags))

    @pytest.mark.parametrize("theta", [(2.0, 10.0, 5.0, 40.0, 1.0),
                                       (3.0, 10.0, 3.0, 30.0, 0.5),
                                       (2.0, 1.0, 5.0, 20.0, 0.9)])
    def test_gradients(self, theta):
        env = RecurringSplitNormalEnvelope(*theta, n_gen=3)
        lags = jnp.array([0.0, 1.0, theta[1], theta[3] - 3.0, theta[3], theta[3] + 4.0,
                          2 * theta[3] + 1.0])
        f = lambda th: env.r_gamma_jax(th, lags)
        th = jnp.array(theta)
        J = np.asarray(jax.jacrev(f)(th))
        assert np.all(np.isfinite(J)) and np.all(np.abs(J).max(0) > 0.01)
        for k in range(5):
            e = jnp.zeros(5).at[k].set(1e-5)
            np.testing.assert_allclose(J[:, k], (f(th + e) - f(th - e)) / 2e-5,
                                       atol=2e-5 * float(np.abs(J[:, k]).max() + 1))


class TestIntegration:
    def model(self, env):
        from spotgp.spot_model import SpotEvolutionModel, VisibilityFunction
        vis = VisibilityFunction(peq=10.0, kappa=0.2, inc=np.pi / 4)
        return SpotEvolutionModel(envelope=env, visibility=vis, sigma_k=0.01)

    def test_analytic_kernel(self):
        from spotgp.analytic_kernel import AnalyticKernel
        env = RecurringSplitNormalEnvelope(1.0, 5.0, 2.0, 20.0, 0.8, 3)
        ak = AnalyticKernel(self.model(env))
        assert ak.envelope_type == "recurring_split_normal" and ak.asymmetric
        lags = jnp.linspace(0, 60, 121)
        K = np.asarray(ak.kernel(lags))
        assert np.all(np.isfinite(K))
        _, power = ak.compute_psd(jnp.linspace(0.01, 5, 30))
        assert np.all(np.asarray(power) >= 0)

    def test_gp_solver_fit_and_round_trip(self, synthetic_data, tmp_path):
        from spotgp import load_gp, save_gp
        from spotgp.gp_solver import GPSolver
        x, y, yerr = synthetic_data
        env = RecurringSplitNormalEnvelope(1.0, 5.0, 2.0, 12.0, 0.8, 3)
        gp = GPSolver(x, y, yerr, self.model(env), matrix_solver="cholesky_full")
        keys = ("sigma_em", "tau_plat", "sigma_dec", "t_rec", "a_rec")
        assert set(keys) <= set(gp.param_keys)
        grad = np.asarray(jax.grad(gp.log_likelihood_fn)(jnp.asarray(gp.theta0)))
        assert np.all(np.isfinite(grad))
        for k in keys:
            assert grad[gp.param_keys.index(k)] != 0
        path = str(tmp_path / "recurring_split_normal.h5")
        save_gp(path, gp)
        gp2 = load_gp(path)
        env2 = gp2.spot_model.envelope
        assert isinstance(env2, RecurringSplitNormalEnvelope)
        assert env2.param_dict == env.param_dict and env2.n_gen == 3
        assert float(gp2.log_likelihood()) == pytest.approx(
            float(gp.log_likelihood()), rel=1e-12)
