"""
envelope.py — Spot envelope function hierarchy.

Defines the abstract base class EnvelopeFunction and five concrete
implementations: TrapezoidSymmetricEnvelope, TrapezoidAsymmetricEnvelope,
SkewedGaussianEnvelope, ExponentialEnvelope, and ExponentialAsymmetricEnvelope.

To define a custom envelope, subclass EnvelopeFunction and implement:
  - tau_spot  (property)  : characteristic timescale [days]   [REQUIRED]
  - Gamma(t)         : normalized envelope, peak = 1      [REQUIRED]
  - param_dict       : {name: value} of free parameters  [optional, needed for GPSolver]
  - lspot (property) : plateau duration [days]            [optional, default 0]
  - R_Gamma(lag)     : autocorrelation                    [optional, default: FFT]
  - Gamma_hat(omega) : ``|FT[Gamma]|(omega)``                 [optional, default: FFT]
  - kernel_support() : upper lag support                  [optional, default: lspot+6*tau_spot]
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from abc import ABC, abstractmethod
from functools import partial

from .distributions import as_distribution, is_distributed

__all__ = [
    "EnvelopeFunction",
    "TrapezoidSymmetricEnvelope",
    "TrapezoidAsymmetricEnvelope",
    "SkewedGaussianEnvelope",
    "ExponentialEnvelope",
    "ExponentialAsymmetricEnvelope",
    "ExponentialPlateauEnvelope",
    "SplitNormalPlateauEnvelope",
    "LogisticPlateauEnvelope",
    "ModulatedGammaEnvelope",
    # low-level helpers (re-exported for backward compat with analytic_kernel)
    "compute_R_Gamma_numerical",
    "_Gamma_hat",
    "_R_Gamma_symmetric",
    "_R_Gamma_symmetric_numerical",
    "_R_Gamma_asymmetric",
    "_skew_normal_envelope_func",
    "_compute_Gamma_hat_sq_numerical",
]


# ── Low-level JAX helpers ───────────────────────────────────────────────────

@jax.jit
def _Gamma_hat(omega, ell, tau_spot):
    """
    Fourier transform of the normalized squared envelope Gamma(t).

    Uses safe_w = max(``|omega|``, eps) to avoid 1/w^3 singularity at omega=0.
    """
    omega = jnp.asarray(omega, dtype=float)
    safe_w = jnp.where(jnp.abs(omega) > 1e-14, omega, 1.0)

    nz_result = (4 / (tau_spot**2 * safe_w**3) *
                 (tau_spot * safe_w * jnp.cos(safe_w * ell / 2)
                  + jnp.sin(safe_w * ell / 2)
                  - jnp.sin(safe_w * ell / 2 + safe_w * tau_spot)))

    zero_result = ell + 2 * tau_spot / 3
    return jnp.where(jnp.abs(omega) > 1e-14, nz_result, zero_result)


@jax.jit
def _R_Gamma_symmetric_core(lag, ell, tau_s):
    """
    Closed-form autocorrelation of the symmetric trapezoidal envelope.

    Piecewise degree-5 polynomial on [0, ell + 2*tau_s], zero beyond,
    valid for any ell >= 0, tau_s > 0.

    The breakpoints are the lags tau_s, ell, ell + tau_s and ell + 2*tau_s.
    For ell >= tau_s they come in that order; for ell < tau_s the first
    two swap.  Both orderings reduce to one expression:

        t <= ell + tau_s:          (R1 if t <= tau_s else R2) + P(s)
        ell + tau_s < t <= ell + 2*tau_s:  R4

    with ``s = max(t - ell, 0)`` and ``P(s) = s**3 (s**2 - 10 tau_s s
    + 20 tau_s**2) / (30 tau_s**4)``.  ``P`` vanishes with its first two
    derivatives at ``s = 0``, so the kernel is C2 in ``t`` and smooth in
    ``ell`` through ``ell = tau_s``.  For ell >= tau_s, ``R2 + P`` is the
    former piece R3 on ``ell < t <= ell + tau_s``.
    """
    t = jnp.abs(jnp.asarray(lag, dtype=float).ravel())

    R1 = (ell + 2*tau_s/5
           - 4*t**2 / (3*tau_s)
           + 2*t**3 / (3*tau_s**2)
           - t**5 / (15*tau_s**4))

    R2 = 2*tau_s/3 - (t - ell)

    # Correction once the lag passes the plateau, written in s = t - ell.
    # Expanded in t its coefficients grow like ell**5 / tau_s**4 and cancel
    # to an O(tau_s) result: at ell=205, tau_s=0.33 float64 left ~5e-3 of
    # noise (a jump between samples that broke finite-difference
    # gradients), at ell=1000, tau_s=0.1 an error of ~1e3.  In s the
    # coefficients are O(1) and ell drops out; wherever P is used,
    # 0 <= s <= tau_s.
    s = jnp.maximum(t - ell, 0.0)
    P = s**3 * (s**2 - 10*tau_s*s + 20*tau_s**2) / (30*tau_s**4)

    R4 = (ell + 2*tau_s - t)**5 / (30*tau_s**4)

    return jnp.where(t <= ell + tau_s, jnp.where(t <= tau_s, R1, R2) + P,
           jnp.where(t <= ell + 2*tau_s, R4,
                     0.0))


@jax.jit
def _R_Gamma_asymmetric_core(lag, ell, te, td):
    """
    Closed-form autocorrelation of the asymmetric trapezoidal envelope.

    Assumes te <= td (enforced by caller via min/max swap).
    Six intervals on [0, ell + te + td], zero beyond.
    Only valid for ell >= td > 0; the public ``_R_Gamma_asymmetric``
    wrapper enforces this for concrete arguments.
    """
    t = jnp.abs(jnp.asarray(lag, dtype=float).ravel())

    td2 = td**2
    te2 = te**2
    td2te2 = td2 * te2

    R1 = (ell + (te + td) / 5
          - 2 * (1/te + 1/td) / 3 * t**2
          + (1/te2 + 1/td2) / 3 * t**3
          - (1/te**4 + 1/td**4) / 30 * t**5)

    R2 = (ell + te/3 + td/5
          - t / 2
          - 2 * t**2 / (3 * td)
          + t**3 / (3 * td2)
          - t**5 / (30 * td**4))

    R3 = ell + (te + td) / 3 - t

    # R4 (ell < t <= ell + te) and R5 (ell + te < t <= ell + td) in
    # s = t - ell.  Expanded in t their coefficients grow like ell**5 and
    # ell**3 and cancel to an O(td) result (R4 float64 error ~2e-4 at
    # ell=205, ~40 at ell=1000); in s ell drops out.  Exactly equal to the
    # expanded forms and C1-continuous with R3, each other, and R6.
    s = t - ell
    R4 = ((td + te) / 3
          - s
          + 2 * s**3 / (3 * td * te)
          - (td + te) * s**4 / (6 * td2te2)
          + s**5 / (30 * td2te2))

    R5 = ((10*td**3 + 10*td2*te + 5*td*te2 + te**3) / (30 * td2)
          - (6*td2 + 4*td*te + te2) * s / (6 * td2)
          + (3*td + te) * s**2 / (3 * td2)
          - s**3 / (3 * td2))

    D = ell + te + td - t
    R6 = D**5 / (30 * td2te2)

    return jnp.where(t <= te, R1,
           jnp.where(t <= td, R2,
           jnp.where(t <= ell, R3,
           jnp.where(t <= ell + te, R4,
           jnp.where(t <= ell + td, R5,
           jnp.where(t <= ell + te + td, R6,
                     0.0))))))


def _check_trapezoid_acf_domain(kind, ell, require_plateau=True, **taus):
    """
    Validate the parameter domain of the closed-form trapezoid ACFs.

    The piecewise polynomial in ``_R_Gamma_asymmetric_core`` is derived
    assuming the plateau is at least as long as the longer ramp,
    ``lspot >= max(tau_em, tau_dec)``.  Outside that regime it is wrong:
    R_Gamma goes negative and the resulting covariance matrix is not
    positive semi-definite.  The symmetric closed form
    (``_R_Gamma_symmetric_core``) has no such restriction.

    The check runs only when the arguments are concrete numbers.  Inside
    ``jax.jit`` / ``vmap`` the values are tracers, so the check is skipped
    silently (a Python exception cannot depend on traced values); guard
    the sampler bounds instead when fitting these parameters.

    With ``require_plateau=False`` only finiteness, ``lspot >= 0`` and
    positive timescales are checked (used by both symmetric paths, closed
    form and FFT, which have no ``lspot >= tau`` restriction).
    """
    try:
        ell_c = float(ell)
        taus_c = {name: float(t) for name, t in taus.items()}
    except (TypeError, jax.errors.ConcretizationTypeError):
        return  # traced argument: cannot validate at trace time

    if not np.isfinite(ell_c) or not all(np.isfinite(t) for t in taus_c.values()):
        raise ValueError(
            f"{kind} trapezoid R_Gamma: parameters must be finite, got "
            f"lspot={ell_c!r}, " + ", ".join(f"{k}={v!r}" for k, v in taus_c.items())
        )
    for name, t in taus_c.items():
        if t <= 0:
            raise ValueError(
                f"{kind} trapezoid R_Gamma: {name}={t:g} must be positive."
            )
    if ell_c < 0:
        raise ValueError(
            f"{kind} trapezoid R_Gamma: lspot={ell_c:g} must be non-negative."
        )
    tau_max = max(taus_c.values())
    if require_plateau and ell_c < tau_max:
        which = max(taus_c, key=taus_c.get)
        raise ValueError(
            f"{kind} trapezoid R_Gamma: closed form is invalid for "
            f"lspot={ell_c:g} < {which}={tau_max:g}. The piecewise polynomial "
            f"is derived assuming lspot >= {which}; outside that range it "
            f"returns incorrect (even negative) values, producing a "
            f"non-positive-definite kernel. Increase lspot, or use an "
            f"envelope without this restriction (e.g. "
            f"TrapezoidSymmetricEnvelope, ExponentialEnvelope, or "
            f"compute_R_Gamma_numerical)."
        )


def _R_Gamma_symmetric(lag, ell, tau_s):
    """
    Closed-form ACF of the symmetric trapezoidal envelope (validated).

    Valid for any ``lspot >= 0``, ``tau_spot > 0``.  Raises ValueError
    when called with concrete parameters that are non-finite, a negative
    ``lspot`` or a non-positive ``tau_spot``; traced arguments (inside
    ``jax.jit``) skip the check.
    """
    _check_trapezoid_acf_domain("symmetric", ell, require_plateau=False,
                                tau_spot=tau_s)
    return _R_Gamma_symmetric_core(lag, ell, tau_s)


def _R_Gamma_asymmetric(lag, ell, te, td):
    """
    Closed-form ACF of the asymmetric trapezoidal envelope (validated).

    Raises ValueError when called with concrete parameters outside the
    validity range ``lspot >= max(tau_em, tau_dec) > 0``; traced arguments
    (inside ``jax.jit``) skip the check and evaluate the closed form.
    """
    _check_trapezoid_acf_domain("asymmetric", ell, tau_em=te, tau_dec=td)
    return _R_Gamma_asymmetric_core(lag, ell, te, td)


def _trapezoid_gamma_lin(t, ell, tau_s):
    """
    Symmetric trapezoid in the spot *radius*: a plateau of duration ``ell``
    with linear ramps of duration ``tau_s`` on either side (peak 1).
    JAX-traceable in ``ell`` and ``tau_s``.

    ``TrapezoidSymmetricEnvelope.Gamma`` returns this profile; its square
    is the envelope that ``_R_Gamma_symmetric_core`` autocorrelates and
    ``_Gamma_hat`` transforms.
    """
    t = jnp.abs(jnp.asarray(t, dtype=float))
    half = ell / 2.0
    return jnp.where(
        t <= half, 1.0,
        jnp.where(t < half + tau_s, (half + tau_s - t) / tau_s, 0.0))


@partial(jax.jit, static_argnames=("n_grid",))
def _R_Gamma_symmetric_numerical(lag, ell, tau_s, n_grid=4096):
    """
    FFT autocorrelation of the squared symmetric trapezoid, valid for any
    ``ell >= 0`` and ``tau_s > 0`` (JAX-traceable in both).

    Evaluates ``R_Gamma(lag) = int Gamma(t)^2 Gamma(t + lag)^2 dt`` by
    sampling ``_trapezoid_gamma_lin ** 2`` on ``n_grid`` points spanning
    its support ``[-(ell/2 + tau_s), ell/2 + tau_s]`` (so the resolution
    adapts to the parameters), zero-padding, and applying the
    Wiener--Khinchin theorem; the grid values are linearly interpolated
    to ``lag`` and the result is exactly zero beyond ``ell + 2 tau_s``.

    The rectangle sum is second-order accurate: with the default
    ``n_grid = 4096`` the result agrees with ``_R_Gamma_symmetric_core``
    to ~1e-6 of ``R(0)`` for ``ell >= tau_s`` (6e-6 at
    ``ell / tau_s = 300``), and with a brute-force autocorrelation to
    ~3e-7 of ``R(0)`` for ``ell < tau_s``.  The closed form is exact for
    all ``ell``, ``tau_s``, so this path is now mainly a cross-check.

    Gradients flow through the grid, the FFT and the interpolation, so
    the function can be used inside ``jax.jit`` / ``jax.grad`` with
    traced ``ell`` and ``tau_s`` (it costs roughly twice the closed form
    per kernel evaluation).  Because the interpolation grid moves with
    the parameters the result is only C0 in ``ell`` and ``tau_s`` (kinks
    of relative size ~ (dt / tau_s)^2), so prefer the closed form.
    """
    lag = jnp.abs(jnp.asarray(lag, dtype=float).ravel())
    half_support = ell / 2.0 + tau_s            # Gamma == 0 for |t| >= this
    t = jnp.linspace(-half_support, half_support, n_grid)
    dt = t[1] - t[0]
    g_sq = _trapezoid_gamma_lin(t, ell, tau_s) ** 2
    G = jnp.fft.rfft(g_sq, n=2 * n_grid)
    # |G|^2 written without jnp.abs so the gradient is defined where G == 0.
    R_grid = jnp.fft.irfft(G.real ** 2 + G.imag ** 2,
                           n=2 * n_grid)[:n_grid] * dt
    lag_grid = jnp.arange(n_grid) * dt          # last node: ell + 2 tau_s, R == 0
    return jnp.interp(lag, lag_grid, R_grid, right=0.0)


def compute_R_Gamma_numerical(envelope_func, tau_ref, n_grid=4096, extent=12.0):
    """
    Compute R_Gamma(lag) = ∫ Gamma(t) · Gamma(t + lag) dt via FFT.

    Parameters
    ----------
    envelope_func : callable
        f(t: np.ndarray) -> np.ndarray, the normalized envelope Gamma(t).
    tau_ref : float
        Reference timescale [days] setting grid extent and resolution.
    n_grid : int
        Number of time-grid points (default 4096).
    extent : float
        Grid half-width in units of tau_ref (default 12.0).

    Returns
    -------
    lag_grid : jnp.ndarray, shape (n_grid,)
    R_Gamma_vals : jnp.ndarray, shape (n_grid,)
    """
    T = float(extent) * float(tau_ref)
    t_np = np.linspace(-T, T, n_grid)
    dt = float(t_np[1] - t_np[0])

    env_np = np.asarray(envelope_func(t_np), dtype=np.float64)
    env_np = np.maximum(env_np, 0.0)

    env_fft = np.fft.rfft(env_np, n=2 * n_grid)
    R_vals = np.fft.irfft(np.abs(env_fft) ** 2, n=2 * n_grid)[:n_grid] * dt

    lag_grid = np.arange(n_grid, dtype=np.float64) * dt
    return jnp.array(lag_grid), jnp.array(R_vals)


def _compute_Gamma_hat_sq_numerical(envelope_func, tau_ref, n_grid=4096, extent=12.0):
    """
    Precompute ``|Gamma_hat(omega)|^2`` for a numerical envelope (used by compute_psd).

    Returns
    -------
    omega_grid : jnp.ndarray, shape (n_grid + 1,)
    Gh_sq_vals : jnp.ndarray, shape (n_grid + 1,)
    """
    T = float(extent) * float(tau_ref)
    t_np = np.linspace(-T, T, n_grid)
    dt = float(t_np[1] - t_np[0])

    env_np = np.asarray(envelope_func(t_np), dtype=np.float64)
    env_np = np.maximum(env_np, 0.0)

    n_fft = 2 * n_grid
    env_fft = np.fft.rfft(env_np, n=n_fft) * dt
    Gh_sq = np.abs(env_fft) ** 2

    omega_grid = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=dt)
    return jnp.array(omega_grid), jnp.array(Gh_sq)


def _percentile_span(t_grid, gamma, lo=0.001, hi=0.999):
    """
    Width of the central-mass interval of a non-negative envelope on a grid.

    Treats ``gamma`` as an (unnormalized) density on ``t_grid`` and returns
    the distance between its ``lo`` and ``hi`` quantiles.  With the
    defaults this is the interval holding 99.8% of the envelope mass.
    """
    t_grid = np.asarray(t_grid, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    dt = float(t_grid[1] - t_grid[0])
    cdf = np.cumsum(gamma) * dt
    cdf /= cdf[-1]
    return float(np.interp(hi, cdf, t_grid) - np.interp(lo, cdf, t_grid))


def _skew_normal_support(sigma_sn, n_sn, n_grid=4096, extent=12.0):
    """
    99.8%-mass support of the skew-normal envelope for given parameters.

    Same grid as ``SkewedGaussianEnvelope.__init__`` (``+/- extent *
    sigma_sn`` with ``n_grid`` points), so the value is identical to that
    instance's ``kernel_support()``.  The envelope is a scale family in
    ``sigma_sn``, so the result is exactly linear in it; for fixed
    ``sigma_sn`` it is widest at ``n_sn = 0`` (Gaussian) and decreases
    monotonically with ``|n_sn|`` toward the half-normal limit.
    """
    sigma = float(sigma_sn)
    if not sigma > 0.0:
        raise ValueError(f"sigma_sn must be positive, got {sigma!r}")
    T = extent * sigma
    t_grid = np.linspace(-T, T, n_grid)
    gamma = _skew_normal_envelope_func(sigma, n_sn)(t_grid)
    return _percentile_span(t_grid, gamma)


def _skew_normal_envelope_func(sigma_sn, n_sn):
    """
    Return a callable for the normalized skew-normal envelope.

    Implements Eq. (1) of Baranyi et al. (2021) A&A 653, A59:
        Gamma(t) ∝ exp(-t²/(2σ²)) · (1 + erf(n·t / (σ·√2)))

    n_sn > 0: rapid rise / slow decay.
    n_sn < 0: slow rise / rapid decay.
    n_sn = 0: symmetric Gaussian envelope.
    """
    from scipy.special import erf as _scipy_erf
    sigma = float(sigma_sn)
    n = float(n_sn)

    def _f(t):
        z = np.asarray(t, dtype=np.float64) / sigma
        env = np.exp(-z ** 2 / 2.0) * (1.0 + _scipy_erf(n * z / np.sqrt(2.0)))
        env = np.maximum(env, 0.0)
        peak = env.max()
        return env / peak if peak > 0.0 else env

    return _f


def _skew_normal_peak(n_sn):
    """
    Maximum over z of exp(-z²/2) · (1 + erf(n·z/√2)).

    Newton's method on the log of the function, which is concave.  Started
    from z = 0 it approaches the maximum from one side, so it cannot
    overshoot.  The last two steps are differentiated, which gives exact
    first and second derivatives without storing the iteration.
    """
    def step(z, n):
        x = n * z
        mills = (jnp.sqrt(2.0 / jnp.pi) * jnp.exp(-x ** 2 / 2.0)
                 / (1.0 + jax.scipy.special.erf(x / jnp.sqrt(2.0))))
        return z + (n * mills - z) / (1.0 + n ** 2 * mills * (x + mills))

    n0 = jax.lax.stop_gradient(n_sn)
    z = jax.lax.fori_loop(0, 30, lambda _, z: step(z, n0), jnp.zeros_like(n0))
    z = step(step(z, n_sn), n_sn)
    return (jnp.exp(-z ** 2 / 2.0)
            * (1.0 + jax.scipy.special.erf(n_sn * z / jnp.sqrt(2.0))))


# Gauss-Legendre nodes and weights on [0, 1] for Owen's T below.  With its
# second argument <= 1, 12 nodes reach machine precision for any skewness.
_OWENS_T_NODES, _OWENS_T_WEIGHTS = np.polynomial.legendre.leggauss(12)
_OWENS_T_NODES = (_OWENS_T_NODES + 1.0) / 2.0
_OWENS_T_WEIGHTS = _OWENS_T_WEIGHTS / 2.0


@jax.jit
def _R_Gamma_skew_normal(lag, sigma_sn, n_sn):
    """
    Closed-form R_Gamma of the skew-normal envelope (peak Gamma = 1).

    With l = lag / sigma_sn, a = √(1 + n²), h = n·l / √(4 + 2n²) and Owen's T,

        R_Gamma = 8√π · sigma_sn · exp(-l²/4) · T(h, a) / peak²,

    where ``peak`` is the maximum of exp(-z²/2)(1 + erf(n·z/√2)).  T is
    evaluated through

        T(h, a) = [1 - erf(h/√2) erf(a·h/√2)] / 4 - T(a·h, 1/a).

    The quadrature nodes are summed one at a time, with ``jax.checkpoint``,
    so memory stays O(lag.size) for values and gradients (see
    ``analytic_kernel._latitude_sum``).
    """
    sigma_sn = jnp.asarray(sigma_sn, dtype=float)
    n_sn = jnp.asarray(n_sn, dtype=float)
    ell = jnp.asarray(lag, dtype=float) / sigma_sn
    a = jnp.sqrt(1.0 + n_sn ** 2)
    h = n_sn * ell / jnp.sqrt(4.0 + 2.0 * n_sn ** 2)
    angle = jnp.arctan(1.0 / a)

    def accumulate(total, node):
        x, w = node
        sec2 = 1.0 / jnp.cos(angle * x) ** 2
        return total + w * jnp.exp(-0.5 * (a * h) ** 2 * sec2), None

    total, _ = jax.lax.scan(
        jax.checkpoint(accumulate), jnp.zeros_like(ell),
        (jnp.asarray(_OWENS_T_NODES), jnp.asarray(_OWENS_T_WEIGHTS)))
    erf = jax.scipy.special.erf
    owens_t = ((1.0 - erf(h / jnp.sqrt(2.0)) * erf(a * h / jnp.sqrt(2.0))) / 4.0
               - angle * total / (2.0 * jnp.pi))
    return (8.0 * jnp.sqrt(jnp.pi) * sigma_sn * jnp.exp(-ell ** 2 / 4.0)
            * owens_t / _skew_normal_peak(n_sn) ** 2)


# ── Abstract base class ─────────────────────────────────────────────────────

class EnvelopeFunction(ABC):
    """
    Abstract base class for spot size envelope functions.

    To define a custom envelope, subclass this and implement:

      **Required:**
        - ``tau_spot`` (property) : characteristic timescale [days].  Used to set
          the extent of numerical integration grids.
        - ``Gamma(t)``       : normalized envelope, peak = 1.

      **Optional** (numerical defaults are provided):
        - ``lspot`` (property)    : plateau duration [days]. Default: 0.
        - ``param_dict`` (property): ``{name: value}`` dict of envelope
          parameters.  Needed for ``GPSolver`` to know which parameters to
          fit.  Default: ``{}`` (kernel evaluation still works; fitting will
          not expose envelope parameters).
        - ``R_Gamma(lag)``        : autocorrelation ∫ Γ(t)Γ(t+lag)dt.
          Default: computed via FFT from ``Gamma``.
        - ``Gamma_hat(omega)``    : ``|FT[Gamma]|(omega)``.
          Default: computed via FFT from ``Gamma``.
        - ``Gamma_hat_sq(omega)`` : ``|FT[Gamma]|^2 (omega)``.
          Default: ``Gamma_hat(omega) ** 2``.
        - ``kernel_support()``    : upper lag bound where R_Gamma is negligible.
          Default: ``lspot + 6 * tau_spot``.

    The numerical defaults are computed **lazily**: the FFT grids are built
    once on the first call and cached on the instance, so there is no cost for
    subclasses that override these methods.

    Example
    -------
    >>> class GaussianEnvelope(EnvelopeFunction):
    ...     def __init__(self, sigma):
    ...         self._sigma = float(sigma)
    ...     @property
    ...     def tau_spot(self):
    ...         return self._sigma
    ...     @property
    ...     def param_dict(self):
    ...         return {"tau_spot": self._sigma}
    ...     def Gamma(self, t):
    ...         import jax.numpy as jnp
    ...         return jnp.exp(-0.5 * (t / self._sigma) ** 2)
    """

    # ── Required ─────────────────────────────────────────────────────────────

    @property
    @abstractmethod
    def tau_spot(self) -> float:
        """Characteristic (scalar) timescale [days]."""

    @abstractmethod
    def Gamma(self, t):
        """
        Normalized spot-size envelope evaluated at relative times t.

        t = 0 is the center/peak of the envelope.  Must return values in
        [0, 1] with a peak of 1.  Should be JAX-compatible (jnp operations)
        so that it can be evaluated inside JIT-compiled code.
        """

    # ── Optional with defaults ────────────────────────────────────────────────

    @property
    def lspot(self) -> float:
        """Spot plateau duration [days]. Default 0 (no plateau)."""
        return 0.0

    @property
    def param_dict(self) -> dict:
        """
        Envelope parameters as ``{name: value}``.

        Override this to expose envelope parameters to ``GPSolver`` and
        ``SpotEvolutionModel``.  The default returns an empty dict, which means
        the envelope shape is fixed (not inferred during GP fitting).
        """
        return {}

    def kernel_support(self) -> float:
        """
        Upper bound on the lag support of R_Gamma [days].

        Used by ``GPSolver`` to compute the banded-Cholesky bandwidth.
        Default: ``lspot + 6 * tau_spot``.  Override for tighter bounds.
        """
        return self.lspot + 6.0 * self.tau_spot

    def r_gamma_jax(self, theta_env, lag):
        """
        JAX-traceable R_Gamma from the envelope slice of the parameter vector.

        Override in subclasses with free parameters so that gradients
        flow through envelope parameters during GP fitting.

        Parameters
        ----------
        theta_env : jnp.ndarray
            Envelope parameters sliced from the full theta vector,
            in the order given by ``self.param_dict.keys()``.
        lag : jnp.ndarray
            Time lags.

        Returns
        -------
        R : jnp.ndarray
            R_Gamma evaluated at each lag.
        """
        if self.param_dict:
            raise NotImplementedError(
                f"{type(self).__name__} has free parameters "
                f"{tuple(self.param_dict.keys())} but does not implement "
                f"r_gamma_jax(). Envelope parameters will appear in the "
                f"fit vector but have zero gradient. Override "
                f"r_gamma_jax(theta_env, lag) to provide a JAX-traceable "
                f"R_Gamma function.")
        return self.R_Gamma(lag)

    def support_from_bounds(self, upper_fn):
        """
        Kernel support estimated from parameter upper bounds.

        Used by ``SpotEvolutionModel.bandwidth_support`` to compute the
        banded-Cholesky bandwidth from the prior bounds.

        Parameters
        ----------
        upper_fn : callable
            ``upper_fn(key, fallback) -> float`` returns the upper bound
            for a named parameter, falling back to ``fallback`` if the
            parameter is not in the bounds dict.

        Returns
        -------
        float
            Conservative upper bound on the kernel support [days].
        """
        return self.kernel_support()

    # ── Lazy numerical grid helpers ───────────────────────────────────────────

    def _ensure_numerical_grids(self):
        """
        Build R_Gamma and ``|Gamma_hat|^2`` grids from ``Gamma`` via FFT.

        Called automatically by the default ``R_Gamma``, ``Gamma_hat``, and
        ``Gamma_hat_sq`` methods.  Results are cached on the instance so the
        FFT is only computed once.
        """
        if not hasattr(self, '_num_R_lag_grid'):
            env_func = lambda t_arr: np.asarray(
                self.Gamma(jnp.array(t_arr)), dtype=np.float64)
            self._num_R_lag_grid, self._num_R_vals = \
                compute_R_Gamma_numerical(env_func, self.tau_spot)
            self._num_Gh_omega_grid, self._num_Gh_sq_vals = \
                _compute_Gamma_hat_sq_numerical(env_func, self.tau_spot)

    # ── Default implementations ───────────────────────────────────────────────

    def R_Gamma(self, lag):
        """
        Autocorrelation R_Gamma(lag) = ∫ Gamma(t) · Gamma(t + lag) dt.

        Default: interpolated from an FFT-based precomputed grid.
        Override with an analytic expression for better performance.
        """
        self._ensure_numerical_grids()
        lag_abs = jnp.abs(jnp.asarray(lag, dtype=float).ravel())
        return jnp.interp(lag_abs, self._num_R_lag_grid, self._num_R_vals)

    def Gamma_hat(self, omega):
        """
        Fourier transform magnitude ``|FT[Gamma]|(omega)``.

        Default: interpolated from an FFT-based precomputed grid.
        Override with a closed-form expression for better performance.
        """
        self._ensure_numerical_grids()
        omega = jnp.asarray(omega, dtype=float)
        return jnp.interp(
            jnp.abs(omega),
            self._num_Gh_omega_grid,
            jnp.sqrt(self._num_Gh_sq_vals),
        )

    def Gamma_hat_sq(self, omega):
        """
        ``|FT[Gamma](omega)|^2`` = Gamma_hat(omega)².

        Default: interpolated from an FFT-based precomputed grid.
        """
        self._ensure_numerical_grids()
        omega = jnp.asarray(omega, dtype=float)
        return jnp.interp(
            jnp.abs(omega),
            self._num_Gh_omega_grid,
            self._num_Gh_sq_vals,
        )

    # ── Sympy analytic expressions (optional overrides) ───────────────────────

    def sympy_Gamma(self):
        """
        Sympy expression for Gamma(t).

        Override in subclasses that have a closed-form envelope.
        Returns None if no analytic expression is available.
        """
        return None

    def sympy_Gamma_hat(self):
        """
        Sympy expression for Gamma_hat(omega) = FT[Gamma](omega).

        Override in subclasses with a closed-form Fourier transform.
        Returns None if no analytic form is available.
        """
        return None

    def sympy_R_Gamma(self):
        """
        Sympy expression for R_Gamma(tau) = integral Gamma(t) Gamma(t+tau) dt.

        Override in subclasses with a closed-form autocorrelation.
        Returns None if no analytic form is available.
        """
        return None

    def _compute_Gamma_hat_symbolic(self, gamma_expr):
        """Attempt to derive Gamma_hat from gamma_expr via symbolic integration."""
        if gamma_expr is None:
            return None
        try:
            import sympy as sp
            t     = sp.Symbol('t', real=True)
            omega = sp.Symbol(r'\omega', real=True)
            result = sp.integrate(
                gamma_expr * sp.exp(-sp.I * omega * t), (t, -sp.oo, sp.oo))
            return None if result.has(sp.Integral) else result
        except Exception:
            return None

    def _compute_R_Gamma_symbolic(self, gamma_expr):
        """Attempt to derive R_Gamma from gamma_expr via symbolic integration."""
        if gamma_expr is None:
            return None
        try:
            import sympy as sp
            t   = sp.Symbol('t', real=True)
            tau = sp.Symbol(r'\tau', real=True)
            result = sp.integrate(
                gamma_expr * gamma_expr.subs(t, t + tau), (t, -sp.oo, sp.oo))
            return None if result.has(sp.Integral) else result
        except Exception:
            return None

    def get_sympy(self, display=True, status=None, compute_symbolic=False):
        """
        Retrieve and display sympy expressions for Gamma, Gamma_hat, and R_Gamma.

        Prints or renders the LaTeX equation for each function that has a
        closed-form analytic expression, or '[numerical]' for functions that
        rely on FFT-based approximations.

        Requires sympy (``pip install sympy``).

        Parameters
        ----------
        display : bool, optional
            If True (default), render equations as formatted LaTeX in a
            Jupyter notebook (via IPython.display) or print them as LaTeX
            strings in a plain terminal.
        status : str or None, optional
            If provided, appended to the class name header in brackets,
            e.g. ``"user defined"`` renders as
            ``TrapezoidSymmetricEnvelope [user defined]``.
        compute_symbolic : bool, optional
            If True, attempt to derive Gamma_hat and R_Gamma symbolically
            from sympy_Gamma() when no explicit override exists.  Can be
            slow for complex envelopes.  Defaults to False.

        Returns
        -------
        dict
            Sympy expressions keyed by name::

                {"Gamma": expr_or_None, "Gamma_hat": expr_or_None,
                 "R_Gamma": expr_or_None}
        """
        try:
            import sympy as sp
        except ImportError:
            raise ImportError(
                "sympy is required for get_sympy(). "
                "Install with: pip install sympy")

        gamma_expr = self.sympy_Gamma()

        # Use explicit override if subclass provides one; otherwise optionally
        # derive from sympy_Gamma via symbolic integration.
        if type(self).sympy_Gamma_hat is not EnvelopeFunction.sympy_Gamma_hat:
            gamma_hat_expr = self.sympy_Gamma_hat()
        elif compute_symbolic:
            gamma_hat_expr = self._compute_Gamma_hat_symbolic(gamma_expr)
        else:
            gamma_hat_expr = None

        if type(self).sympy_R_Gamma is not EnvelopeFunction.sympy_R_Gamma:
            R_gamma_expr = self.sympy_R_Gamma()
        elif compute_symbolic:
            R_gamma_expr = self._compute_R_Gamma_symbolic(gamma_expr)
        else:
            R_gamma_expr = None

        exprs = {
            "Gamma":     gamma_expr,
            "Gamma_hat": gamma_hat_expr,
            "R_Gamma":   R_gamma_expr,
        }

        lhs = {
            "Gamma":     r"\Gamma(t)",
            "Gamma_hat": r"\hat{\Gamma}(\omega)",
            "R_Gamma":   r"R_{\Gamma}(\tau)",
        }

        # Integral definitions shown when no closed-form analytic expression exists
        t      = sp.Symbol('t', real=True)
        omega  = sp.Symbol(r'\omega', real=True)
        tau    = sp.Symbol(r'\tau', real=True)
        Gamma  = sp.Function(r'\Gamma')
        integral_forms = {
            "Gamma_hat": sp.Integral(Gamma(t) * sp.exp(-sp.I * omega * t),
                                     (t, -sp.oo, sp.oo)),
            "R_Gamma":   sp.Integral(Gamma(t) * Gamma(t + tau),
                                     (t, 0, sp.oo)),
        }

        def _rhs_latex(key, expr):
            if expr is not None:
                return sp.latex(expr)
            integral = integral_forms.get(key)
            if integral is not None:
                return sp.latex(integral) + r" \quad \text{[numerical]}"
            return r"\text{[numerical]}"

        if display:
            status_tag = r" \text{[" + status + r"]}" if status else ""
            header = r"\textbf{" + type(self).__name__ + r"}" + status_tag
            try:
                from IPython.display import display as ipy_display, Math
                ipy_display(Math(header))
                for key, expr in exprs.items():
                    ipy_display(Math(lhs[key] + " = " + _rhs_latex(key, expr)))
            except ImportError:
                status_str = f" [{status}]" if status else ""
                print(f"{type(self).__name__}{status_str}")
                for key, expr in exprs.items():
                    print(f"  ${lhs[key]} = {_rhs_latex(key, expr)}$")

        return exprs

    def check_functions(self, n_pts=300, ax=None, show=False):
        """
        Compare analytic overrides of Gamma_hat and R_Gamma to the
        FFT-based numerical implementations.

        Checks whether the subclass has provided analytic overrides for
        ``Gamma_hat(omega)`` and/or ``R_Gamma(lag)``.  For each override
        found, evaluates both the analytic and numerical versions on a fine
        grid, plots the comparison, and computes the RMSE and max absolute
        error (both normalized by the numerical peak).

        Parameters
        ----------
        n_pts : int, optional
            Number of evaluation points on each grid.  Default 300.
        ax : matplotlib Axes or array of Axes, optional
            Axes to plot on.  If None, a new figure is created sized to
            the number of overridden functions.
        show : bool, optional
            If True, call ``plt.show()`` after plotting.  Default False.

        Returns
        -------
        errors : dict
            Keys are the names of overridden functions (``"Gamma_hat"``
            and/or ``"R_Gamma"``).  Each value is a dict with:

            - ``"rmse"``     : root-mean-square error (normalized by peak)
            - ``"max_err"``  : maximum absolute error (normalized by peak)
        """
        import matplotlib.pyplot as plt

        # Detect which methods the subclass has overridden
        has_analytic = {
            "Gamma_hat": type(self).Gamma_hat is not EnvelopeFunction.Gamma_hat,
            "R_Gamma":   type(self).R_Gamma   is not EnvelopeFunction.R_Gamma,
        }
        overridden = [name for name, flag in has_analytic.items() if flag]

        if not overridden:
            print(f"{type(self).__name__}: no analytic overrides found for "
                  "Gamma_hat or R_Gamma — nothing to check.")
            return {}

        # Ensure the numerical grids are built before we temporarily bypass them
        self._ensure_numerical_grids()

        # Evaluation grids
        lag_max   = self.kernel_support()
        omega_max = 2.0 * np.pi / self.tau_spot * 5.0
        grids = {
            "Gamma_hat": np.linspace(0.0, omega_max, n_pts),
            "R_Gamma":   np.linspace(0.0, lag_max,   n_pts),
        }

        # Numerical baselines (always from the FFT grids, bypassing any override)
        def _numerical_R_Gamma(lag_arr):
            lag_abs = np.abs(lag_arr)
            return np.interp(lag_abs, self._num_R_lag_grid, self._num_R_vals)

        def _numerical_Gamma_hat(omega_arr):
            return np.interp(
                np.abs(omega_arr),
                self._num_Gh_omega_grid,
                np.sqrt(self._num_Gh_sq_vals),
            )

        numerical_funcs = {
            "Gamma_hat": _numerical_Gamma_hat,
            "R_Gamma":   _numerical_R_Gamma,
        }
        analytic_funcs = {
            "Gamma_hat": lambda x: np.asarray(self.Gamma_hat(jnp.array(x))),
            "R_Gamma":   lambda x: np.asarray(self.R_Gamma(jnp.array(x))),
        }
        xlabels = {
            "Gamma_hat": r"$\omega$ [rad/day]",
            "R_Gamma":   r"Lag $\tau$ [days]",
        }
        ylabels = {
            "Gamma_hat": r"$\hat{\Gamma}(\omega)$",
            "R_Gamma":   r"$R_{\Gamma}(\tau)$",
        }

        n_panels = len(overridden)
        if ax is None:
            fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4))
            if n_panels == 1:
                axes = [axes]
        else:
            axes = np.atleast_1d(ax)

        import time
        errors = {}
        for panel_ax, name in zip(axes, overridden):
            x = grids[name]

            analytic_funcs[name](x[:10])  # warmup: trigger JAX JIT compilation

            t0 = time.perf_counter()
            y_analytic  = analytic_funcs[name](x)
            t_analytic  = time.perf_counter() - t0

            t0 = time.perf_counter()
            y_numerical = numerical_funcs[name](x)
            t_numerical = time.perf_counter() - t0

            peak = float(np.max(np.abs(y_numerical)))
            if peak == 0.0:
                peak = 1.0
            residuals   = y_analytic - y_numerical
            rmse        = float(np.sqrt(np.mean(residuals ** 2))) / peak
            max_err     = float(np.max(np.abs(residuals))) / peak
            errors[name] = {"rmse": rmse, "max_err": max_err}
            print(f"{name}  RMSE = {rmse:.2e},  max err = {max_err:.2e}")
            print(f"  analytic  time = {t_analytic * 1e3:.3f} ms")
            print(f"  numerical time = {t_numerical * 1e3:.3f} ms")

            panel_ax.plot(x, y_numerical, color="k",  lw=2,   label="Numerical (FFT)")
            panel_ax.plot(x, y_analytic,  color="r", lw=1.5, ls="--", label="Analytic (user)")
            panel_ax.set_xlabel(xlabels[name], fontsize=13)
            panel_ax.set_ylabel(ylabels[name], fontsize=13)
            panel_ax.set_title(
                f"{name}  —  RMSE = {rmse:.2e},  max err = {max_err:.2e}",
                fontsize=12,
            )
            panel_ax.legend(fontsize=11)

        if n_panels > 0 and ax is None:
            fig.suptitle(f"{type(self).__name__}.check_functions()", fontsize=13)
            fig.tight_layout()

        if show:
            plt.show()

        return errors


# ── Concrete implementations ────────────────────────────────────────────────

class TrapezoidSymmetricEnvelope(EnvelopeFunction):
    """
    Symmetric trapezoidal envelope.

    Shape: linear rise over tau_spot, plateau of lspot, linear decay over tau_spot.

    Parameters
    ----------
    lspot : float or ParameterDistribution
        Plateau duration [days].
    tau_spot : float or ParameterDistribution
        Rise/decay timescale [days].
    numerical : bool, optional
        If True, evaluate ``R_Gamma`` numerically (FFT autocorrelation of
        the squared envelope on a parameter-adaptive grid, see
        ``_R_Gamma_symmetric_numerical``) instead of the closed-form
        piecewise polynomial.  Both are valid for any ``lspot >= 0``,
        ``tau_spot > 0`` and are JAX-traceable and differentiable; the
        closed form is exact and about half the cost, so the numerical
        path is mainly a cross-check.  ``Gamma_hat`` is unaffected: its
        closed form holds for all parameter values.  Default False.
    n_grid : int, optional
        Number of time-grid points for the numerical path (default 4096,
        which reproduces the closed form to ~1e-6 of ``R_Gamma(0)``).

    When either parameter is a ``ParameterDistribution``, ``R_Gamma``
    returns the marginalized autocorrelation integrated over the
    distribution(s).  The ``lspot`` and ``tau_spot`` properties return
    the distribution means for backward compatibility.
    """

    def __init__(self, lspot, tau_spot, numerical=False, n_grid=4096):
        self._lspot_dist = as_distribution(lspot)
        self._tau_spot_dist = as_distribution(tau_spot)
        self._is_marginalized = (
            is_distributed(self._lspot_dist)
            or is_distributed(self._tau_spot_dist)
        )
        # bool()/int() so the values survive the float round trip of the
        # HDF5 io_attrs hook (see ``io_attrs``).
        self.numerical = bool(numerical)
        n_grid = int(n_grid)
        if n_grid < 16:
            raise ValueError(f"n_grid must be at least 16, got {n_grid}")
        self.n_grid = n_grid

    @property
    def tau_spot(self) -> float:
        return self._tau_spot_dist.mean

    @property
    def lspot(self) -> float:
        return self._lspot_dist.mean

    @property
    def lspot_distribution(self):
        """The full ParameterDistribution for lspot."""
        return self._lspot_dist

    @property
    def tau_spot_distribution(self):
        """The full ParameterDistribution for tau_spot."""
        return self._tau_spot_dist

    @property
    def param_dict(self) -> dict:
        return {"lspot": self.lspot, "tau_spot": self.tau_spot}

    @property
    def io_attrs(self) -> dict:
        """
        Extra constructor state persisted by ``save_gp`` / ``load_gp`` and
        by ``GPSolver._update_model_from_theta``: the ``numerical`` switch
        and its grid size (empty for the default analytic envelope).
        """
        if not self.numerical:
            return {}
        return {"numerical": 1.0, "n_grid": float(self.n_grid)}

    def Gamma(self, t):
        return _trapezoid_gamma_lin(t, self.lspot, self.tau_spot)

    def Gamma_hat(self, omega):
        return _Gamma_hat(jnp.asarray(omega, dtype=float), self.lspot, self.tau_spot)

    def Gamma_hat_sq(self, omega):
        gh = _Gamma_hat(jnp.asarray(omega, dtype=float), self.lspot, self.tau_spot)
        return gh ** 2

    def _R_core(self, lag, lspot, tau_spot):
        """
        R_Gamma for one ``(lspot, tau_spot)`` pair: the FFT evaluation when
        ``numerical`` is set, otherwise the closed form (both validate
        finite ``lspot >= 0``, ``tau_spot > 0`` for concrete arguments).
        Both accept traced parameters, so this is the single dispatch
        point for ``R_Gamma``, the marginalized average and
        ``r_gamma_jax``.
        """
        if self.numerical:
            _check_trapezoid_acf_domain("symmetric", lspot,
                                        require_plateau=False,
                                        tau_spot=tau_spot)
            return _R_Gamma_symmetric_numerical(lag, lspot, tau_spot,
                                                n_grid=self.n_grid)
        return _R_Gamma_symmetric(lag, lspot, tau_spot)

    def R_Gamma(self, lag):
        lag = jnp.asarray(lag)
        if not self._is_marginalized:
            return self._R_core(lag, self.lspot, self.tau_spot)
        return self._marginalized_R_Gamma(lag)

    def _marginalized_R_Gamma(self, lag, n_quad=16):
        """
        R_Gamma averaged over the distributions of lspot and/or tau_spot.

        Uses a tensor-product quadrature grid: for each combination
        (lspot_i, tau_j), evaluate R_Gamma and take the weighted average.
        """
        # Build 1D quadrature for each parameter
        l_dist = self._lspot_dist
        t_dist = self._tau_spot_dist

        def _quad_1d(dist, n):
            lo, hi = dist.support
            if lo == hi:
                return np.array([lo]), np.array([1.0])
            nodes, weights = np.polynomial.legendre.leggauss(n)
            x = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
            w = 0.5 * (hi - lo) * weights
            pdf = np.array([dist(float(xi)) for xi in x])
            w = w * pdf
            w = w / np.sum(w)
            return x, w

        l_pts, l_wts = _quad_1d(l_dist, n_quad)
        t_pts, t_wts = _quad_1d(t_dist, n_quad)

        R_sum = jnp.zeros_like(lag)
        for i, (li, lw) in enumerate(zip(l_pts, l_wts)):
            for j, (tj, tw) in enumerate(zip(t_pts, t_wts)):
                R_sum = R_sum + float(lw * tw) * self._R_core(
                    lag, float(li), float(tj))
        return R_sum

    def r_gamma_jax(self, theta_env, lag):
        lspot = theta_env[0]
        tau_spot = theta_env[1]
        return self._R_core(lag, lspot, tau_spot)

    def support_from_bounds(self, upper_fn):
        return (upper_fn("lspot", self.lspot)
                + 2.0 * upper_fn("tau_spot", self.tau_spot))

    def kernel_support(self) -> float:
        # Use upper end of distributions for conservative support
        if self._is_marginalized:
            l_hi = self._lspot_dist.support[1]
            t_hi = self._tau_spot_dist.support[1]
            return l_hi + 2.0 * t_hi
        return self.lspot + 2.0 * self.tau_spot

    def sympy_Gamma(self):
        import sympy as sp
        t    = sp.Symbol('t', real=True)
        ell  = sp.Symbol(r'\ell', positive=True)
        tau  = sp.Symbol(r'\tau_{\rm spot}', positive=True)
        half = ell / 2
        alpha_norm = sp.Piecewise(
            (sp.Integer(0),                        t < -(half + tau)),
            ((t + half + tau) / tau,               t < -half),
            (sp.Integer(1),                        t <= half),
            ((half + tau - t) / tau,               t < half + tau),
            (sp.Integer(0),                        True),
        )
        return alpha_norm ** 2

    def sympy_Gamma_hat(self):
        import sympy as sp
        omega = sp.Symbol(r'\omega', real=True)
        ell   = sp.Symbol(r'\ell', positive=True)
        tau   = sp.Symbol(r'\tau_{\rm spot}', positive=True)
        return (4 / (tau**2 * omega**3) * (
            tau * omega * sp.cos(omega * ell / 2)
            + sp.sin(omega * ell / 2)
            - sp.sin(omega * ell / 2 + omega * tau)))


class TrapezoidAsymmetricEnvelope(EnvelopeFunction):
    """
    Asymmetric trapezoidal envelope with distinct emergence and decay rates.

    Shape: linear rise over tau_em, plateau of lspot, linear decay over tau_dec.

    Parameters
    ----------
    lspot : float
        Plateau duration [days].
    tau_em : float
        Emergence timescale [days].
    tau_dec : float
        Decay timescale [days].
    """

    def __init__(self, lspot: float, tau_em: float, tau_dec: float):
        self._lspot = float(lspot)
        self._tau_em = float(tau_em)
        self._tau_dec = float(tau_dec)
        # Precompute numerical grids once (base-class defaults use these)
        self._ensure_numerical_grids()

    @property
    def tau_spot(self) -> float:
        return (self._tau_em + self._tau_dec) / 2.0

    @property
    def tau_em(self) -> float:
        return self._tau_em

    @property
    def tau_dec(self) -> float:
        return self._tau_dec

    @property
    def lspot(self) -> float:
        return self._lspot

    @property
    def param_dict(self) -> dict:
        return {
            "lspot": self._lspot,
            "tau_em": self._tau_em,
            "tau_dec": self._tau_dec,
        }

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        half = self._lspot / 2.0
        te, td = self._tau_em, self._tau_dec
        return jnp.where(
            t < -(half + te), 0.0,
            jnp.where(
                t < -half, (t + half + te) / te,
                jnp.where(
                    t <= half, 1.0,
                    jnp.where(
                        t < half + td, (half + td - t) / td,
                        0.0))))

    def R_Gamma(self, lag):
        te = min(self._tau_em, self._tau_dec)
        td = max(self._tau_em, self._tau_dec)
        return _R_Gamma_asymmetric(jnp.asarray(lag), self._lspot, te, td)

    def r_gamma_jax(self, theta_env, lag):
        lspot = theta_env[0]
        tau_em = theta_env[1]
        tau_dec = theta_env[2]
        te = jnp.minimum(tau_em, tau_dec)
        td = jnp.maximum(tau_em, tau_dec)
        return _R_Gamma_asymmetric(lag, lspot, te, td)

    def support_from_bounds(self, upper_fn):
        return (upper_fn("lspot", self._lspot)
                + upper_fn("tau_em", self._tau_em)
                + upper_fn("tau_dec", self._tau_dec))

    def kernel_support(self) -> float:
        return self._lspot + self._tau_em + self._tau_dec

    def sympy_Gamma(self):
        import sympy as sp
        t    = sp.Symbol('t', real=True)
        ell  = sp.Symbol(r'\ell', positive=True)
        te   = sp.Symbol(r'\tau_{\rm em}', positive=True)
        td   = sp.Symbol(r'\tau_{\rm dec}', positive=True)
        half = ell / 2
        alpha_norm = sp.Piecewise(
            (sp.Integer(0),              t < -(half + te)),
            ((t + half + te) / te,       t < -half),
            (sp.Integer(1),              t <= half),
            ((half + td - t) / td,       t < half + td),
            (sp.Integer(0),              True),
        )
        return alpha_norm ** 2


class SkewedGaussianEnvelope(EnvelopeFunction):
    """
    Skew-normal (Baranyi et al. 2021) envelope.

    Implements Eq. (1) of Baranyi et al. (2021) A&A 653, A59:
        Gamma(t) ∝ exp(-t²/(2σ²)) · (1 + erf(n·t / (σ·√2)))

    Parameters
    ----------
    sigma_sn : float
        Scale parameter [days].
    n_sn : float
        Skewness (dimensionless). n_sn > 0: rapid rise / slow decay;
        n_sn < 0: slow rise / rapid decay; n_sn = 0: Gaussian.
    lspot : float, optional
        Unused: it does not enter Gamma or R_Gamma and is not in
        ``param_dict``, so it is never sampled.  Accepted so that models
        saved with an ``lspot`` attribute still load.
    """

    def __init__(self, sigma_sn: float, n_sn: float, lspot: float = 0.0):
        self._sigma_sn = float(sigma_sn)
        self._n_sn = float(n_sn)
        self._lspot = float(lspot)

        _env_func = _skew_normal_envelope_func(sigma_sn, n_sn)

        # Precompute R_Gamma and ``|Gamma_hat|^2`` on fine grids for interpolation
        self._R_lag_grid, self._R_vals = compute_R_Gamma_numerical(
            _env_func, tau_ref=sigma_sn)
        self._Gh_omega_grid, self._Gh_sq_vals = _compute_Gamma_hat_sq_numerical(
            _env_func, tau_ref=sigma_sn)

        # Also precompute Gamma itself on a t-grid for JAX-traceable Gamma(t)
        T = 12.0 * sigma_sn
        t_grid_np = np.linspace(-T, T, 4096)
        gamma_np = _env_func(t_grid_np)
        self._t_grid = jnp.array(t_grid_np)
        self._Gamma_vals = jnp.array(gamma_np)

        # 99.9th-percentile support: the interval [prc0.1, prc99.9] of
        # the skew-normal CDF containing 99.8% of the envelope mass.
        # R_Gamma(tau) is the autocorrelation of Gamma, whose support
        # is at most prc99.9 - prc0.1.  The baseline cap is applied by
        # GPSolver._compute_bandwidth via min(b, N-1).
        self._prc99_support = _percentile_span(t_grid_np, gamma_np)

    @property
    def tau_spot(self) -> float:
        return self._sigma_sn

    @property
    def sigma_sn(self) -> float:
        return self._sigma_sn

    @property
    def n_sn(self) -> float:
        return self._n_sn

    @property
    def lspot(self) -> float:
        return self._lspot

    @property
    def param_dict(self) -> dict:
        return {
            "sigma_sn": self._sigma_sn,
            "n_sn": self._n_sn,
        }

    def Gamma(self, t):
        """JAX-traceable Gamma(t) via interpolation from precomputed grid."""
        t = jnp.asarray(t, dtype=float)
        return jnp.interp(t, self._t_grid, self._Gamma_vals)

    def Gamma_hat(self, omega):
        omega = jnp.asarray(omega, dtype=float)
        return jnp.interp(
            jnp.abs(omega), self._Gh_omega_grid,
            jnp.sqrt(self._Gh_sq_vals))

    def Gamma_hat_sq(self, omega):
        omega = jnp.asarray(omega, dtype=float)
        return jnp.interp(jnp.abs(omega), self._Gh_omega_grid, self._Gh_sq_vals)

    def R_Gamma(self, lag):
        return _R_Gamma_skew_normal(
            jnp.asarray(lag, dtype=float).ravel(), self._sigma_sn, self._n_sn)

    def r_gamma_jax(self, theta_env, lag):
        return _R_Gamma_skew_normal(lag, theta_env[0], theta_env[1])

    def support_from_bounds(self, upper_fn):
        """
        99.8%-mass support at the edge of the prior on ``sigma_sn`` / ``n_sn``.

        The envelope is a scale family in ``sigma_sn``, so the support is
        evaluated at that parameter's upper bound.  For fixed ``sigma_sn``
        the support is widest at ``n_sn = 0`` and shrinks monotonically with
        ``|n_sn|``, so it is evaluated at the least-skewed value the prior
        can reach: the instance's own ``n_sn`` when it is not being fitted,
        the upper bound when that bound is negative (every reachable value
        is at least that skewed), and 0 otherwise -- ``upper_fn`` does not
        expose the lower bound, so a non-negative upper bound is assumed
        to admit the Gaussian case.
        """
        sigma_hi = float(upper_fn("sigma_sn", self._sigma_sn))
        n_hi = float(upper_fn("n_sn", np.nan))
        if np.isnan(n_hi):
            n_eff = self._n_sn
        elif n_hi < 0.0:
            n_eff = n_hi
        else:
            n_eff = 0.0
        if sigma_hi == self._sigma_sn and n_eff == self._n_sn:
            return self._prc99_support
        return _skew_normal_support(sigma_hi, n_eff)

    def kernel_support(self) -> float:
        return self._prc99_support


class ExponentialEnvelope(EnvelopeFunction):
    """
    Bilateral exponential (double-sided) envelope.

    Gamma(t) = exp(-``|t|`` / tau_spot)

    This gives a spot that is at peak at t = 0 and decays symmetrically
    with characteristic timescale tau_spot.  There is no plateau (lspot = 0).

    Analytical results:
      Gamma_hat(omega)  = 2*tau_spot / (1 + (omega*tau_spot)²)   [Lorentzian]
      R_Gamma(lag)      = (tau_spot + ``|lag|``) * exp(-``|lag|`` / tau_spot)

    Parameters
    ----------
    tau_spot : float
        Decay timescale [days].
    """

    def __init__(self, tau_spot: float):
        self._tau_spot = float(tau_spot)

    @property
    def tau_spot(self) -> float:
        return self._tau_spot

    @property
    def lspot(self) -> float:
        return 0.0

    @property
    def param_dict(self) -> dict:
        return {"tau_spot": self._tau_spot}

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        return jnp.exp(-jnp.abs(t) / self._tau_spot)

    def Gamma_hat(self, omega):
        """``|FT[Gamma]|`` = 2*tau_spot / (1 + (omega*tau_spot)²) (Lorentzian)."""
        omega = jnp.asarray(omega, dtype=float)
        return 2.0 * self._tau_spot / (1.0 + (omega * self._tau_spot) ** 2)

    def Gamma_hat_sq(self, omega):
        gh = self.Gamma_hat(omega)
        return gh ** 2

    def R_Gamma(self, lag):
        """R_Gamma(lag) = (tau_spot + ``|lag|``) * exp(-``|lag|`` / tau_spot)."""
        abs_lag = jnp.abs(jnp.asarray(lag, dtype=float))
        return (self._tau_spot + abs_lag) * jnp.exp(-abs_lag / self._tau_spot)

    def r_gamma_jax(self, theta_env, lag):
        tau_spot = theta_env[0]
        abs_lag = jnp.abs(lag)
        return (tau_spot + abs_lag) * jnp.exp(-abs_lag / tau_spot)

    def support_from_bounds(self, upper_fn):
        return 6.0 * upper_fn("tau_spot", self._tau_spot)

    def kernel_support(self) -> float:
        return 6.0 * self._tau_spot

    def sympy_Gamma(self):
        import sympy as sp
        t   = sp.Symbol('t', real=True)
        tau = sp.Symbol(r'\tau_{\rm spot}', positive=True)
        return sp.exp(-sp.Abs(t) / tau)

    def sympy_Gamma_hat(self):
        import sympy as sp
        omega = sp.Symbol(r'\omega', real=True)
        tau   = sp.Symbol(r'\tau_{\rm spot}', positive=True)
        return 2 * tau / (1 + (omega * tau)**2)

    def sympy_R_Gamma(self):
        import sympy as sp
        tau_lag = sp.Symbol(r'\tau', real=True)
        tau     = sp.Symbol(r'\tau_{\rm spot}', positive=True)
        return (tau + sp.Abs(tau_lag)) * sp.exp(-sp.Abs(tau_lag) / tau)


class ExponentialAsymmetricEnvelope(EnvelopeFunction):
    """
    Asymmetric exponential envelope with separate rise and decay timescales.

    Gamma(t) = exp( t / tau_em)   for t < 0   (emergence / rise)
    Gamma(t) = exp(-t / tau_dec)  for t >= 0  (decay)

    The spot emerges with timescale tau_em and decays with timescale tau_dec.
    There is no plateau (lspot = 0).

    Analytical Fourier transform:

        Gamma_hat(omega) = tau_em / (1 + (omega * tau_em)^2)
                         + tau_dec / (1 + (omega * tau_dec)^2)

    Parameters
    ----------
    tau_em : float
        Emergence (rise) timescale [days].
    tau_dec : float
        Decay timescale [days].
    """

    def __init__(self, tau_em: float, tau_dec: float):
        self._tau_em = float(tau_em)
        self._tau_dec = float(tau_dec)

    @property
    def tau_spot(self) -> float:
        """Effective timescale: max of the two timescales."""
        return max(self._tau_em, self._tau_dec)

    @property
    def lspot(self) -> float:
        return 0.0

    @property
    def param_dict(self) -> dict:
        return {"tau_em": self._tau_em, "tau_dec": self._tau_dec}

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        return jnp.where(t < 0,
                         jnp.exp(t / self._tau_em),
                         jnp.exp(-t / self._tau_dec))

    def Gamma_hat(self, omega):
        """Sum of two Lorentzians (one per timescale)."""
        omega = jnp.asarray(omega, dtype=float)
        return (self._tau_em / (1.0 + (omega * self._tau_em) ** 2)
                + self._tau_dec / (1.0 + (omega * self._tau_dec) ** 2))

    def R_Gamma(self, lag):
        """Analytic autocorrelation of the asymmetric exponential envelope."""
        abs_lag = jnp.abs(jnp.asarray(lag, dtype=float))
        te, td = self._tau_em, self._tau_dec
        term1 = (te / 2.0) * jnp.exp(-abs_lag / te)
        term3 = (td / 2.0) * jnp.exp(-abs_lag / td)
        alpha = 1.0 / te - 1.0 / td
        if abs(alpha) > 1e-10:
            cross = jnp.exp(-abs_lag / td) * (
                1.0 - jnp.exp(-alpha * abs_lag)) / alpha
        else:
            cross = jnp.exp(-abs_lag / td) * abs_lag
        return term1 + term3 + cross

    def r_gamma_jax(self, theta_env, lag):
        tau_em = theta_env[0]
        tau_dec = theta_env[1]
        abs_lag = jnp.abs(lag)
        term1 = (tau_em / 2.0) * jnp.exp(-abs_lag / tau_em)
        term3 = (tau_dec / 2.0) * jnp.exp(-abs_lag / tau_dec)
        alpha = 1.0 / tau_em - 1.0 / tau_dec
        safe_alpha = jnp.where(jnp.abs(alpha) > 1e-10, alpha, 1.0)
        cross = jnp.where(
            jnp.abs(alpha) > 1e-10,
            jnp.exp(-abs_lag / tau_dec) * (
                1.0 - jnp.exp(-safe_alpha * abs_lag)) / safe_alpha,
            jnp.exp(-abs_lag / tau_dec) * abs_lag)
        return term1 + term3 + cross

    def support_from_bounds(self, upper_fn):
        return 6.0 * (upper_fn("tau_em", self._tau_em)
                      + upper_fn("tau_dec", self._tau_dec))

    def kernel_support(self) -> float:
        return 6.0 * (self._tau_em + self._tau_dec)


# ── Exponential envelope with a plateau (JAX helpers) ───────────────────────
#
# The three-parameter exponential profile of Birky et al. (eq:alpha_exp), in the
# paper's convention: the plateau runs over [0, tau_plat], and tau_em, tau_dec are
# the e-folding times of the spot radius alpha, so the normalized squared envelope
# Gamma = alpha^2 / alpha_max^2 rises and decays at twice those rates.

@jax.jit
def _exp_plateau_gamma(t, tau_em, tau_plat, tau_dec):
    """Gamma(t) with the plateau on [0, tau_plat] (Birky et al., eq:Gamma_exp)."""
    t = jnp.asarray(t, dtype=float)
    # exponents clamped so the branch not taken cannot overflow; the plateau owns
    # t = 0 and t = tau_plat, as in the paper's cases (and so do the derivatives)
    rise = jnp.exp(2.0 * jnp.minimum(t, 0.0) / tau_em)
    decay = jnp.exp(-2.0 * jnp.maximum(t - tau_plat, 0.0) / tau_dec)
    return jnp.where(t < 0.0, rise, jnp.where(t > tau_plat, decay, 1.0))


@jax.jit
def _exp_plateau_Gamma_hat_re(omega, tau_em, tau_plat, tau_dec):
    """
    Real part of Gamma_hat(omega) = Gamma_hat_R - i Gamma_hat_I for the plateau
    on [0, tau_plat] (Birky et al., eq:Gamma_hat_exp_R).
    """
    w = jnp.asarray(omega, dtype=float)
    ce = 4.0 + (w * tau_em) ** 2
    cd = 4.0 + (w * tau_dec) ** 2
    s, c = jnp.sin(w * tau_plat), jnp.cos(w * tau_plat)
    sin_over_w = tau_plat * jnp.sinc(w * tau_plat / jnp.pi)  # sin(w tau_plat) / w
    return (2.0 * tau_em / ce + sin_over_w
            + (2.0 * tau_dec * c - w * tau_dec ** 2 * s) / cd)


@jax.jit
def _exp_plateau_Gamma_hat_im(omega, tau_em, tau_plat, tau_dec):
    """
    Gamma_hat_I(omega) = int Gamma(t) sin(omega t) dt for the plateau on
    [0, tau_plat] (Birky et al., eq:Gamma_hat_exp_I).
    """
    w = jnp.asarray(omega, dtype=float)
    ce = 4.0 + (w * tau_em) ** 2
    cd = 4.0 + (w * tau_dec) ** 2
    s, c = jnp.sin(w * tau_plat), jnp.cos(w * tau_plat)
    # (1 - cos(w tau_plat)) / w = 2 sin^2(w tau_plat / 2) / w, without cancellation
    one_minus_cos_over_w = 0.5 * w * tau_plat ** 2 * jnp.sinc(w * tau_plat / (2.0 * jnp.pi)) ** 2
    return (-w * tau_em ** 2 / ce + one_minus_cos_over_w
            + (w * tau_dec ** 2 * c + 2.0 * tau_dec * s) / cd)


def _one_minus_exp_over(z):
    """(1 - exp(-z)) / z for z >= 0, smooth (and differentiable) through z = 0."""
    small = jnp.abs(z) < 1e-4
    z_safe = jnp.where(small, 1.0, z)
    return jnp.where(small, 1.0 - z / 2.0 + z ** 2 / 6.0, -jnp.expm1(-z_safe) / z_safe)


@jax.jit
def _exp_plateau_R_Gamma(lag, tau_em, tau_plat, tau_dec):
    """
    Autocorrelation R_Gamma(lag) = int Gamma(t) Gamma(t + lag) dt of the
    three-parameter exponential envelope.

    With h_em = tau_em / 2 and h_dec = tau_dec / 2 the e-folding times of Gamma:

      lag <= tau_plat:  tau_plat - lag + h_em + h_dec
                        - (h_em / 2) e^{-lag/h_em} - (h_dec / 2) e^{-lag/h_dec}
      lag >  tau_plat:  h_em e^{-x/h_em} + h_dec e^{-x/h_dec} + C(x)
                        - (h_em / 2) e^{-lag/h_em} - (h_dec / 2) e^{-lag/h_dec},

    where x = lag - tau_plat and C(x) = (e^{-x/h_dec} - e^{-x/h_em}) / (1/h_em - 1/h_dec)
    is the overlap of the rise with the decay (x e^{-x/h} when h_em = h_dec).
    R_Gamma(0) = tau_plat + (tau_em + tau_dec) / 4.
    """
    lag = jnp.abs(jnp.asarray(lag, dtype=float))
    h_em, h_dec = tau_em / 2.0, tau_dec / 2.0
    tails = -0.5 * h_em * jnp.exp(-lag / h_em) - 0.5 * h_dec * jnp.exp(-lag / h_dec)
    inner = tau_plat - lag + h_em + h_dec
    x = jnp.maximum(lag - tau_plat, 0.0)
    # C(x) factored on the slower e-folding so that nothing overflows at large x
    h_lo, h_hi = jnp.minimum(h_em, h_dec), jnp.maximum(h_em, h_dec)
    cross = jnp.exp(-x / h_hi) * x * _one_minus_exp_over((1.0 / h_lo - 1.0 / h_hi) * x)
    outer = h_em * jnp.exp(-x / h_em) + h_dec * jnp.exp(-x / h_dec) + cross
    return jnp.where(lag <= tau_plat, inner, outer) + tails


class ExponentialPlateauEnvelope(EnvelopeFunction):
    r"""
    Three-parameter exponential envelope: exponential emergence, a plateau, and
    exponential decay (Birky et al., eq:alpha_exp; cf. Aigrain et al. 2015).

    The spot radius is

        alpha(t) / alpha_max = exp((t - t1) / tau_em)    t < t1
                             = 1                          t1 <= t <= t1 + tau_plat
                             = exp(-(t - t2) / tau_dec)   t > t2 = t1 + tau_plat

    and the normalized squared envelope Gamma = alpha^2 / alpha_max^2 rises and
    decays at twice those rates.  ``Gamma(t)`` centres the plateau on t = 0; the
    kernel depends only on R_Gamma and ``|Gamma_hat|``, which do not depend on
    where the envelope sits.

    Timescale convention: tau_em and tau_dec are e-folding times of alpha, as in
    the paper.  ``ExponentialAsymmetricEnvelope`` takes e-folding times of Gamma,
    so for tau_plat = 0 this envelope equals
    ``ExponentialAsymmetricEnvelope(tau_em / 2, tau_dec / 2)``.

    Analytic results:
      Gamma_hat = Gamma_hat_R - i Gamma_hat_I with the plateau on [0, tau_plat]
        (eq:Gamma_hat_exp_R, eq:Gamma_hat_exp_I), so that
        ``|Gamma_hat|^2 = Gamma_hat_R^2 + Gamma_hat_I^2``
      R_Gamma, piecewise in lag (see ``_exp_plateau_R_Gamma``), with
        R_Gamma(0) = tau_plat + (tau_em + tau_dec) / 4

    Parameters
    ----------
    tau_em : float
        Emergence e-folding time of the spot radius [days], > 0.
    tau_plat : float
        Plateau duration [days], >= 0.
    tau_dec : float
        Decay e-folding time of the spot radius [days], > 0.
    """

    def __init__(self, tau_em: float, tau_plat: float, tau_dec: float):
        if not (tau_em > 0 and tau_dec > 0 and tau_plat >= 0):
            raise ValueError(
                "ExponentialPlateauEnvelope needs tau_em > 0, tau_dec > 0 and "
                f"tau_plat >= 0; got tau_em={tau_em}, tau_plat={tau_plat}, tau_dec={tau_dec}")
        self._tau_em = float(tau_em)
        self._tau_plat = float(tau_plat)
        self._tau_dec = float(tau_dec)

    @property
    def tau_spot(self) -> float:
        """Effective timescale: the slower of the two e-folding times."""
        return max(self._tau_em, self._tau_dec)

    @property
    def tau_em(self) -> float:
        return self._tau_em

    @property
    def tau_plat(self) -> float:
        return self._tau_plat

    @property
    def tau_dec(self) -> float:
        return self._tau_dec

    @property
    def lspot(self) -> float:
        """Plateau duration [days] (tau_plat)."""
        return self._tau_plat

    @property
    def param_dict(self) -> dict:
        return {"tau_em": self._tau_em, "tau_plat": self._tau_plat,
                "tau_dec": self._tau_dec}

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        return _exp_plateau_gamma(t + self._tau_plat / 2.0,
                                  self._tau_em, self._tau_plat, self._tau_dec)

    def Gamma_hat_sq(self, omega):
        """``|Gamma_hat|^2 = Gamma_hat_R^2 + Gamma_hat_I^2``."""
        args = (self._tau_em, self._tau_plat, self._tau_dec)
        omega = jnp.asarray(omega, dtype=float)
        return (_exp_plateau_Gamma_hat_re(omega, *args) ** 2
                + _exp_plateau_Gamma_hat_im(omega, *args) ** 2)

    def Gamma_hat(self, omega):
        """``|FT[Gamma]|(omega)`` (the transform is complex unless the envelope is even)."""
        return jnp.sqrt(self.Gamma_hat_sq(omega))

    def R_Gamma(self, lag):
        return _exp_plateau_R_Gamma(jnp.asarray(lag, dtype=float),
                                    self._tau_em, self._tau_plat, self._tau_dec)

    def r_gamma_jax(self, theta_env, lag):
        return _exp_plateau_R_Gamma(lag, theta_env[0], theta_env[1], theta_env[2])

    def support_from_bounds(self, upper_fn):
        return (upper_fn("tau_plat", self._tau_plat)
                + 3.0 * max(upper_fn("tau_em", self._tau_em),
                            upper_fn("tau_dec", self._tau_dec)))

    def kernel_support(self) -> float:
        """Plateau plus six e-folding times of Gamma on the slower side."""
        return self._tau_plat + 3.0 * max(self._tau_em, self._tau_dec)

    def sympy_Gamma(self):
        import sympy as sp
        t  = sp.Symbol('t', real=True)
        te = sp.Symbol(r'\tau_{\rm em}', positive=True)
        tp = sp.Symbol(r'\tau_{\rm plat}', nonnegative=True)
        td = sp.Symbol(r'\tau_{\rm dec}', positive=True)
        return sp.Piecewise(
            (sp.exp(2 * (t + tp / 2) / te),  t < -tp / 2),
            (sp.Integer(1),                  t <= tp / 2),
            (sp.exp(-2 * (t - tp / 2) / td), True),
        )

    def sympy_R_Gamma(self):
        import sympy as sp
        lag = sp.Symbol(r'\tau', nonnegative=True)
        te = sp.Symbol(r'\tau_{\rm em}', positive=True)
        tp = sp.Symbol(r'\tau_{\rm plat}', nonnegative=True)
        td = sp.Symbol(r'\tau_{\rm dec}', positive=True)
        he, hd = te / 2, td / 2
        x = lag - tp
        tails = -he / 2 * sp.exp(-lag / he) - hd / 2 * sp.exp(-lag / hd)
        cross = (sp.exp(-x / hd) - sp.exp(-x / he)) / (1 / he - 1 / hd)
        return sp.Piecewise(
            (tp - lag + he + hd + tails, lag <= tp),
            (he * sp.exp(-x / he) + hd * sp.exp(-x / hd) + cross + tails, True),
        )


# ── Split-normal plateau JAX helpers ─────────────────────────────────────────

# Rybicki's sampling series for Dawson's function; h = 0.25 with |n| <= 27
# reaches machine precision.
_DAWSON_H = 0.25
_DAWSON_N = np.arange(-27, 28, 2)


def _dawson(x):
    """
    Dawson's function exp(-x²) ∫_0^x exp(t²) dt.

    ``jax.scipy.special.dawsn`` is missing from older JAX releases.
    """
    x = jnp.asarray(x, dtype=float)[..., None]
    n0 = 2.0 * jnp.round(x / (2.0 * _DAWSON_H))
    z = x - n0 * _DAWSON_H
    return jnp.sum(jnp.exp(-(z - _DAWSON_N * _DAWSON_H) ** 2)
                   / (n0 + _DAWSON_N), axis=-1) / jnp.sqrt(jnp.pi)


@jax.jit
def _split_normal_Gamma_hat(omega, sigma_em, tau_plat, sigma_dec):
    """
    Cosine and sine transforms of Gamma(t) with the plateau on [0, tau_plat],
    so that Gamma_hat = cosine - i sine.

    A half Gaussian of width s contributes A = s √(π/2) exp(-s²ω²/2) to the
    cosine part and B = √2 s F(sω/√2) to the sine part (F: Dawson's function).
    """
    w = jnp.asarray(omega, dtype=float)

    def half(s):
        return (s * jnp.sqrt(jnp.pi / 2.0) * jnp.exp(-0.5 * (s * w) ** 2),
                jnp.sqrt(2.0) * s * _dawson(s * w / jnp.sqrt(2.0)))

    (a_em, b_em), (a_dec, b_dec) = half(sigma_em), half(sigma_dec)
    s, c = jnp.sin(w * tau_plat), jnp.cos(w * tau_plat)
    sin_over_w = tau_plat * jnp.sinc(w * tau_plat / jnp.pi)
    # (1 - cos(w tau_plat)) / w, without cancellation
    one_minus_cos_over_w = (0.5 * w * tau_plat ** 2
                            * jnp.sinc(w * tau_plat / (2.0 * jnp.pi)) ** 2)
    return (a_em + sin_over_w + c * a_dec - s * b_dec,
            -b_em + one_minus_cos_over_w + s * a_dec + c * b_dec)


@jax.jit
def _split_normal_R_Gamma(lag, sigma_em, tau_plat, sigma_dec):
    """
    Autocorrelation R_Gamma(lag) of the split-normal plateau envelope.

    With x = max(lag - tau_plat, 0) and S² = sigma_em² + sigma_dec², the pairs
    of segments that overlap at a given lag contribute

      plateau, plateau:  max(tau_plat - lag, 0)
      side, same side:   (√π/2) s exp(-lag²/4s²) erfc(lag/2s)
      side, plateau:     √(π/2) s [erf(lag/√2s) - erf(x/√2s)]
      rise, decay:       √(π/2) (sigma_em sigma_dec / S) exp(-x²/2S²)
                         · [erf(x sigma_dec / √2 sigma_em S)
                            + erf(x sigma_em / √2 sigma_dec S)]

    for s = sigma_em and sigma_dec.
    R_Gamma(0) = tau_plat + (√π/2)(sigma_em + sigma_dec).
    """
    erf, erfc = jax.scipy.special.erf, jax.scipy.special.erfc
    lag = jnp.abs(jnp.asarray(lag, dtype=float))
    x = jnp.maximum(lag - tau_plat, 0.0)
    root2 = jnp.sqrt(2.0)
    R = jnp.maximum(tau_plat - lag, 0.0)
    for s in (sigma_em, sigma_dec):
        R = R + s * jnp.sqrt(jnp.pi) / 2.0 * (
            jnp.exp(-(lag / (2.0 * s)) ** 2) * erfc(lag / (2.0 * s))
            + root2 * (erf(lag / (root2 * s)) - erf(x / (root2 * s))))
    S = jnp.hypot(sigma_em, sigma_dec)
    return R + (jnp.sqrt(jnp.pi / 2.0) * sigma_em * sigma_dec / S
                * jnp.exp(-0.5 * (x / S) ** 2)
                * (erf(x * sigma_dec / (root2 * sigma_em * S))
                   + erf(x * sigma_em / (root2 * sigma_dec * S))))


class SplitNormalPlateauEnvelope(EnvelopeFunction):
    r"""
    Gaussian rise, a plateau, and a Gaussian decay of a different width.

        Gamma(t) = exp(-(t - t1)² / (2 sigma_em²))     t < t1
                 = 1                                   t1 <= t <= t2 = t1 + tau_plat
                 = exp(-(t - t2)² / (2 sigma_dec²))    t > t2

    The smooth counterpart of ``ExponentialPlateauEnvelope``: Gamma and its
    first derivative are continuous.  For tau_plat = 0 it is the split normal,
    which runs from a Gaussian (equal widths) to a half-normal (one width going
    to 0), like ``SkewedGaussianEnvelope``.  ``Gamma(t)`` centres the plateau
    on t = 0.

    The widths are those of Gamma, as in ``SkewedGaussianEnvelope``.  The spot
    radius alpha = sqrt(Gamma) has the same shape with widths √2 times larger.

    A light curve depends on R_Gamma only, which is unchanged when sigma_em and
    sigma_dec are swapped, so a fit needs sigma_em <= sigma_dec (or the reverse)
    to have a single solution.

    Analytic results: see ``_split_normal_R_Gamma`` and
    ``_split_normal_Gamma_hat``.

    Parameters
    ----------
    sigma_em : float
        Width of the Gaussian rise of Gamma [days], > 0.
    tau_plat : float
        Plateau duration [days], >= 0.
    sigma_dec : float
        Width of the Gaussian decay of Gamma [days], > 0.
    """

    def __init__(self, sigma_em: float, tau_plat: float, sigma_dec: float):
        if not (sigma_em > 0 and sigma_dec > 0 and tau_plat >= 0):
            raise ValueError(
                "SplitNormalPlateauEnvelope needs sigma_em > 0, sigma_dec > 0 "
                f"and tau_plat >= 0; got sigma_em={sigma_em}, "
                f"tau_plat={tau_plat}, sigma_dec={sigma_dec}")
        self._sigma_em = float(sigma_em)
        self._tau_plat = float(tau_plat)
        self._sigma_dec = float(sigma_dec)

    @property
    def tau_spot(self) -> float:
        """Effective timescale: the larger of the two widths."""
        return max(self._sigma_em, self._sigma_dec)

    @property
    def sigma_em(self) -> float:
        return self._sigma_em

    @property
    def tau_plat(self) -> float:
        return self._tau_plat

    @property
    def sigma_dec(self) -> float:
        return self._sigma_dec

    @property
    def lspot(self) -> float:
        """Plateau duration [days] (tau_plat)."""
        return self._tau_plat

    @property
    def param_dict(self) -> dict:
        return {"sigma_em": self._sigma_em, "tau_plat": self._tau_plat,
                "sigma_dec": self._sigma_dec}

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        half = self._tau_plat / 2.0
        rise = jnp.minimum(t + half, 0.0) / self._sigma_em
        decay = jnp.maximum(t - half, 0.0) / self._sigma_dec
        return jnp.exp(-0.5 * (rise ** 2 + decay ** 2))

    def Gamma_hat_sq(self, omega):
        re, im = _split_normal_Gamma_hat(
            omega, self._sigma_em, self._tau_plat, self._sigma_dec)
        return re ** 2 + im ** 2

    def Gamma_hat(self, omega):
        """``|FT[Gamma]|(omega)`` (the transform is complex unless the envelope is even)."""
        return jnp.sqrt(self.Gamma_hat_sq(omega))

    def R_Gamma(self, lag):
        return _split_normal_R_Gamma(
            lag, self._sigma_em, self._tau_plat, self._sigma_dec)

    def r_gamma_jax(self, theta_env, lag):
        return _split_normal_R_Gamma(lag, theta_env[0], theta_env[1], theta_env[2])

    def support_from_bounds(self, upper_fn):
        return (upper_fn("tau_plat", self._tau_plat)
                + 4.0 * np.hypot(upper_fn("sigma_em", self._sigma_em),
                                 upper_fn("sigma_dec", self._sigma_dec)))

    def kernel_support(self) -> float:
        """Plateau plus four widths of the rise-decay overlap, exp(-8) of its peak."""
        return self._tau_plat + 4.0 * float(np.hypot(self._sigma_em, self._sigma_dec))


# ── Recurring split-normal JAX helpers ───────────────────────────────────────

def _split_normal_gamma(t, sigma_em, tau_plat, sigma_dec):
    """Split-normal plateau envelope with the plateau centred on t = 0."""
    half = tau_plat / 2.0
    rise = jnp.minimum(t + half, 0.0) / sigma_em
    decay = jnp.maximum(t - half, 0.0) / sigma_dec
    return jnp.exp(-0.5 * (rise ** 2 + decay ** 2))


def _recurrence_weights(a_rec, n_gen):
    """
    Weights c_d of the generation pairs d = k' - k apart, d = 0 .. n_gen - 1:

        c_d = sum_{k=0}^{n_gen-1-d} a^k a^(k+d) = a^d sum_{j=0}^{n_gen-1-d} a^(2j).

    Written as a sum (n_gen is static) so a_rec = 1 needs no special case.
    """
    return [a_rec ** d * sum(a_rec ** (2 * j) for j in range(n_gen - d))
            for d in range(n_gen)]


@partial(jax.jit, static_argnames=("n_gen",))
def _recurring_split_normal_R_Gamma(lag, sigma_em, tau_plat, sigma_dec,
                                    t_rec, a_rec, n_gen):
    """
    Autocorrelation of n_gen split-normal generations t_rec apart, generation
    k scaled by a_rec^k:

        R(lag) = c_0 R_sn(lag) + sum_{d=1}^{n_gen-1} c_d [R_sn(lag - d t_rec)
                                                        + R_sn(lag + d t_rec)]

    with R_sn the single split-normal autocorrelation and c_d from
    ``_recurrence_weights``.
    """
    lag = jnp.abs(jnp.asarray(lag, dtype=float))
    c = _recurrence_weights(a_rec, n_gen)
    R = c[0] * _split_normal_R_Gamma(lag, sigma_em, tau_plat, sigma_dec)
    for d in range(1, n_gen):
        R = R + c[d] * (
            _split_normal_R_Gamma(lag - d * t_rec, sigma_em, tau_plat, sigma_dec)
            + _split_normal_R_Gamma(lag + d * t_rec, sigma_em, tau_plat, sigma_dec))
    return R


class RecurringSplitNormalEnvelope(EnvelopeFunction):
    r"""
    A spot that re-emerges at the same longitude: ``n_gen`` split-normal
    generations, ``t_rec`` apart, each ``a_rec`` times the area of the one
    before.

    .. math::
        \Gamma(t) = \sum_{k=0}^{N-1} a^k\,\Gamma_{\rm sn}(t - k\,t_{\rm rec})

    where :math:`\Gamma_{\rm sn}` is ``SplitNormalPlateauEnvelope``
    (``sigma_em``, ``tau_plat``, ``sigma_dec``).  The generations share one
    longitude, so they stay in phase and their cross terms add to the
    autocorrelation:

    .. math::
        R_\Gamma(\tau) = \sum_{d=-(N-1)}^{N-1} c_{|d|}\,
                         R_{\rm sn}(\tau - d\,t_{\rm rec}),\qquad
        c_d = a^d \sum_{j=0}^{N-1-d} a^{2j},

    with :math:`R_{\rm sn}` the analytic split-normal autocorrelation.  It has
    bumps at :math:`\tau = d\,t_{\rm rec}` whose heights fall as
    :math:`c_d`.  The power spectrum is
    :math:`|\hat\Gamma_{\rm sn}(\omega)|^2\,|\sum_k a^k e^{-i\omega k t_{\rm rec}}|^2`.

    This is the split-normal counterpart of ``DoubleTrapezoidEnvelope``
    (``n_gen = 2``, ``a_rec = 1``), with two differences: Gamma is the spot
    area, as in ``SplitNormalPlateauEnvelope``, so the generations' areas add
    before the autocorrelation is taken; and Gamma is not rescaled, so its
    peak exceeds 1 where generations overlap (``t_rec`` shorter than about
    ``tau_plat + 2 (sigma_em + sigma_dec)``).  ``sigma_k`` then counts spot
    complexes (first emergences), each contributing all of its generations.

    For many generations the weights approach :math:`c_d\propto a^{|d|}`,
    the same as for a spot that re-emerges with probability ``a_rec`` after
    each generation, so ``a_rec`` can also be read as a recurrence
    probability.

    ``Gamma(t)`` centres the train on t = 0: generation k has its plateau
    centred on :math:`(k - (N-1)/2)\,t_{\rm rec}`.

    Parameters
    ----------
    sigma_em : float
        Width of the Gaussian rise of each generation [days], > 0.
    tau_plat : float
        Plateau duration of each generation [days], >= 0.
    sigma_dec : float
        Width of the Gaussian decay of each generation [days], > 0.
    t_rec : float
        Recurrence time, from one generation to the next (plateau start to
        plateau start) [days], > 0.  The quiescent time between plateaus is
        ``t_rec - tau_plat``.
    a_rec : float, optional
        Area of each generation relative to the previous one, in [0, 1].
        Default 1 (equal generations); 0 leaves a single split normal.
    n_gen : int, optional
        Number of generations, >= 2 (default 2).  Fixed, not fitted; it sets
        the kernel support, ``(n_gen - 1) t_rec`` plus one generation.
    """

    def __init__(self, sigma_em: float, tau_plat: float, sigma_dec: float,
                 t_rec: float, a_rec: float = 1.0, n_gen: int = 2):
        n = int(round(float(n_gen)))
        if not (sigma_em > 0 and sigma_dec > 0 and tau_plat >= 0 and t_rec > 0
                and 0.0 <= a_rec <= 1.0 and n >= 2 and n == float(n_gen)):
            raise ValueError(
                "RecurringSplitNormalEnvelope needs sigma_em > 0, sigma_dec > 0, "
                "tau_plat >= 0, t_rec > 0, 0 <= a_rec <= 1 and an integer "
                f"n_gen >= 2; got sigma_em={sigma_em}, tau_plat={tau_plat}, "
                f"sigma_dec={sigma_dec}, t_rec={t_rec}, a_rec={a_rec}, "
                f"n_gen={n_gen}")
        self._sigma_em = float(sigma_em)
        self._tau_plat = float(tau_plat)
        self._sigma_dec = float(sigma_dec)
        self._t_rec = float(t_rec)
        self._a_rec = float(a_rec)
        self._n_gen = n

    @property
    def tau_spot(self) -> float:
        """Effective timescale of one generation: the larger of the two widths."""
        return max(self._sigma_em, self._sigma_dec)

    @property
    def sigma_em(self) -> float:
        return self._sigma_em

    @property
    def tau_plat(self) -> float:
        return self._tau_plat

    @property
    def sigma_dec(self) -> float:
        return self._sigma_dec

    @property
    def t_rec(self) -> float:
        return self._t_rec

    @property
    def a_rec(self) -> float:
        return self._a_rec

    @property
    def n_gen(self) -> int:
        return self._n_gen

    @property
    def lspot(self) -> float:
        """Plateau duration of one generation [days] (tau_plat)."""
        return self._tau_plat

    @property
    def param_dict(self) -> dict:
        return {"sigma_em": self._sigma_em, "tau_plat": self._tau_plat,
                "sigma_dec": self._sigma_dec, "t_rec": self._t_rec,
                "a_rec": self._a_rec}

    @property
    def io_attrs(self) -> dict:
        """Constructor state beyond param_dict, saved by ``save_gp``."""
        return {"n_gen": float(self._n_gen)}

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        mid = 0.5 * (self._n_gen - 1)
        return sum(self._a_rec ** k * _split_normal_gamma(
                       t - (k - mid) * self._t_rec,
                       self._sigma_em, self._tau_plat, self._sigma_dec)
                   for k in range(self._n_gen))

    def Gamma_hat_sq(self, omega):
        w = jnp.asarray(omega, dtype=float)
        re, im = _split_normal_Gamma_hat(
            w, self._sigma_em, self._tau_plat, self._sigma_dec)
        k = np.arange(self._n_gen)
        amp = self._a_rec ** k
        phase = w[..., None] * (k * self._t_rec)
        comb = (jnp.sum(amp * jnp.cos(phase), axis=-1) ** 2
                + jnp.sum(amp * jnp.sin(phase), axis=-1) ** 2)
        return (re ** 2 + im ** 2) * comb

    def Gamma_hat(self, omega):
        """``|FT[Gamma]|(omega)``."""
        return jnp.sqrt(self.Gamma_hat_sq(omega))

    def R_Gamma(self, lag):
        return _recurring_split_normal_R_Gamma(
            lag, self._sigma_em, self._tau_plat, self._sigma_dec,
            self._t_rec, self._a_rec, n_gen=self._n_gen)

    def r_gamma_jax(self, theta_env, lag):
        return _recurring_split_normal_R_Gamma(
            lag, theta_env[0], theta_env[1], theta_env[2], theta_env[3],
            theta_env[4], n_gen=self._n_gen)

    def support_from_bounds(self, upper_fn):
        return ((self._n_gen - 1) * upper_fn("t_rec", self._t_rec)
                + upper_fn("tau_plat", self._tau_plat)
                + 4.0 * np.hypot(upper_fn("sigma_em", self._sigma_em),
                                 upper_fn("sigma_dec", self._sigma_dec)))

    def kernel_support(self) -> float:
        """Last generation's lag plus one generation's support."""
        return ((self._n_gen - 1) * self._t_rec + self._tau_plat
                + 4.0 * float(np.hypot(self._sigma_em, self._sigma_dec)))


# ── Logistic plateau JAX helper ──────────────────────────────────────────────

_LOGISTIC_N_QUAD = 4096
_LOGISTIC_EXTENT = 12.0


@jax.jit
def _logistic_gamma(t, half, tau, inv_peak):
    return (jax.nn.sigmoid((t + half) / tau)
            * jax.nn.sigmoid((half - t) / tau) * inv_peak)


@jax.jit
def _logistic_R_Gamma_jax(lag, lspot, tau_spot):
    half = lspot / 2.0
    extent = half + _LOGISTIC_EXTENT * tau_spot
    n = _LOGISTIC_N_QUAD
    t_grid = jnp.linspace(-extent, extent, n)
    dt = t_grid[1] - t_grid[0]

    inv_peak = 1.0 / jax.nn.sigmoid(half / tau_spot) ** 2
    gamma_t = _logistic_gamma(t_grid, half, tau_spot, inv_peak)

    n_fft = 2 * n
    G_fft = jnp.fft.rfft(gamma_t, n=n_fft)
    R_raw = jnp.fft.irfft(jnp.abs(G_fft) ** 2, n=n_fft)[:n] * dt
    lag_grid = jnp.arange(n) * dt

    return jnp.interp(jnp.abs(lag), lag_grid, R_raw)


class LogisticPlateauEnvelope(EnvelopeFunction):
    r"""
    Smooth (C-infinity) envelope with logistic rise, plateau, and logistic decay.

    .. math::
        \Gamma(t) = \frac{\sigma\!\bigl((t + \ell/2)/\tau\bigr)\;
                          \sigma\!\bigl((\ell/2 - t)/\tau\bigr)}
                         {\sigma(\ell/2\tau)^2}

    where :math:`\sigma(x) = 1/(1 + e^{-x})`.  The normalization ensures
    :math:`\Gamma(0) = 1`.  For :math:`\ell \gg \tau` this approaches the
    symmetric trapezoid; for :math:`\ell = 0` it reduces to a bell-shaped
    bump.  Unlike the trapezoid, all derivatives exist, which avoids the
    spectral ringing associated with the kink at the ramp--plateau boundary.

    Parameters
    ----------
    lspot : float
        Plateau duration [days].
    tau_spot : float
        Logistic ramp timescale [days].  Smaller values give sharper
        transitions; ``tau_spot`` plays the same role as the linear ramp
        width in the trapezoid envelope.
    """

    def __init__(self, lspot: float, tau_spot: float):
        self._lspot = float(lspot)
        self._tau_spot = float(tau_spot)

    @property
    def tau_spot(self) -> float:
        return self._tau_spot

    @property
    def lspot(self) -> float:
        return self._lspot

    @property
    def param_dict(self) -> dict:
        return {"lspot": self._lspot, "tau_spot": self._tau_spot}

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        half = self._lspot / 2.0
        tau = self._tau_spot
        inv_peak = 1.0 / jax.nn.sigmoid(half / tau) ** 2
        return _logistic_gamma(t, half, tau, inv_peak)

    def _ensure_numerical_grids(self):
        if not hasattr(self, '_num_R_lag_grid'):
            half_width = self._lspot / 2.0 + _LOGISTIC_EXTENT * self._tau_spot
            env_func = lambda t_arr: np.asarray(
                self.Gamma(jnp.array(t_arr)), dtype=np.float64)
            self._num_R_lag_grid, self._num_R_vals = \
                compute_R_Gamma_numerical(env_func, half_width, extent=1.0)
            self._num_Gh_omega_grid, self._num_Gh_sq_vals = \
                _compute_Gamma_hat_sq_numerical(env_func, half_width, extent=1.0)

    def r_gamma_jax(self, theta_env, lag):
        return _logistic_R_Gamma_jax(lag, theta_env[0], theta_env[1])

    def support_from_bounds(self, upper_fn):
        return (upper_fn("lspot", self._lspot)
                + 6.0 * upper_fn("tau_spot", self._tau_spot))

    def kernel_support(self) -> float:
        return self._lspot + 6.0 * self._tau_spot


_MODGAMMA_N_QUAD = 4096
_MODGAMMA_EXTENT = 12.0


@jax.jit
def _modulated_gamma_envelope(t, alpha, tau, a, omega):
    safe_t = jnp.maximum(t, 0.0)
    base = jnp.power(safe_t / tau, alpha) * jnp.exp(-safe_t / tau)
    modulated = base * (1.0 + a * jnp.cos(omega * t))
    return jnp.where(t > 0, modulated, 0.0)


@jax.jit
def _modulated_gamma_R_Gamma_jax(lag, alpha, tau, a, omega):
    extent = _MODGAMMA_EXTENT * tau
    n = _MODGAMMA_N_QUAD
    t_grid = jnp.linspace(-extent, extent, n)
    dt = t_grid[1] - t_grid[0]

    raw = _modulated_gamma_envelope(t_grid, alpha, tau, a, omega)
    peak = jnp.max(raw)
    peak = jnp.where(peak > 1e-30, peak, 1.0)
    gamma_t = raw / peak

    n_fft = 2 * n
    G_fft = jnp.fft.rfft(gamma_t, n=n_fft)
    R_raw = jnp.fft.irfft(jnp.abs(G_fft) ** 2, n=n_fft)[:n] * dt
    lag_grid = jnp.arange(n) * dt

    return jnp.interp(jnp.abs(lag), lag_grid, R_raw)


class ModulatedGammaEnvelope(EnvelopeFunction):
    r"""
    One-sided gamma envelope with periodic cosine modulation.

    .. math::
        \Gamma(t) \propto \left(\frac{t}{\tau}\right)^{\!\alpha}
                          \exp\!\left(-\frac{t}{\tau}\right)
                          \bigl[1 + a\,\cos(\omega\,t)\bigr]

    for :math:`t > 0`, and zero otherwise.  Normalized so that the peak
    equals 1.  The base gamma shape rises from zero, peaks at
    :math:`t = \alpha\,\tau`, and decays exponentially; the cosine
    modulation adds oscillatory structure within the envelope.
    Positivity requires :math:`|a| < 1`.

    The autocorrelation :math:`R_\Gamma` and Fourier transform are
    computed numerically via FFT.

    Parameters
    ----------
    alpha : float
        Rise exponent (dimensionless).  Controls the sharpness of the
        initial rise: larger values give a sharper peak.  Must be > 0.
    tau : float
        Decay timescale [days].
    a : float
        Modulation depth (dimensionless).  Must satisfy ``|a| < 1`` for
        the envelope to remain non-negative.
    omega : float
        Modulation angular frequency [rad/day].  A period of
        :math:`2\pi/\omega` days.
    """

    def __init__(self, alpha: float, tau: float, a: float = 0.0,
                 omega: float = 0.0):
        self._alpha = float(alpha)
        self._tau = float(tau)
        if abs(float(a)) >= 1.0:
            raise ValueError(
                f"ModulatedGammaEnvelope: |a|={abs(float(a)):.3f} >= 1 "
                f"violates the positivity constraint. Require |a| < 1.")
        self._a = float(a)
        self._omega = float(omega)

        # Precompute the normalization peak on a fine one-sided grid
        t_fine = np.linspace(0, _MODGAMMA_EXTENT * self._tau, 8192)
        raw = np.asarray(_modulated_gamma_envelope(
            jnp.array(t_fine), self._alpha, self._tau, self._a, self._omega))
        self._peak = float(np.max(raw))
        if self._peak <= 0:
            self._peak = 1.0

    @property
    def tau_spot(self) -> float:
        return self._tau

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def a(self) -> float:
        return self._a

    @property
    def omega(self) -> float:
        return self._omega

    @property
    def lspot(self) -> float:
        return 0.0

    @property
    def param_dict(self) -> dict:
        return {
            "alpha_env": self._alpha,
            "tau_spot": self._tau,
            "a_mod": self._a,
            "omega_mod": self._omega,
        }

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        raw = _modulated_gamma_envelope(t, self._alpha, self._tau,
                                        self._a, self._omega)
        return raw / self._peak

    def r_gamma_jax(self, theta_env, lag):
        alpha = theta_env[0]
        tau = theta_env[1]
        a = theta_env[2]
        omega = theta_env[3]
        return _modulated_gamma_R_Gamma_jax(lag, alpha, tau, a, omega)

    def support_from_bounds(self, upper_fn):
        return 6.0 * upper_fn("tau_spot", self._tau) * (
            1.0 + upper_fn("alpha_env", self._alpha))

    def kernel_support(self) -> float:
        return 6.0 * self._tau * (1.0 + self._alpha)


class DoubleTrapezoidEnvelope(EnvelopeFunction):
    r"""
    Two symmetric trapezoids in sequence, modeling an active-longitude
    spot complex that produces two generations of spots separated by a
    quiescent gap.

    .. math::
        \Gamma(t) = \Gamma_1(t + \Delta/2) + \Gamma_1(t - \Delta/2)

    where :math:`\Gamma_1` is a symmetric trapezoid with plateau
    ``lspot`` and ramps ``tau_spot``, and :math:`\Delta` =
    ``lspot + 2 \tau_{\rm spot} + t_gap`` is the center-to-center
    separation.  The envelope is normalized so that its peak equals 1
    (for non-overlapping sub-pulses the peak is already 1; for
    overlapping ones the sum is rescaled).

    The autocorrelation is:

    .. math::
        R_\Gamma(\tau) = 2\,R_1(\tau)
                       + R_1(\tau - \Delta)
                       + R_1(\tau + \Delta)

    which is non-monotonic: it dips between the two sub-pulses and
    recovers at :math:`\tau \approx \Delta`, reproducing the ACF
    envelope shape observed in stars with persistent active longitudes.

    Parameters
    ----------
    lspot : float
        Plateau duration of each sub-pulse [days].
    tau_spot : float
        Rise/decay timescale of each sub-pulse [days].
    t_gap : float
        Quiescent gap between the end of the first sub-pulse and the
        start of the second [days].  Zero means the decay of the first
        meets the rise of the second with no gap.
    """

    def __init__(self, lspot: float, tau_spot: float, t_gap: float = 0.0):
        self._lspot = float(lspot)
        self._tau_spot = float(tau_spot)
        self._t_gap = float(t_gap)
        sub_duration = self._lspot + 2.0 * self._tau_spot
        self._delta = sub_duration + self._t_gap
        self._ensure_numerical_grids()

    @property
    def tau_spot(self) -> float:
        return self._tau_spot

    @property
    def lspot(self) -> float:
        return self._lspot

    @property
    def t_gap(self) -> float:
        return self._t_gap

    @property
    def delta(self) -> float:
        """Center-to-center separation of the two sub-pulses."""
        return self._delta

    @property
    def param_dict(self) -> dict:
        return {"lspot": self._lspot, "tau_spot": self._tau_spot,
                "t_gap": self._t_gap}

    def _single_trapezoid(self, t):
        half = self._lspot / 2.0
        tau = self._tau_spot
        return jnp.where(
            t < -(half + tau), 0.0,
            jnp.where(
                t < -half, (t + half + tau) / tau,
                jnp.where(
                    t <= half, 1.0,
                    jnp.where(
                        t < half + tau, (half + tau - t) / tau,
                        0.0))))

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        half_delta = self._delta / 2.0
        raw = self._single_trapezoid(t + half_delta) + \
              self._single_trapezoid(t - half_delta)
        peak = jnp.max(raw) if raw.ndim > 0 else raw
        peak = jnp.where(peak > 1e-30, peak, 1.0)
        return raw / peak

    def kernel_support(self) -> float:
        return self._delta + self._lspot + 2.0 * self._tau_spot

    def r_gamma_jax(self, theta_env, lag):
        lspot = theta_env[0]
        tau_spot = theta_env[1]
        t_gap = theta_env[2]
        return _double_trap_asym_R_Gamma_jax(
            lag, lspot, tau_spot, lspot, tau_spot, t_gap)

    def support_from_bounds(self, upper_fn):
        return (upper_fn("lspot", self._lspot)
                + 2.0 * upper_fn("tau_spot", self._tau_spot)
                + upper_fn("t_gap", self._t_gap)
                + upper_fn("lspot", self._lspot)
                + 2.0 * upper_fn("tau_spot", self._tau_spot))


_DOUBLE_TRAP_ASYM_N = 4096
_DOUBLE_TRAP_ASYM_EXTENT = 3.0


@jax.jit
def _single_trap_jax(t, half, tau):
    return jnp.where(
        t < -(half + tau), 0.0,
        jnp.where(
            t < -half, (t + half + tau) / tau,
            jnp.where(
                t <= half, 1.0,
                jnp.where(
                    t < half + tau, (half + tau - t) / tau,
                    0.0))))


@jax.jit
def _double_trap_asym_R_Gamma_jax(lag, lspot1, tau_spot1, lspot2, tau_spot2, t_gap):
    sub1 = lspot1 + 2.0 * tau_spot1
    sub2 = lspot2 + 2.0 * tau_spot2
    delta = sub1 / 2.0 + t_gap + sub2 / 2.0
    half_delta = delta / 2.0

    extent = _DOUBLE_TRAP_ASYM_EXTENT * (delta + jnp.maximum(sub1, sub2))
    n = _DOUBLE_TRAP_ASYM_N
    t_grid = jnp.linspace(-extent, extent, n)
    dt = t_grid[1] - t_grid[0]

    raw = (_single_trap_jax(t_grid + half_delta, lspot1 / 2.0, tau_spot1)
           + _single_trap_jax(t_grid - half_delta, lspot2 / 2.0, tau_spot2))
    peak = jnp.max(raw)
    peak = jnp.where(peak > 1e-30, peak, 1.0)
    gamma_t = raw / peak

    n_fft = 2 * n
    G_fft = jnp.fft.rfft(gamma_t, n=n_fft)
    R_raw = jnp.fft.irfft(jnp.abs(G_fft) ** 2, n=n_fft)[:n] * dt
    lag_grid = jnp.arange(n) * dt

    return jnp.interp(jnp.abs(lag), lag_grid, R_raw)


class DoubleTrapezoidAsymmetricEnvelope(EnvelopeFunction):
    r"""
    Two symmetric trapezoids in sequence with independent shape parameters,
    modeling an active-longitude spot complex where the two generations of
    spots have different lifetimes and rise/decay timescales.

    .. math::
        \Gamma(t) = \Gamma_1(t + \Delta/2) + \Gamma_2(t - \Delta/2)

    where :math:`\Gamma_1` is a symmetric trapezoid with plateau ``lspot1``
    and ramps ``tau_spot1``, :math:`\Gamma_2` has plateau ``lspot2`` and
    ramps ``tau_spot2``, and

    .. math::
        \Delta = \tfrac{1}{2}(\ell_1 + 2\tau_1) + t_{\rm gap}
               + \tfrac{1}{2}(\ell_2 + 2\tau_2)

    is the center-to-center separation.  The envelope is normalized so
    that its peak equals 1.

    Because the two sub-pulses have different shapes, the autocorrelation
    is computed numerically via FFT (inherited from the base class).

    Parameters
    ----------
    lspot1 : float
        Plateau duration of the first sub-pulse [days].
    tau_spot1 : float
        Rise/decay timescale of the first sub-pulse [days].
    lspot2 : float
        Plateau duration of the second sub-pulse [days].
    tau_spot2 : float
        Rise/decay timescale of the second sub-pulse [days].
    t_gap : float
        Quiescent gap between the end of the first sub-pulse and the
        start of the second [days].
    """

    def __init__(self, lspot1: float, tau_spot1: float,
                 lspot2: float, tau_spot2: float, t_gap: float = 0.0):
        self._lspot1 = float(lspot1)
        self._tau_spot1 = float(tau_spot1)
        self._lspot2 = float(lspot2)
        self._tau_spot2 = float(tau_spot2)
        self._t_gap = float(t_gap)
        sub1 = self._lspot1 + 2.0 * self._tau_spot1
        sub2 = self._lspot2 + 2.0 * self._tau_spot2
        self._delta = sub1 / 2.0 + self._t_gap + sub2 / 2.0
        self._ensure_numerical_grids()

    @property
    def tau_spot(self) -> float:
        return max(self._tau_spot1, self._tau_spot2)

    @property
    def lspot1(self) -> float:
        return self._lspot1

    @property
    def tau_spot1(self) -> float:
        return self._tau_spot1

    @property
    def lspot2(self) -> float:
        return self._lspot2

    @property
    def tau_spot2(self) -> float:
        return self._tau_spot2

    @property
    def t_gap(self) -> float:
        return self._t_gap

    @property
    def delta(self) -> float:
        """Center-to-center separation of the two sub-pulses."""
        return self._delta

    @property
    def param_dict(self) -> dict:
        return {"lspot1": self._lspot1, "tau_spot1": self._tau_spot1,
                "lspot2": self._lspot2, "tau_spot2": self._tau_spot2,
                "t_gap": self._t_gap}

    def _single_trapezoid(self, t, half, tau):
        return jnp.where(
            t < -(half + tau), 0.0,
            jnp.where(
                t < -half, (t + half + tau) / tau,
                jnp.where(
                    t <= half, 1.0,
                    jnp.where(
                        t < half + tau, (half + tau - t) / tau,
                        0.0))))

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        half_delta = self._delta / 2.0
        raw = (self._single_trapezoid(t + half_delta,
                                      self._lspot1 / 2.0, self._tau_spot1)
               + self._single_trapezoid(t - half_delta,
                                        self._lspot2 / 2.0, self._tau_spot2))
        peak = jnp.max(raw) if raw.ndim > 0 else raw
        peak = jnp.where(peak > 1e-30, peak, 1.0)
        return raw / peak

    def r_gamma_jax(self, theta_env, lag):
        lspot1 = theta_env[0]
        tau_spot1 = theta_env[1]
        lspot2 = theta_env[2]
        tau_spot2 = theta_env[3]
        t_gap = theta_env[4]
        return _double_trap_asym_R_Gamma_jax(
            lag, lspot1, tau_spot1, lspot2, tau_spot2, t_gap)

    def kernel_support(self) -> float:
        sub1 = self._lspot1 + 2.0 * self._tau_spot1
        sub2 = self._lspot2 + 2.0 * self._tau_spot2
        return self._delta + max(sub1, sub2)

    def support_from_bounds(self, upper_fn):
        sub1 = (upper_fn("lspot1", self._lspot1)
                + 2.0 * upper_fn("tau_spot1", self._tau_spot1))
        sub2 = (upper_fn("lspot2", self._lspot2)
                + 2.0 * upper_fn("tau_spot2", self._tau_spot2))
        gap = upper_fn("t_gap", self._t_gap)
        return sub1 / 2.0 + gap + sub2 / 2.0 + max(sub1, sub2)


@jax.jit
def _triple_trap_asym_R_Gamma_jax(lag, lspot1, tau1, lspot2, tau2,
                                   lspot3, tau3, t_gap12, t_gap23):
    sub1 = lspot1 + 2.0 * tau1
    sub2 = lspot2 + 2.0 * tau2
    sub3 = lspot3 + 2.0 * tau3
    sep12 = sub1 / 2.0 + t_gap12 + sub2 / 2.0
    sep23 = sub2 / 2.0 + t_gap23 + sub3 / 2.0
    total_span = sub1 / 2.0 + t_gap12 + sub2 + t_gap23 + sub3 / 2.0
    center = total_span / 2.0
    c1 = sub1 / 2.0 - center
    c2 = c1 + sep12
    c3 = c2 + sep23

    max_sub = jnp.maximum(sub1, jnp.maximum(sub2, sub3))
    extent = _DOUBLE_TRAP_ASYM_EXTENT * (total_span + max_sub)
    n = _DOUBLE_TRAP_ASYM_N
    t_grid = jnp.linspace(-extent, extent, n)
    dt = t_grid[1] - t_grid[0]

    raw = (_single_trap_jax(t_grid - c1, lspot1 / 2.0, tau1)
           + _single_trap_jax(t_grid - c2, lspot2 / 2.0, tau2)
           + _single_trap_jax(t_grid - c3, lspot3 / 2.0, tau3))
    peak = jnp.max(raw)
    peak = jnp.where(peak > 1e-30, peak, 1.0)
    gamma_t = raw / peak

    n_fft = 2 * n
    G_fft = jnp.fft.rfft(gamma_t, n=n_fft)
    R_raw = jnp.fft.irfft(jnp.abs(G_fft) ** 2, n=n_fft)[:n] * dt
    lag_grid = jnp.arange(n) * dt

    return jnp.interp(jnp.abs(lag), lag_grid, R_raw)


class TripleTrapezoidAsymmetricEnvelope(EnvelopeFunction):
    r"""
    Three symmetric trapezoids in sequence with independent shape
    parameters, modeling an active-longitude spot complex that produces
    three generations of spots separated by quiescent gaps.

    .. math::
        \Gamma(t) = \Gamma_1(t - c_1) + \Gamma_2(t - c_2)
                   + \Gamma_3(t - c_3)

    where each :math:`\Gamma_i` is a symmetric trapezoid with plateau
    ``lspot_i`` and ramps ``tau_spot_i``, and the centers
    :math:`c_1 < c_2 < c_3` are determined by the sub-pulse widths and
    inter-pulse gaps.  The envelope is normalized so that its peak
    equals 1.

    The autocorrelation is computed numerically via FFT.

    Parameters
    ----------
    lspot1 : float
        Plateau duration of the first sub-pulse [days].
    tau_spot1 : float
        Rise/decay timescale of the first sub-pulse [days].
    lspot2 : float
        Plateau duration of the second sub-pulse [days].
    tau_spot2 : float
        Rise/decay timescale of the second sub-pulse [days].
    lspot3 : float
        Plateau duration of the third sub-pulse [days].
    tau_spot3 : float
        Rise/decay timescale of the third sub-pulse [days].
    t_gap12 : float
        Quiescent gap between the first and second sub-pulses [days].
    t_gap23 : float
        Quiescent gap between the second and third sub-pulses [days].
    """

    def __init__(self, lspot1: float, tau_spot1: float,
                 lspot2: float, tau_spot2: float,
                 lspot3: float, tau_spot3: float,
                 t_gap12: float = 0.0, t_gap23: float = 0.0):
        self._lspot1 = float(lspot1)
        self._tau_spot1 = float(tau_spot1)
        self._lspot2 = float(lspot2)
        self._tau_spot2 = float(tau_spot2)
        self._lspot3 = float(lspot3)
        self._tau_spot3 = float(tau_spot3)
        self._t_gap12 = float(t_gap12)
        self._t_gap23 = float(t_gap23)
        self._ensure_numerical_grids()

    @property
    def tau_spot(self) -> float:
        return max(self._tau_spot1, self._tau_spot2, self._tau_spot3)

    @property
    def param_dict(self) -> dict:
        return {
            "lspot1": self._lspot1, "tau_spot1": self._tau_spot1,
            "lspot2": self._lspot2, "tau_spot2": self._tau_spot2,
            "lspot3": self._lspot3, "tau_spot3": self._tau_spot3,
            "t_gap12": self._t_gap12, "t_gap23": self._t_gap23,
        }

    def _sub_centers(self):
        sub1 = self._lspot1 + 2.0 * self._tau_spot1
        sub2 = self._lspot2 + 2.0 * self._tau_spot2
        sub3 = self._lspot3 + 2.0 * self._tau_spot3
        total = sub1 / 2.0 + self._t_gap12 + sub2 + self._t_gap23 + sub3 / 2.0
        center = total / 2.0
        c1 = sub1 / 2.0 - center
        c2 = c1 + sub1 / 2.0 + self._t_gap12 + sub2 / 2.0
        c3 = c2 + sub2 / 2.0 + self._t_gap23 + sub3 / 2.0
        return c1, c2, c3

    def Gamma(self, t):
        t = jnp.asarray(t, dtype=float)
        c1, c2, c3 = self._sub_centers()
        raw = (_single_trap_jax(t - c1, self._lspot1 / 2.0, self._tau_spot1)
               + _single_trap_jax(t - c2, self._lspot2 / 2.0, self._tau_spot2)
               + _single_trap_jax(t - c3, self._lspot3 / 2.0, self._tau_spot3))
        peak = jnp.max(raw) if raw.ndim > 0 else raw
        peak = jnp.where(peak > 1e-30, peak, 1.0)
        return raw / peak

    def r_gamma_jax(self, theta_env, lag):
        return _triple_trap_asym_R_Gamma_jax(
            lag,
            theta_env[0], theta_env[1],
            theta_env[2], theta_env[3],
            theta_env[4], theta_env[5],
            theta_env[6], theta_env[7])

    def kernel_support(self) -> float:
        sub1 = self._lspot1 + 2.0 * self._tau_spot1
        sub2 = self._lspot2 + 2.0 * self._tau_spot2
        sub3 = self._lspot3 + 2.0 * self._tau_spot3
        total = sub1 / 2.0 + self._t_gap12 + sub2 + self._t_gap23 + sub3 / 2.0
        return total + max(sub1, sub2, sub3)

    def support_from_bounds(self, upper_fn):
        sub1 = (upper_fn("lspot1", self._lspot1)
                + 2.0 * upper_fn("tau_spot1", self._tau_spot1))
        sub2 = (upper_fn("lspot2", self._lspot2)
                + 2.0 * upper_fn("tau_spot2", self._tau_spot2))
        sub3 = (upper_fn("lspot3", self._lspot3)
                + 2.0 * upper_fn("tau_spot3", self._tau_spot3))
        gap12 = upper_fn("t_gap12", self._t_gap12)
        gap23 = upper_fn("t_gap23", self._t_gap23)
        total = sub1 / 2.0 + gap12 + sub2 + gap23 + sub3 / 2.0
        return total + max(sub1, sub2, sub3)
