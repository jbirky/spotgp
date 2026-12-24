/*
 * spotsim.js: the forward model behind the spotgp kernel builder.
 *
 * A JavaScript port of the parts of spotgp the builder shows: the flux profile
 * of each envelope, the latitude distributions, the visibility functions, the
 * analytic kernel K(tau) and its power spectrum, and a simulated light curve.
 * It runs in the browser (window.SpotSim) and in node (require), which is how
 * tests/test_docs_builder.py checks the kernel against spotgp's AnalyticKernel.
 *
 * Conventions follow spotgp:
 *   K(tau) = sigma_k^2 R(tau) <sum_n h_n |c_n(I, Phi)|^2 cos(n w(Phi) tau)>_p(Phi)
 *   w(Phi) = 2 pi (1 - kappa sin^2 Phi) / P_eq,   h_0 = 1, h_n = 2,
 *   sigma_k = sqrt(nspot_rate) (1 - fspot) alpha_max^2,
 * where R is the autocorrelation of the envelope's flux profile g(t) (for the
 * single trapezoids g is the square of the radius trapezoid that their
 * Gamma() returns) and c_n are the Fourier coefficients of the visibility over
 * one rotation.  Angles are radians unless a name ends in _deg.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.SpotSim = api;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const PI = Math.PI, TWO_PI = 2 * Math.PI;

  /* ---------- small numerical helpers ---------- */

  /* erf from the Numerical Recipes erfc approximation, |error| < 1.2e-7 */
  function erf(x) {
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? 1 - r : r - 1;
  }
  const sigmoid = x => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
  /* trapezoid of plateau 2*half and ramps tau, peak 1 (spotgp's _single_trap_jax) */
  const trap = (t, half, tau) => t < -(half + tau) ? 0 : t < -half ? (t + half + tau) / tau
    : t <= half ? 1 : t < half + tau ? (half + tau - t) / tau : 0;
  const nextPow2 = n => { let m = 1; while (m < n) m <<= 1; return m };

  /* in-place radix-2 complex FFT, sign -1 forward */
  function fft(re, im, sign) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
      if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = sign * TWO_PI / len, wr = Math.cos(ang), wi = Math.sin(ang), h = len >> 1;
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < h; k++) {
          const a = i + k, b = a + h, xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }

  /* Gauss-Legendre nodes and weights on [a, b] (Numerical Recipes gauleg) */
  const GL_CACHE = {};
  function gaussLegendre(n, a, b) {
    let base = GL_CACHE[n];
    if (!base) {
      const x = new Float64Array(n), w = new Float64Array(n), m = (n + 1) >> 1;
      for (let i = 0; i < m; i++) {
        let z = Math.cos(PI * (i + 0.75) / (n + 0.5)), pp = 0;
        for (let it = 0; it < 100; it++) {
          let p1 = 1, p2 = 0;
          for (let j = 1; j <= n; j++) { const p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j }
          pp = n * (z * p1 - p2) / (z * z - 1);
          const z1 = z; z = z1 - p1 / pp; if (Math.abs(z - z1) < 1e-15) break;
        }
        x[i] = -z; x[n - 1 - i] = z; w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
      }
      base = GL_CACHE[n] = { x, w };
    }
    const h = (b - a) / 2, c = (a + b) / 2;
    return { x: Float64Array.from(base.x, v => c + h * v), w: Float64Array.from(base.w, v => h * v) };
  }

  /* linear interpolation on a uniform grid starting at x0 with step dx; 0 outside */
  function interpUniform(arr, x0, dx, x) {
    const u = (x - x0) / dx; if (!(u >= 0) || u > arr.length - 1) return 0;
    const i = Math.min(arr.length - 2, Math.floor(u)), f = u - i; return (1 - f) * arr[i] + f * arr[i + 1];
  }

  /* ---------- envelopes ----------
     Each entry maps constructor arguments to the flux profile g(t) whose
     autocorrelation spotgp's R_Gamma returns, and a window [lo, hi] holding
     its support.  norm: spotgp rescales the profile to peak 1. */
  const ENVELOPES = {
    TrapezoidSymmetricEnvelope: p => {
      const h = p.lspot / 2, tau = p.tau_spot;
      return { g: t => trap(t, h, tau) ** 2, lo: -(h + tau), hi: h + tau };
    },
    TrapezoidAsymmetricEnvelope: p => {
      const h = p.lspot / 2, te = p.tau_em, td = p.tau_dec;
      const e = t => t < -(h + te) ? 0 : t < -h ? (t + h + te) / te : t <= h ? 1 : t < h + td ? (h + td - t) / td : 0;
      return { g: t => e(t) ** 2, lo: -(h + te), hi: h + td };
    },
    SkewedGaussianEnvelope: p => {
      const s = p.sigma_sn, n = p.n_sn;
      return { g: t => Math.exp(-0.5 * (t / s) ** 2) * (1 + erf(n * t / (s * Math.SQRT2))), lo: -12 * s, hi: 12 * s, norm: true };
    },
    ExponentialEnvelope: p => ({ g: t => Math.exp(-Math.abs(t) / p.tau_spot), lo: -18 * p.tau_spot, hi: 18 * p.tau_spot }),
    ExponentialAsymmetricEnvelope: p => ({
      g: t => t < 0 ? Math.exp(t / p.tau_em) : Math.exp(-t / p.tau_dec), lo: -18 * p.tau_em, hi: 18 * p.tau_dec
    }),
    ExponentialPlateauEnvelope: p => {
      const te = p.tau_em, tp = p.tau_plat, td = p.tau_dec;
      const g = t => { const s = t + tp / 2; return s < 0 ? Math.exp(2 * s / te) : s > tp ? Math.exp(-2 * (s - tp) / td) : 1 };
      return { g, lo: -tp / 2 - 9 * te, hi: tp / 2 + 9 * td };
    },
    SplitNormalPlateauEnvelope: p => {
      const h = p.tau_plat / 2, se = p.sigma_em, sd = p.sigma_dec;
      const g = t => { const r = Math.min(t + h, 0) / se, d = Math.max(t - h, 0) / sd; return Math.exp(-0.5 * (r * r + d * d)) };
      return { g, lo: -h - 6.5 * se, hi: h + 6.5 * sd };
    },
    LogisticPlateauEnvelope: p => {
      const h = p.lspot / 2, tau = p.tau_spot, inv = 1 / sigmoid(h / tau) ** 2;
      return { g: t => sigmoid((t + h) / tau) * sigmoid((h - t) / tau) * inv, lo: -h - 20 * tau, hi: h + 20 * tau };
    },
    ModulatedGammaEnvelope: p => {
      const al = p.alpha, tau = p.tau, a = p.a, om = p.omega;
      const g = t => t > 0 ? Math.pow(t / tau, al) * Math.exp(-t / tau) * (1 + a * Math.cos(om * t)) : 0;
      return { g, lo: 0, hi: tau * (40 + 3 * al), norm: true };
    },
    DoubleTrapezoidEnvelope: p => {
      const h = p.lspot / 2, tau = p.tau_spot, d = (p.lspot + 2 * tau + p.t_gap) / 2;
      return { g: t => trap(t + d, h, tau) + trap(t - d, h, tau), lo: -d - h - tau, hi: d + h + tau, norm: true };
    },
    DoubleTrapezoidAsymmetricEnvelope: p => {
      const s1 = p.lspot1 + 2 * p.tau_spot1, s2 = p.lspot2 + 2 * p.tau_spot2, d = (s1 / 2 + p.t_gap + s2 / 2) / 2;
      return {
        g: t => trap(t + d, p.lspot1 / 2, p.tau_spot1) + trap(t - d, p.lspot2 / 2, p.tau_spot2),
        lo: -d - s1 / 2, hi: d + s2 / 2, norm: true
      };
    },
    TripleTrapezoidAsymmetricEnvelope: p => {
      const s1 = p.lspot1 + 2 * p.tau_spot1, s2 = p.lspot2 + 2 * p.tau_spot2, s3 = p.lspot3 + 2 * p.tau_spot3;
      const total = s1 / 2 + p.t_gap12 + s2 + p.t_gap23 + s3 / 2, center = total / 2;
      const c1 = s1 / 2 - center, c2 = c1 + s1 / 2 + p.t_gap12 + s2 / 2, c3 = c2 + s2 / 2 + p.t_gap23 + s3 / 2;
      return {
        g: t => trap(t - c1, p.lspot1 / 2, p.tau_spot1) + trap(t - c2, p.lspot2 / 2, p.tau_spot2) + trap(t - c3, p.lspot3 / 2, p.tau_spot3),
        lo: c1 - s1 / 2, hi: c3 + s3 / 2, norm: true
      };
    },
  };

  const N_ENV = 8192;
  /* Envelope object: g(t), R(lag) by FFT autocorrelation, and |Gamma_hat(omega)|^2 on demand. */
  function makeEnvelope(cls, p) {
    const spec = ENVELOPES[cls]; if (!spec) throw new Error('unknown envelope ' + cls);
    const { g: g0, lo, hi, norm } = spec(p);
    const N = N_ENV, dt = (hi - lo) / (N - 1), gv = new Float64Array(N);
    let peak = 0;
    for (let i = 0; i < N; i++) { const v = Math.max(0, g0(lo + i * dt)); gv[i] = v; if (v > peak) peak = v }
    const scale = norm && peak > 0 ? 1 / peak : 1;
    if (scale !== 1) for (let i = 0; i < N; i++) gv[i] *= scale;
    const g = t => (t < lo || t > hi) ? 0 : Math.max(0, g0(t)) * scale;

    /* R_k = dt sum_i g_i g_{i+k}, zero-padded so the circular correlation is linear */
    const M = nextPow2(2 * N), re = new Float64Array(M), im = new Float64Array(M);
    re.set(gv); fft(re, im, -1);
    for (let i = 0; i < M; i++) { re[i] = re[i] * re[i] + im[i] * im[i]; im[i] = 0 }
    fft(re, im, 1);
    const Rv = new Float64Array(N); for (let k = 0; k < N; k++) Rv[k] = re[k] / M * dt;
    const R = lag => interpUniform(Rv, 0, dt, Math.abs(lag));

    /* lag beyond which R stays below frac * R(0) */
    const lagWhere = frac => { const th = frac * Rv[0]; for (let k = N - 1; k >= 0; k--) if (Rv[k] > th) return (k + 1) * dt; return 0 };

    let G2 = null;
    /* |Gamma_hat(omega)|^2 [day^2], from a long zero-padded FFT so its fringes are resolved */
    const Ghat2 = omega => {
      if (!G2) {
        const L = nextPow2(16 * N), a = new Float64Array(L), b = new Float64Array(L);
        a.set(gv); fft(a, b, -1);
        const half = L / 2 + 1, v = new Float64Array(half);
        for (let k = 0; k < half; k++) v[k] = (a[k] * a[k] + b[k] * b[k]) * dt * dt;
        G2 = { v, dw: TWO_PI / (L * dt) };
      }
      return interpUniform(G2.v, 0, G2.dw, Math.abs(omega));
    };
    return { cls, p, g, lo, hi, dt, grid: gv, R, R0: Rv[0], lagWhere, Ghat2, width: hi - lo };
  }

  /* ---------- latitude distributions ----------
     pdf(phi) is unnormalized; intervals are the pieces of its support that the
     kernel's latitude quadrature covers, each with 64 Gauss-Legendre nodes;
     marks are latitudes [deg] the star drawing outlines. */
  const LATITUDES = {
    LatitudeDistributionFunction: () => ({ pdf: () => 1, intervals: [[-PI / 2, PI / 2]], marks: [] }),
    UniformDoubleHemisphereBand: p => {
      const lo = p.min_lat_deg * D2R, hi = p.max_lat_deg * D2R;
      return { pdf: phi => (Math.abs(phi) > lo && Math.abs(phi) < hi) ? 1 : 0, intervals: [[-hi, -lo], [lo, hi]], marks: [p.min_lat_deg, p.max_lat_deg] };
    },
    /* the butterfly classes the generated code defines (components.js) */
    ButterflyLatitude: p => {
      const c = p.phi0_deg * D2R, s = p.sigma_deg * D2R;
      return { pdf: phi => Math.exp(-0.5 * ((phi - c) / s) ** 2) + Math.exp(-0.5 * ((phi + c) / s) ** 2), intervals: [[-PI / 2, PI / 2]], marks: [p.phi0_deg] };
    },
    MigratingButterflyLatitude: p => {
      const lo = Math.min(p.start_deg, p.end_deg) * D2R, hi = Math.max(p.start_deg, p.end_deg) * D2R, s = Math.SQRT2 * p.sigma_deg * D2R;
      const belt = phi => hi - lo < 1e-6 ? Math.exp(-(((phi - lo) / s) ** 2))
        : (erf((phi - lo) / s) - erf((phi - hi) / s)) * Math.sqrt(PI) * s / (2 * (hi - lo));
      return { pdf: phi => belt(phi) + belt(-phi), intervals: [[-PI / 2, PI / 2]], marks: [p.start_deg, p.end_deg] };
    },
  };
  function makeLatitude(cls, p) {
    const spec = LATITUDES[cls]; if (!spec) throw new Error('unknown latitude distribution ' + cls);
    const d = spec(p);
    /* inverse CDF on a fine grid, for drawing spot latitudes */
    const NG = 4001, xs = new Float64Array(NG), cdf = new Float64Array(NG);
    for (let i = 0; i < NG; i++) xs[i] = -PI / 2 + PI * i / (NG - 1);
    for (let i = 1; i < NG; i++) cdf[i] = cdf[i - 1] + 0.5 * (d.pdf(xs[i]) + d.pdf(xs[i - 1])) * (xs[i] - xs[i - 1]);
    const tot = cdf[NG - 1] || 1;
    const sample = u => {
      const y = u * tot; let a = 0, b = NG - 1;
      while (b - a > 1) { const m = (a + b) >> 1; if (cdf[m] < y) a = m; else b = m }
      const f = cdf[b] > cdf[a] ? (y - cdf[a]) / (cdf[b] - cdf[a]) : 0.5; return xs[a] + f * (xs[b] - xs[a]);
    };
    return { cls, p, pdf: d.pdf, intervals: d.intervals, marks: d.marks, sample };
  }

  /* ---------- visibility functions ----------
     V(mu): flux deficit per unit spot area for a spot whose centre is at
     mu = cos(beta) from the line of sight (normalized like spotgp). */
  const ldQuad = (u1, u2) => { const F = 1 - u1 / 3 - u2 / 6; return { I: mu => 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2, F } };

  /* exact projected area of a cap of radius alpha at angle beta (spotgp projected_area) */
  function projectedArea(alpha, beta) {
    const ca = Math.cos(alpha), sa = Math.sin(alpha), cb = Math.cos(beta), sb = Math.sin(beta), eps = 1e-30;
    if (beta < PI / 2 - alpha) return PI * sa * sa * cb;
    if (beta > PI / 2 + alpha) return 0;
    const csc = 1 / (sb + eps), cotb = cb / (sb + eps), cota = ca / (sa + eps), cl = x => Math.max(-1, Math.min(1, x));
    return Math.acos(cl(ca * csc)) + cb * sa * sa * Math.acos(cl(-cota * cotb)) - ca * sb * Math.sqrt(Math.max(0, 1 - ca * ca * csc * csc));
  }

  /* limb-darkened deficit of a finite cap, D(beta) / (pi sin^2 alpha F), tabulated in mu */
  function capTable(alpha, u1, u2) {
    const { I, F } = ldQuad(u1, u2), nr = 32, np = 64, rq = gaussLegendre(nr, 0, alpha);
    const cr = Float64Array.from(rq.x, Math.cos), sr = Float64Array.from(rq.x, Math.sin), wr = Float64Array.from(rq.x, (x, i) => rq.w[i] * Math.sin(x));
    const cp = Float64Array.from({ length: np }, (_, j) => Math.cos(TWO_PI * j / np)), wp = TWO_PI / np, area = PI * Math.sin(alpha) ** 2;
    const NT = 2001, tab = new Float64Array(NT);
    for (let k = 0; k < NT; k++) {
      const cb = -1 + 2 * k / (NT - 1), sb = Math.sqrt(Math.max(1e-24, 1 - cb * cb)); let s = 0;
      for (let i = 0; i < nr; i++) {
        let si = 0; for (let j = 0; j < np; j++) { const mu = cb * cr[i] + sb * sr[i] * cp[j]; if (mu > 0) si += I(mu) * mu }
        s += wr[i] * si;
      }
      tab[k] = s * wp / (area * F);
    }
    return mu => interpUniform(tab, -1, 2 / (NT - 1), Math.max(-1, Math.min(1, mu)));
  }

  const EDGE_ON_CN2 = [1 / (2 * PI * PI), 1 / 32, 1 / (18 * PI * PI)];
  const VISIBILITIES = {
    VisibilityFunction: () => ({ V: mu => mu > 0 ? mu : 0 }),
    EdgeOnVisibilityFunction: () => ({ V: mu => mu > 0 ? mu : 0, edgeOn: true }),
    LimbDarkenedVisibilityFunction: p => { const { I, F } = ldQuad(p.u1, p.u2); return { V: mu => mu > 0 ? mu * I(mu) / F : 0, ld: [p.u1, p.u2] } },
    /* spotgp's AnalyticKernel uses the small-spot coefficients for this class (it has no
       cn_sq_jax hook), so only the simulated light curve sees the finite geometry */
    FullGeometryVisibilityFunction: p => {
      const a = p.alpha_ref, area = PI * Math.sin(a) ** 2;
      return { V: mu => projectedArea(a, Math.acos(Math.max(-1, Math.min(1, mu)))) / area, Vkernel: mu => mu > 0 ? mu : 0, finite: a };
    },
    FullGeometryLimbDarkenedVisibilityFunction: p => ({ V: capTable(p.alpha_ref, p.u1, p.u2), finite: p.alpha_ref, ld: [p.u1, p.u2] }),
    DCScaledVisibilityFunction: p => ({ V: capTable(p.alpha_ref, p.u1, p.u2), finite: p.alpha_ref, ld: [p.u1, p.u2], f0: p.f0 }),
  };
  function makeVisibility(cls, p) {
    const spec = VISIBILITIES[cls]; if (!spec) throw new Error('unknown visibility ' + cls);
    const v = spec(p), edgeOn = !!v.edgeOn;
    const inc = edgeOn ? PI / 2 : p.inc, kappa = edgeOn ? 0 : p.kappa, nmax = Math.max(0, Math.round(p.harmonics));
    const orders = Array.from({ length: nmax + 1 }, (_, n) => n);
    const omega = phi => TWO_PI * (1 - kappa * Math.sin(phi) ** 2) / p.peq;
    const mu = (phi, theta) => Math.cos(inc) * Math.sin(phi) + Math.sin(inc) * Math.cos(phi) * Math.cos(theta);
    /* |c_n|^2 at latitude phi by a 512-point DFT over one rotation, as in spotgp's numerical classes */
    const NL = 512, cosTh = Float64Array.from({ length: NL }, (_, k) => Math.cos(TWO_PI * k / NL));
    const cosTab = orders.map(n => Float64Array.from({ length: NL }, (_, k) => Math.cos(n * TWO_PI * k / NL)));
    const cn2 = phi => {
      const a0 = Math.cos(inc) * Math.sin(phi), a1 = Math.sin(inc) * Math.cos(phi), Vk = new Float64Array(NL);
      const Vc = v.Vkernel || v.V;
      for (let k = 0; k < NL; k++) Vk[k] = Vc(a0 + a1 * cosTh[k]);
      return orders.map((n, j) => {
        let s = 0; const c = cosTab[j]; for (let k = 0; k < NL; k++) s += Vk[k] * c[k]; s /= NL;
        return n === 0 && v.f0 !== undefined ? v.f0 * s * s : s * s;
      });
    };
    return { cls, p, V: v.V, edgeOn, inc, kappa, peq: p.peq, orders, omega, mu, cn2, ld: v.ld || null, finite: v.finite || 0, f0: v.f0 };
  }

  /* ---------- the model ---------- */
  const D2R = PI / 180;
  function sigmaK(s) { return Math.sqrt(s.nspot_rate) * (1 - s.fspot) * (s.alpha_max_deg * D2R) ** 2 }

  /* state: { envelope: {cls, p}, visibility: {cls, p}, latitude: {cls, p}, nspot_rate, alpha_max_deg, fspot } */
  function makeModel(state) {
    const env = makeEnvelope(state.envelope.cls, state.envelope.p);
    const vis = makeVisibility(state.visibility.cls, state.visibility.p);
    const lat = makeLatitude(state.latitude.cls, state.latitude.p);
    const sk = sigmaK(state);
    /* latitude nodes: 64 Gauss-Legendre points per support interval, weighted by p(Phi), with |c_n|^2 and w(Phi) at each */
    let nodes = [];
    if (vis.edgeOn) {
      const c = vis.orders.map(n => n < 3 ? EDGE_ON_CN2[n] : 0);
      nodes = [{ phi: 0, w: 1, om: TWO_PI / vis.peq, c }];
    } else {
      for (const [a, b] of lat.intervals) {
        const q = gaussLegendre(64, a, b);
        for (let i = 0; i < q.x.length; i++) { const w = q.w[i] * lat.pdf(q.x[i]); if (w > 0) nodes.push({ phi: q.x[i], w, om: vis.omega(q.x[i]), c: vis.cn2(q.x[i]) }) }
      }
      const W = nodes.reduce((s, n) => s + n.w, 0); for (const n of nodes) n.w /= W;
    }
    const hn = n => n === 0 ? 1 : 2;
    /* the rotational factor <sum_n h_n |c_n|^2 cos(n w tau)> */
    const rot = tau => { let s = 0; for (const nd of nodes) for (let j = 0; j < vis.orders.length; j++) { const n = vis.orders[j]; s += nd.w * hn(n) * nd.c[j] * (n ? Math.cos(n * nd.om * tau) : 1) } return s };
    const kernel = tau => sk * sk * env.R(tau) * rot(tau);

    /* one-sided PSD [flux^2 day] at frequency nu [1/day]: 2 S(2 pi nu), with
       S(w) = sigma_k^2 sum_n h_n <|c_n|^2 (|G(w - n w_Phi)|^2 + |G(w + n w_Phi)|^2) / 2> */
    const psd = nu => {
      const w = TWO_PI * nu; let s = 0;
      for (const nd of nodes) for (let j = 0; j < vis.orders.length; j++) {
        const n = vis.orders[j], c = nd.w * hn(n) * nd.c[j]; if (!c) continue;
        s += n ? c * 0.5 * (env.Ghat2(w - n * nd.om) + env.Ghat2(w + n * nd.om)) : c * env.Ghat2(w);
      }
      return 2 * sk * sk * s;
    };
    /* longest lag worth plotting */
    const lagMax = () => {
      const lr = env.lagWhere(1e-3) || env.width;
      return Math.min(400, Math.max(4 * vis.peq, 1.1 * lr));
    };
    return { state, env, vis, lat, sigma_k: sk, nodes, kernel, rot, psd, lagMax };
  }

  /* ---------- simulated light curve ---------- */
  /* Park-Miller generator, as on birky.net */
  const rng = seed => { let s = Math.floor(seed) % 2147483647; if (s <= 0) s += 2147483646; return () => (s = s * 16807 % 2147483647) / 2147483647 };

  /* spots emerge as a Poisson process of rate nspot_rate, at latitudes drawn from
     p(Phi) and uniform longitudes; spot k removes (1 - fspot) alpha_max^2 g(t - t_k) V(mu_k(t)) */
  function simulate(model, opt) {
    const o = Object.assign({ tspan: 90, dt: 1 / 48, seed: 7 }, opt || {});
    const { env, vis, lat, state } = model, r = rng(o.seed * 7919 + 17), rate = state.nspot_rate;
    const n = Math.floor(o.tspan / o.dt) + 1, t = Float64Array.from({ length: n }, (_, i) => i * o.dt);
    const spots = [];
    for (let tk = -env.hi; ;) { tk += -Math.log(r() || 1e-12) / rate; if (tk > o.tspan - env.lo) break; spots.push({ t0: tk, lat: lat.sample(r()), lon: TWO_PI * r() }) }
    const amp = (1 - state.fspot) * (state.alpha_max_deg * D2R) ** 2, flux = new Float64Array(n);
    const ci = Math.cos(vis.inc), si = Math.sin(vis.inc);
    for (const s of spots) {
      const i0 = Math.max(0, Math.ceil((s.t0 + env.lo) / o.dt)), i1 = Math.min(n - 1, Math.floor((s.t0 + env.hi) / o.dt));
      const A = ci * Math.sin(s.lat), B = si * Math.cos(s.lat), w = vis.omega(s.lat);
      for (let i = i0; i <= i1; i++) { const gk = env.g(t[i] - s.t0); if (gk > 0) flux[i] -= amp * gk * vis.V(A + B * Math.cos(w * t[i] + s.lon)) }
    }
    return { t, flux, spots, dt: o.dt, tspan: o.tspan };
  }

  return { erf, fft, gaussLegendre, projectedArea, ENVELOPES, LATITUDES, VISIBILITIES, makeEnvelope, makeLatitude, makeVisibility, makeModel, simulate, sigmaK, rng };
});
