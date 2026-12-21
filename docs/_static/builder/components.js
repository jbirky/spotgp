/*
 * components.js: the menus of the spotgp kernel builder and the code it writes.
 *
 * Every class offered here is one that spotgp exports, every argument name is
 * the class's own keyword, and codegen() turns a builder state into a snippet
 * that runs as is.  tests/test_docs_builder.py checks the names against the
 * class signatures and executes the snippet for every class, so an API change
 * fails CI instead of breaking copied code.
 *
 * Angles: sliders show degrees; arguments in radians are written as np.deg2rad(...).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.SpotComponents = api;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  /* emit: 'num' (default), 'deg' (np.deg2rad of the slider value), 'int' */
  const arg = (py, label, unit, min, max, step, value, emit) => ({ py, label, unit, min, max, step, value, emit: emit || 'num' });

  const ENVELOPES = [
    { cls: 'TrapezoidSymmetricEnvelope', name: 'Trapezoid', desc: 'Spot radius rises linearly over τ, holds for ℓ, then decays over τ.',
      args: [arg('lspot', 'plateau ℓ', 'd', 0, 60, 0.5, 20), arg('tau_spot', 'rise and decay τ', 'd', 0.5, 20, 0.5, 5)] },
    { cls: 'TrapezoidAsymmetricEnvelope', name: 'Asymmetric trapezoid', desc: 'Linear rise over τ_em and decay over τ_dec around a plateau ℓ.',
      args: [arg('lspot', 'plateau ℓ', 'd', 0, 60, 0.5, 20), arg('tau_em', 'rise τ_em', 'd', 0.5, 20, 0.5, 2), arg('tau_dec', 'decay τ_dec', 'd', 0.5, 30, 0.5, 8)] },
    { cls: 'SkewedGaussianEnvelope', name: 'Skew normal', desc: 'A Gaussian of width σ skewed by n (Baranyi et al. 2021); n > 0 rises fast and decays slowly.',
      args: [arg('sigma_sn', 'width σ', 'd', 1, 30, 0.5, 10), arg('n_sn', 'skewness n', '', -10, 10, 0.1, 3)] },
    { cls: 'ExponentialEnvelope', name: 'Exponential', desc: 'Peaks at emergence and decays both ways with e-folding time τ.',
      args: [arg('tau_spot', 'e-folding τ', 'd', 0.5, 30, 0.5, 8)] },
    { cls: 'ExponentialAsymmetricEnvelope', name: 'Asymmetric exponential', desc: 'Exponential rise τ_em and decay τ_dec, with no plateau.',
      args: [arg('tau_em', 'rise τ_em', 'd', 0.5, 30, 0.5, 2), arg('tau_dec', 'decay τ_dec', 'd', 0.5, 30, 0.5, 10)] },
    { cls: 'ExponentialPlateauEnvelope', name: 'Exponential + plateau', desc: 'The spot radius grows and decays exponentially (e-folding τ_em, τ_dec) around a plateau.',
      args: [arg('tau_em', 'rise τ_em', 'd', 0.5, 20, 0.5, 2), arg('tau_plat', 'plateau', 'd', 0, 60, 0.5, 15), arg('tau_dec', 'decay τ_dec', 'd', 0.5, 30, 0.5, 8)] },
    { cls: 'SplitNormalPlateauEnvelope', name: 'Split normal + plateau', desc: 'Gaussian rise and decay of different widths around a plateau.',
      args: [arg('sigma_em', 'rise width σ_em', 'd', 0.5, 20, 0.5, 2), arg('tau_plat', 'plateau', 'd', 0, 60, 0.5, 15), arg('sigma_dec', 'decay width σ_dec', 'd', 0.5, 30, 0.5, 8)] },
    { cls: 'LogisticPlateauEnvelope', name: 'Logistic plateau', desc: 'Smooth logistic rise and decay of timescale τ around a plateau ℓ.',
      args: [arg('lspot', 'plateau ℓ', 'd', 0, 60, 0.5, 20), arg('tau_spot', 'ramp τ', 'd', 0.2, 10, 0.1, 2)] },
    { cls: 'ModulatedGammaEnvelope', name: 'Modulated gamma', desc: 'One-sided gamma-shaped growth and decay, peaking at ατ, with a cosine modulation.',
      args: [arg('alpha', 'rise exponent α', '', 0.2, 10, 0.1, 2), arg('tau', 'decay τ', 'd', 0.5, 20, 0.5, 5),
        arg('a', 'modulation depth a', '', -0.95, 0.95, 0.05, 0.3), arg('omega', 'modulation ω', 'rad/d', 0, 3, 0.05, 0.8)] },
    { cls: 'DoubleTrapezoidEnvelope', name: 'Double trapezoid', desc: 'Two identical trapezoids separated by a gap: two generations of spots.',
      args: [arg('lspot', 'plateau ℓ', 'd', 0, 40, 0.5, 10), arg('tau_spot', 'ramps τ', 'd', 0.5, 10, 0.5, 3), arg('t_gap', 'gap', 'd', 0, 40, 0.5, 10)] },
    { cls: 'DoubleTrapezoidAsymmetricEnvelope', name: 'Two trapezoids', desc: 'Two trapezoids with their own plateaus and ramps, separated by a gap.',
      args: [arg('lspot1', 'plateau ℓ₁', 'd', 0, 40, 0.5, 10), arg('tau_spot1', 'ramps τ₁', 'd', 0.5, 10, 0.5, 3),
        arg('lspot2', 'plateau ℓ₂', 'd', 0, 40, 0.5, 5), arg('tau_spot2', 'ramps τ₂', 'd', 0.5, 10, 0.5, 2), arg('t_gap', 'gap', 'd', 0, 40, 0.5, 10)] },
    { cls: 'TripleTrapezoidAsymmetricEnvelope', name: 'Three trapezoids', desc: 'Three trapezoids with their own plateaus and ramps, separated by two gaps.',
      args: [arg('lspot1', 'plateau ℓ₁', 'd', 0, 40, 0.5, 8), arg('tau_spot1', 'ramps τ₁', 'd', 0.5, 10, 0.5, 2),
        arg('lspot2', 'plateau ℓ₂', 'd', 0, 40, 0.5, 5), arg('tau_spot2', 'ramps τ₂', 'd', 0.5, 10, 0.5, 2),
        arg('lspot3', 'plateau ℓ₃', 'd', 0, 40, 0.5, 4), arg('tau_spot3', 'ramps τ₃', 'd', 0.5, 10, 0.5, 1),
        arg('t_gap12', 'gap 1–2', 'd', 0, 40, 0.5, 6), arg('t_gap23', 'gap 2–3', 'd', 0, 40, 0.5, 6)] },
  ];

  /* visibility arguments are shared between the classes, so switching class keeps them */
  const VIS_ARGS = {
    peq: arg('peq', 'equatorial period P_eq', 'd', 0.5, 40, 0.1, 6),
    kappa: arg('kappa', 'differential rotation κ', '', -0.5, 0.8, 0.01, 0.1),
    inc: arg('inc', 'inclination I', '°', 0, 90, 1, 60, 'deg'),
    u1: arg('u1', 'limb darkening u₁', '', 0, 1, 0.01, 0.4),
    u2: arg('u2', 'limb darkening u₂', '', -0.5, 0.5, 0.01, 0.2),
    alpha_ref: arg('alpha_ref', 'spot radius α_ref', '°', 0.5, 30, 0.5, 6, 'deg'),
    f0: arg('f0', 'DC scale f₀', '', 0, 2, 0.05, 1),
    harmonics: arg('harmonics', 'harmonics up to n', '', 1, 6, 1, 3, 'int'),
  };
  /* keys in signature order; 'u' is written as u=(u1, u2) */
  const VISIBILITIES = [
    { cls: 'VisibilityFunction', name: 'Uniform disk', desc: 'Small spots on a uniformly bright disk: V = max(cos β, 0).', keys: ['peq', 'kappa', 'inc', 'harmonics'] },
    { cls: 'EdgeOnVisibilityFunction', name: 'Edge-on (closed form)', desc: 'Closed-form coefficients for I = 90°, no differential rotation and uniform latitudes; nothing above n = 2.',
      keys: ['peq', 'harmonics'], fixed: { inc: 90, kappa: 0 }, maxHarmonics: 2, uniformOnly: true },
    { cls: 'LimbDarkenedVisibilityFunction', name: 'Limb darkened', desc: 'Small spots weighted by a quadratic limb-darkening law, which moves power into higher harmonics.',
      keys: ['peq', 'kappa', 'inc', 'u', 'harmonics'] },
    { cls: 'FullGeometryVisibilityFunction', name: 'Finite spots', desc: 'The exact projected area of a spot of radius α_ref, including spots crossing the limb.',
      keys: ['peq', 'kappa', 'inc', 'alpha_ref', 'harmonics'] },
    { cls: 'FullGeometryLimbDarkenedVisibilityFunction', name: 'Finite spots, limb darkened', desc: 'Finite spots of radius α_ref on a limb-darkened disk.',
      keys: ['peq', 'kappa', 'inc', 'alpha_ref', 'u', 'harmonics'] },
    { cls: 'DCScaledVisibilityFunction', name: 'Finite, limb darkened, scaled DC', desc: 'As finite and limb darkened, with the n = 0 term of the kernel scaled by f₀.',
      keys: ['peq', 'kappa', 'inc', 'f0', 'alpha_ref', 'u', 'harmonics'] },
  ];

  const LATITUDES = [
    { cls: 'LatitudeDistributionFunction', name: 'Uniform', desc: 'Uniform in latitude over the whole star (spotgp’s default).', args: [] },
    { cls: 'UniformDoubleHemisphereBand', name: 'Bands', desc: 'Uniform within a band of latitudes, mirrored in both hemispheres.',
      args: [arg('min_lat_deg', 'band from', '°', 0, 89, 1, 10), arg('max_lat_deg', 'band to', '°', 1, 90, 1, 40)] },
  ];

  const SPOT_ARGS = [
    arg('nspot_rate', 'emergence rate', '/d', 0.02, 2, 0.02, 0.3),
    arg('alpha_max', 'peak spot radius α_max', '°', 0.5, 12, 0.5, 3, 'deg'),
    arg('fspot', 'spot contrast f_spot', '', 0, 0.95, 0.05, 0),
  ];

  const byCls = list => Object.fromEntries(list.map(c => [c.cls, c]));
  const ENV = byCls(ENVELOPES), VIS = byCls(VISIBILITIES), LAT = byCls(LATITUDES);
  const defaults = list => Object.fromEntries(list.map(c => [c.cls, Object.fromEntries(c.args.map(a => [a.py, a.value]))]));

  /* builder state: the chosen class of each family, remembered arguments per class, shared visibility and spot arguments */
  function defaultState() {
    return {
      envelope: 'TrapezoidSymmetricEnvelope', visibility: 'VisibilityFunction', latitude: 'LatitudeDistributionFunction',
      env: defaults(ENVELOPES), lat: defaults(LATITUDES),
      vis: Object.fromEntries(Object.entries(VIS_ARGS).map(([k, a]) => [k, a.value])),
      spot: Object.fromEntries(SPOT_ARGS.map(a => [a.py, a.value])),
    };
  }

  /* the visibility arguments a class sees, with its fixed values (edge-on) applied */
  function visParams(state) {
    const c = VIS[state.visibility], p = Object.assign({}, state.vis, c.fixed || {});
    if (c.maxHarmonics) p.harmonics = Math.min(p.harmonics, c.maxHarmonics);
    return p;
  }
  const latClass = state => VIS[state.visibility].uniformOnly ? 'LatitudeDistributionFunction' : state.latitude;

  /* state for SpotSim.makeModel (angles in radians, latitude bands in degrees as spotgp takes them) */
  function simState(state) {
    const vp = visParams(state);
    return {
      envelope: { cls: state.envelope, p: Object.assign({}, state.env[state.envelope]) },
      visibility: { cls: state.visibility, p: Object.assign({}, vp, { inc: vp.inc * Math.PI / 180, alpha_ref: vp.alpha_ref * Math.PI / 180 }) },
      latitude: { cls: latClass(state), p: Object.assign({}, state.lat[latClass(state)]) },
      nspot_rate: state.spot.nspot_rate, alpha_max_deg: state.spot.alpha_max, fspot: state.spot.fspot,
    };
  }

  /* what spotgp would refuse or what the reader should know about the current choice */
  function notes(state) {
    const out = [], e = state.env[state.envelope], v = VIS[state.visibility];
    if (state.envelope === 'TrapezoidAsymmetricEnvelope' && e.lspot < Math.max(e.tau_em, e.tau_dec))
      out.push({ level: 'error', text: 'spotgp raises a ValueError here: the asymmetric trapezoid’s closed-form R_Γ needs lspot ≥ max(tau_em, tau_dec).' });
    if (state.latitude === 'UniformDoubleHemisphereBand' && !v.uniformOnly) {
      const b = state.lat.UniformDoubleHemisphereBand;
      if (b.min_lat_deg >= b.max_lat_deg) out.push({ level: 'error', text: 'The band is empty: “band from” must be below “band to”.' });
    }
    if (state.visibility === 'FullGeometryVisibilityFunction')
      out.push({ level: 'info', text: 'AnalyticKernel uses the small-spot coefficients for this class, so α_ref changes the simulated star but not the kernel. For finite spots in the kernel, use “Finite spots, limb darkened” with u₁ = u₂ = 0.' });
    if (state.latitude === 'UniformDoubleHemisphereBand' && !v.uniformOnly && state.vis.inc < 90)
      out.push({ level: 'warn', text: 'spotgp currently integrates this kernel over the northern band only (lat_range = (min, max)), so for I < 90° the copied code gives a different kernel from the one shown, which covers both hemispheres.' });
    if (v.uniformOnly) out.push({ level: 'info', text: 'The edge-on closed form fixes I = 90°, κ = 0 and uniform latitudes, so those controls are off.' });
    if (v.keys.includes('f0') && state.vis.f0 !== 1) out.push({ level: 'info', text: 'f₀ rescales the n = 0 term of the kernel only; the simulated star is the f₀ = 1 one.' });
    if (v.keys.includes('u') && state.vis.harmonics < 4) out.push({ level: 'info', text: 'Limb darkening puts power into higher harmonics: spotgp’s docs suggest n = 4–6.' });
    return out;
  }

  /* ---------- Python code ---------- */
  function pyNum(x) {
    if (Object.is(x, -0) || x === 0) return '0.0';
    const s = String(Number(x.toPrecision(6)));
    return /[.e]/.test(s) ? s : s + '.0';
  }
  const pyVal = (a, v) => a.emit === 'deg' ? `np.deg2rad(${pyNum(v)})` : a.emit === 'int' ? String(Math.round(v)) : pyNum(v);
  /* name = Class(k=v, ...), on one line when it fits in 79 columns */
  function call(name, cls, kws) {
    const one = `${name} = ${cls}(${kws.join(', ')})`;
    if (one.length <= 79) return one;
    return `${name} = ${cls}(\n${kws.map(k => '    ' + k + ',').join('\n')}\n)`;
  }

  function codegen(state, opt) {
    const o = Object.assign({ lagMax: 60 }, opt || {});
    const ec = ENV[state.envelope], vc = VIS[state.visibility], lc = LAT[latClass(state)];
    const e = state.env[ec.cls], vp = visParams(state), lp = state.lat[lc.cls], sp = state.spot;
    const envKw = ec.args.map(a => `${a.py}=${pyVal(a, e[a.py])}`);
    const visKw = vc.keys.map(k => k === 'u' ? `u=(${pyNum(vp.u1)}, ${pyNum(vp.u2)})` : `${k}=${pyVal(VIS_ARGS[k], vp[k])}`);
    const latKw = lc.args.map(a => `${a.py}=${pyVal(a, lp[a.py])}`);
    const imports = [ec.cls, vc.cls, lc.cls, 'SpotEvolutionModel', 'AnalyticKernel'];
    const sa = Object.fromEntries(SPOT_ARGS.map(a => [a.py, a]));
    const lines = [
      'import numpy as np',
      'from spotgp import (',
      ...imports.map(c => `    ${c},`),
      ')',
      '',
      `# Spot evolution: ${ec.name.toLowerCase()}`,
      call('envelope', ec.cls, envKw),
      '',
      `# Rotation and visibility: ${vc.name.toLowerCase()}`,
      call('visibility', vc.cls, visKw),
      '',
      `# Spot latitudes: ${lc.name.toLowerCase()}`,
      call('latitudes', lc.cls, latKw),
      '',
      'model = SpotEvolutionModel(',
      '    envelope=envelope,',
      '    visibility=visibility,',
      '    latitude_distribution=latitudes,',
      `    nspot_rate=${pyVal(sa.nspot_rate, sp.nspot_rate)},  # spots per day`,
      `    alpha_max=${pyVal(sa.alpha_max, sp.alpha_max)},  # peak spot radius`,
      `    fspot=${pyVal(sa.fspot, sp.fspot)},  # spot contrast (0 = black)`,
      ')',
      '',
      '# Analytic GP kernel K(tau), in relative flux squared',
      'kernel = AnalyticKernel(model).build_jax()',
      `tau = np.linspace(0.0, ${pyNum(o.lagMax)}, 1001)  # lags [days]`,
      'K = kernel.kernel(tau)',
    ];
    return lines.join('\n') + '\n';
  }

  return { ENVELOPES, VISIBILITIES, LATITUDES, VIS_ARGS, SPOT_ARGS, ENV, VIS, LAT, defaultState, visParams, simState, notes, codegen, pyNum };
});
