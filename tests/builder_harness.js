/*
 * Node harness for tests/test_docs_builder.py.
 *
 * Reads a JSON list of builder states from stdin.  Each is a partial state
 * ({envelope, visibility, latitude, env, vis, lat, spot}) laid over the
 * builder's defaults, with env and lat applying to the chosen class.  Writes,
 * for each, the generated Python code, the lag range it uses, the kernel the
 * builder's JavaScript model gives on that lag grid, and the builder's notes.
 * Given {"spec": true} instead of a list, writes the builder's menus.
 */
'use strict';
const path = require('path');
const dir = path.join(__dirname, '..', 'docs', '_static', 'builder');
const SpotSim = require(path.join(dir, 'spotsim.js'));
const C = require(path.join(dir, 'components.js'));

function build(req) {
  const s = C.defaultState();
  for (const k of ['envelope', 'visibility', 'latitude']) if (req[k]) s[k] = req[k];
  if (req.env) Object.assign(s.env[s.envelope], req.env);
  if (req.lat) Object.assign(s.lat[s.latitude], req.lat);
  if (req.vis) Object.assign(s.vis, req.vis);
  if (req.spot) Object.assign(s.spot, req.spot);
  const m = SpotSim.makeModel(C.simState(s));
  const lagMax = Math.ceil(m.lagMax());
  const n = req.n_lag || 201;
  const tau = Array.from({ length: n }, (_, i) => i * lagMax / (n - 1));
  return { code: C.codegen(s, { lagMax }), lagMax, tau, K: tau.map(m.kernel), notes: C.notes(s) };
}

let input = '';
process.stdin.on('data', d => { input += d });
process.stdin.on('end', () => {
  const req = JSON.parse(input);
  /* {"spec": true} asks for the menus instead */
  const out = Array.isArray(req) ? req.map(build)
    : { ENVELOPES: C.ENVELOPES, VISIBILITIES: C.VISIBILITIES, LATITUDES: C.LATITUDES, SPOT_ARGS: C.SPOT_ARGS };
  process.stdout.write(JSON.stringify(out));
});
