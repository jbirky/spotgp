"""Checks for the kernel builder in the docs (docs/_static/builder).

The builder's menus name spotgp classes and their arguments, its code generator
writes spotgp code for readers to copy, and its JavaScript model draws the
kernel that code computes.  These tests run the builder's own JavaScript under
node (tests/builder_harness.js), and are skipped when node is not installed:

- every class and argument in the menus exists in spotgp;
- the generated code runs for every class and gives a finite kernel;
- the builder's kernel matches AnalyticKernel on the code's lag grid.
"""
import inspect
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import spotgp

HARNESS = Path(__file__).with_name("builder_harness.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

ENVELOPES = [
    "TrapezoidSymmetricEnvelope", "TrapezoidAsymmetricEnvelope",
    "SkewedGaussianEnvelope", "ExponentialEnvelope",
    "ExponentialAsymmetricEnvelope", "ExponentialPlateauEnvelope",
    "SplitNormalPlateauEnvelope", "LogisticPlateauEnvelope",
    "ModulatedGammaEnvelope", "DoubleTrapezoidEnvelope",
    "DoubleTrapezoidAsymmetricEnvelope", "TripleTrapezoidAsymmetricEnvelope",
]
VISIBILITIES = [
    "VisibilityFunction", "EdgeOnVisibilityFunction",
    "LimbDarkenedVisibilityFunction", "FullGeometryVisibilityFunction",
    "FullGeometryLimbDarkenedVisibilityFunction", "DCScaledVisibilityFunction",
]

# One builder state per class (the other components at their defaults), plus a
# few settings that exercise separate code paths.
CASES = {
    **{e: {"envelope": e} for e in ENVELOPES},
    **{v: {"visibility": v} for v in VISIBILITIES},
    "band_edge_on": {"latitude": "UniformDoubleHemisphereBand", "vis": {"inc": 90}},
    "band_inclined": {"latitude": "UniformDoubleHemisphereBand"},
    "butterfly": {"latitude": "ButterflyLatitude"},
    "butterfly_equator": {"latitude": "ButterflyLatitude",
                          "lat": {"phi0_deg": 0, "sigma_deg": 10}},
    "butterfly_cycle": {"latitude": "MigratingButterflyLatitude"},
    "butterfly_cycle_reversed": {"latitude": "MigratingButterflyLatitude",
                                 "lat": {"start_deg": 5, "end_deg": 40},
                                 "vis": {"kappa": 0.3}},
    "butterfly_cycle_no_drift": {"latitude": "MigratingButterflyLatitude",
                                 "lat": {"start_deg": 20, "end_deg": 20}},
    "dc_scaled_f0": {"visibility": "DCScaledVisibilityFunction", "vis": {"f0": 0.5}},
    "even_harmonics_kappa": {"vis": {"kappa": 0.4, "inc": 30, "harmonics": 5}},
}
# Builder kernels that differ from spotgp on purpose; see docs/kernel_builder.md.
KNOWN_DIFFERENT = {
    "band_inclined": "UniformDoubleHemisphereBand.lat_range is (min, max), so "
                     "AnalyticKernel integrates over the northern band only",
}


def _harness(payload):
    out = subprocess.run([NODE, str(HARNESS)], input=json.dumps(payload),
                         capture_output=True, text=True, check=True, timeout=120)
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def spec():
    return _harness({"spec": True})


@pytest.fixture(scope="module")
def built():
    """The builder's code and kernel for every case, from one node call."""
    names = list(CASES)
    return dict(zip(names, _harness([CASES[n] for n in names])))


@pytest.fixture(scope="module")
def executed(built):
    """Run each generated snippet once; keep its namespace or its exception."""
    out = {}
    for name, b in built.items():
        ns = {}
        try:
            exec(compile(b["code"], f"<builder {name}>", "exec"), ns)
            out[name] = ns
        except Exception as e:  # reported by test_generated_code_runs
            out[name] = e
    return out


def _params(cls_name):
    return set(inspect.signature(getattr(spotgp, cls_name).__init__).parameters)


def _defined(c):
    """Run a class the generated code defines (the butterfly latitudes)."""
    ns = {}
    exec("\n".join(c["define"]["imports"] + ["import numpy as np",
         "from spotgp import LatitudeDistributionFunction"]
         + c["define"]["lines"]), ns)
    return ns[c["cls"]]


def test_menus_cover_spotgp_exports(spec):
    assert [c["cls"] for c in spec["ENVELOPES"]] == ENVELOPES
    assert [c["cls"] for c in spec["VISIBILITIES"]] == VISIBILITIES


def test_classes_and_arguments_exist(spec):
    for fam in ("ENVELOPES", "LATITUDES"):
        for c in spec[fam]:
            names = {a["py"] for a in c["args"]}
            if "define" in c:
                assert not hasattr(spotgp, c["cls"]), \
                    f"spotgp now has {c['cls']}: import it instead of defining it"
                cls = _defined(c)
                assert issubclass(cls, spotgp.LatitudeDistributionFunction)
                params = set(inspect.signature(cls.__init__).parameters)
            else:
                params = _params(c["cls"])
            assert names <= params, (c["cls"], names - params)
    for c in spec["VISIBILITIES"]:
        assert set(c["keys"]) <= _params(c["cls"]), c["cls"]
    model_args = set(inspect.signature(spotgp.SpotEvolutionModel.__init__).parameters)
    assert {a["py"] for a in spec["SPOT_ARGS"]} <= model_args


@pytest.mark.parametrize("name", list(CASES))
def test_generated_code_runs(name, executed):
    ns = executed[name]
    if isinstance(ns, Exception):
        raise ns
    K = np.asarray(ns["K"])
    assert K.shape == (1001,)
    assert np.all(np.isfinite(K)) and K[0] > 0


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=KNOWN_DIFFERENT[n]))
    if n in KNOWN_DIFFERENT else n for n in CASES])
def test_kernel_matches_spotgp(name, built, executed):
    ns = executed[name]
    if isinstance(ns, Exception):
        pytest.skip(f"generated code failed: {ns!r}")
    K_py = np.asarray(ns["K"])[::5]          # 1001 lags; the harness uses 201
    K_js = np.asarray(built[name]["K"])
    assert len(K_js) == len(K_py)
    np.testing.assert_allclose(K_js, K_py, rtol=0, atol=2e-3 * K_py[0])


def test_note_matches_spotgp_refusal():
    """The builder warns when spotgp will refuse the asymmetric trapezoid."""
    (b,) = _harness([{"envelope": "TrapezoidAsymmetricEnvelope",
                      "env": {"lspot": 4, "tau_em": 2, "tau_dec": 8}}])
    assert any(n["level"] == "error" for n in b["notes"])
    with pytest.raises(ValueError, match="lspot"):
        exec(compile(b["code"], "<builder refused>", "exec"), {})
