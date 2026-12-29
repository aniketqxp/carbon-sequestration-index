"""Parity and self-containment checks for carbon-static/."""

import importlib.util
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "carbon-static"
MODEL_JS = STATIC_DIR / "model.js"
INDEX_HTML = STATIC_DIR / "index.html"


def _load_demo():
    spec = importlib.util.spec_from_file_location(
        "carbon_demo_server_parity", ROOT / "carbon-demo" / "server.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_js(script: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_tile_raw_display_and_mix_match_python():
    demo = _load_demo()
    py_img, py_mask = demo.synthetic_tile()
    py_out = demo.run_model(demo.default_weights(), 1.0)

    js = _run_js(
        """
        const M = require('./carbon-static/model.js');
        const out = M.runModel(M.defaultWeights(), 1.0);
        console.log(JSON.stringify({
          image: out.image,
          mask: out.mask,
          raw: out.raw,
          display: out.display,
          mix: out.mix,
          rate: out.rate_kgco2_m2_yr,
          output: out.output_kgco2_yr,
          area: out.vegetated_area_m2,
          checks: M.runChecks(),
        }));
        """
    )

    assert np.array_equal(np.array(js["image"], dtype=np.uint8), py_img)
    assert np.array_equal(np.array(js["mask"], dtype=np.uint8), py_mask)
    np.testing.assert_allclose(np.array(js["raw"]), py_out["raw"], atol=1e-12)
    np.testing.assert_allclose(np.array(js["display"]), py_out["display"], atol=1e-12)

    assert js["area"] == 768
    assert js["rate"] == pytest.approx(py_out["rate_kgco2_m2_yr"], abs=1e-12)
    assert js["output"] == pytest.approx(py_out["output_kgco2_yr"], abs=1e-12)
    for species, py_val in py_out["mix"].items():
        assert js["mix"][species] == pytest.approx(py_val, abs=1e-12)
    assert all(c["passed"] for c in js["checks"])


def test_recorded_reference_cases_match_python():
    demo = _load_demo()
    js = _run_js(
        """
        const M = require('./carbon-static/model.js');
        const results = M.PYTHON_REFERENCE_CASES.map(c => {
          const out = M.runModel(c.weights, c.pixel_size_m);
          return {
            id: c.id,
            weights: c.weights,
            pixel_size_m: c.pixel_size_m,
            recorded_area: c.vegetated_area_m2,
            recorded_rate: c.rate_kgco2_m2_yr,
            recorded_output: c.output_kgco2_yr,
            js_area: out.vegetated_area_m2,
            js_rate: out.rate_kgco2_m2_yr,
            js_output: out.output_kgco2_yr,
          };
        });
        console.log(JSON.stringify(results));
        """
    )

    for case in js:
        py = demo.run_model(case["weights"], case["pixel_size_m"])
        assert case["recorded_area"] == py["vegetated_area_m2"]
        assert case["js_area"] == py["vegetated_area_m2"]
        assert case["recorded_rate"] == pytest.approx(py["rate_kgco2_m2_yr"], abs=1e-9)
        assert case["js_rate"] == pytest.approx(py["rate_kgco2_m2_yr"], abs=1e-12)
        assert case["recorded_output"] == pytest.approx(py["output_kgco2_yr"], abs=1e-8)
        assert case["js_output"] == pytest.approx(py["output_kgco2_yr"], abs=1e-12)


def test_static_exhibit_is_self_contained_and_discloses_caveats():
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = MODEL_JS.read_text(encoding="utf-8")

    # No external URLs, CDNs, or fetch calls
    assert not re.search(r"https?://", html)
    assert not re.search(r"https?://", js)
    assert "fetch(" not in html
    assert "fetch(" not in js

    # Key disclosures & numbers preserved
    for phrase in ("not measured NDVI", "not field-validated", "0.170", "0.097", "768"):
        assert phrase in html
    assert "e9e79a7" in html
    assert "b4ef138" in html
