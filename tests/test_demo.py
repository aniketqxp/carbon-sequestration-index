"""Checks for carbon-demo/ and the app's wiring of the species controls."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = _load("carbon_demo_server", ROOT / "carbon-demo" / "server.py")


def test_live_checks_pass():
    assert [c["name"] for c in demo.run_checks() if not c["passed"]] == []


def test_raw_proxy_and_display_are_separate():
    out = demo.run_model(demo.default_weights(), 1.0)
    _, mask = demo.synthetic_tile()
    assert out["raw"][mask > 0].max() < 1.0
    assert out["display"][mask > 0].max() == pytest.approx(1.0)
    assert out["vegetated_area_m2"] == 768


@pytest.mark.parametrize("pixel_size", [0, -1, float("nan"), float("inf"), 101, True])
def test_bad_pixel_size_is_rejected(pixel_size):
    with pytest.raises(ValueError):
        demo.run_model(demo.default_weights(), pixel_size)


def test_bad_weights_are_rejected():
    zero = dict.fromkeys(demo.default_weights(), 0.0)
    for weights in (
        zero,
        {**zero, "Oak": -1.0},
        {**zero, "Oak": True},
        {**zero, "Oak": float("nan")},
        {**zero, "Oak": float("inf")},
        {**demo.default_weights(), "Fir": 1.0},
    ):
        with pytest.raises(ValueError):
            demo.run_model(weights, 1.0)


def test_extreme_valid_weights_stay_finite():
    huge = dict.fromkeys(demo.default_weights(), 1e308)
    out = demo.run_model(huge, 1.0)
    assert np.isfinite(out["output_kgco2_yr"])
    assert np.isfinite(out["rate_kgco2_m2_yr"])
    assert sum(out["mix"].values()) == pytest.approx(1.0)


def test_app_passes_controls_to_pipeline(monkeypatch):
    """Run app.main() with stand-in Streamlit; click RUN with edited sliders."""
    edited = {"Oak coverage": 5.0, "Fescue coverage": 30.0}

    st = MagicMock()
    st.session_state = type("State", (dict,), {
        "__getattr__": dict.__getitem__, "__setattr__": dict.__setitem__})()
    st.tabs.return_value = [MagicMock(), MagicMock()]
    st.columns.side_effect = lambda spec: [
        MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.selectbox.side_effect = lambda label, options, index: options[index]
    st.file_uploader.return_value = None
    st.slider.side_effect = lambda label, **kw: edited.get(label, kw["value"])
    st.number_input.return_value = 0.5
    st.button.return_value = True

    pipeline = ModuleType("src.utils.image_io")
    pipeline.save_uploaded_file = MagicMock()
    pipeline.process_image = MagicMock(side_effect=RuntimeError("stop here"))

    context = ModuleType("streamlit.runtime.scriptrunner")
    context.add_script_run_ctx = lambda thread: thread
    for name, module in {
        "streamlit": st,
        "streamlit.runtime": MagicMock(),
        "streamlit.runtime.scriptrunner": context,
        "cv2": MagicMock(imread=MagicMock(return_value=np.zeros((2, 2, 3), np.uint8)),
                         cvtColor=lambda img, code: img),
        "src.utils.image_io": pipeline,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    app = _load("app_under_test", ROOT / "app.py")
    app.main()

    _, kwargs = pipeline.process_image.call_args
    assert kwargs["pixel_area_m2"] == 0.25
    assert kwargs["species_data"]["Oak"]["default_coverage"] == pytest.approx(0.05)
    assert kwargs["species_data"]["Fescue"]["default_coverage"] == pytest.approx(0.30)

    # The report and CSV render from the pipeline's output shape.
    picture = np.zeros((2, 2, 3), np.uint8)
    results = {
        "results": {"Vegetated Area": "0.0001 hectares"},
        "species_mix": {"Oak": 1.0},
        **{k: picture for k in (
            "vegetation_mask", "segmentation_mask", "ndvi_image", "carbon_map")},
    }
    app.render_report_card(results)
    app.render_output_images(results)
    app.render_downloads(results)

    csv = st.download_button.call_args.kwargs["data"].decode("utf-8")
    assert "Species weight: Oak (%)" in csv and "Not measured NDVI" in csv
    assert "CSI" not in csv and "tCO" not in csv
