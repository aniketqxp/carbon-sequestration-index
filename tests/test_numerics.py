"""
Deterministic synthetic checks for the RGB pseudo-NDVI proxy and its numerics.

Needs only numpy, pandas, matplotlib and pytest:
    python -m pytest tests/test_numerics.py

The last test stubs OpenCV, rasterio and detectree, so it checks how
process_image wires values together, not image decoding or tree detection.
"""

import sys
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.vegetation.ndvi import calculate_ndvi_from_rgb


def _pixel(r, g, b):
    return np.array([[[r, g, b]]], dtype=np.uint8)


@pytest.mark.parametrize(
    "rgb, expected",
    [
        ((255, 0, 0), -1.0),
        ((0, 255, 0), 1.0),
        ((0, 0, 255), 0.0),
        ((50, 150, 0), 0.5),
        ((0, 150, 50), 0.75),
        ((255, 255, 255), 0.0),  # uint8 inputs must not overflow when summed
        ((0, 0, 0), 0.0),        # no divide-by-zero
    ],
)
def test_proxy_uses_rgb_channel_order(rgb, expected):
    assert calculate_ndvi_from_rgb(_pixel(*rgb))[0, 0] == pytest.approx(expected)


def test_uniform_negative_region_is_clamped():
    from src.vegetation.ndvi import normalise_masked_ndvi

    ndvi = np.full((2, 2), -0.4)
    out = normalise_masked_ndvi(ndvi, np.ones((2, 2), dtype=np.uint8))
    assert np.array_equal(out, np.zeros((2, 2)))


def test_normalisation_keeps_existing_stretch_and_uniform_positive():
    from src.vegetation.ndvi import normalise_masked_ndvi

    mask = np.array([[1, 1, 1, 0]], dtype=np.uint8)
    stretched = normalise_masked_ndvi(np.array([[0.1, 0.2, 0.3, 0.9]]), mask)
    assert stretched == pytest.approx(np.array([[0.0, 0.5, 1.0, 0.0]]))

    uniform = normalise_masked_ndvi(np.full((1, 4), 0.2), mask)
    assert uniform == pytest.approx(np.array([[0.2, 0.2, 0.2, 0.0]]))


def test_species_table_labels_rate_as_fraction():
    from src.carbon.species import get_species_data_table

    assert "Seq Rate (fraction of biomass/yr)" in get_species_data_table().columns


def test_pipeline_region_rate_uses_actual_image_area(monkeypatch, tmp_path):
    """A 20x50 image at 1 m2/pixel is 0.1 ha, not the 100 ha sample tile."""
    image = np.zeros((20, 50, 3), dtype=np.uint8)
    image[:] = (50, 150, 0)

    cv2 = MagicMock()
    cv2.imread.return_value = image
    cv2.cvtColor.side_effect = lambda arr, code: arr
    cv2.applyColorMap.side_effect = lambda arr, cmap: np.stack([arr] * 3, axis=-1)

    rasterio = MagicMock()
    src = rasterio.open.return_value.__enter__.return_value
    src.transform = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    detectree = ModuleType("detectree")
    detectree.Classifier = MagicMock()
    detectree.Classifier.return_value.predict_img.return_value = np.ones((20, 50))

    for name, module in [("cv2", cv2), ("rasterio", rasterio), ("detectree", detectree)]:
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("src.utils.image_io", "src.vegetation.detection"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    from src.utils import image_io

    monkeypatch.setattr(
        image_io, "get_red_contour_mask",
        lambda pred, binary, min_area: pred.astype(np.uint8),
    )
    out = image_io.process_image("unused.jp2", "unused.tif")

    # Every pixel is vegetated, so both rates must agree.
    results = out["results"]
    assert out["vegetated_area"] == 1000
    assert out["total_carbon"] > 0
    assert results["Areal Rate (Total Region)"] == results["Areal Rate (Vegetated)"]

    for name in ("src.utils.image_io", "src.vegetation.detection"):
        sys.modules.pop(name, None)
