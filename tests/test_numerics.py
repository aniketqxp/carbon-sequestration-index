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


def test_pipeline_uses_raw_proxy_explicit_area_and_species(monkeypatch):
    """Uniform (50,150,0) has raw proxy 0.5; 1000 px at 0.25 m2 is 0.025 ha."""
    image = np.zeros((20, 50, 3), dtype=np.uint8)
    image[:] = (50, 150, 0)

    cv2 = MagicMock()
    cv2.imread.return_value = image
    cv2.cvtColor.side_effect = lambda arr, code: arr
    cv2.applyColorMap.side_effect = lambda arr, cmap: np.stack([arr] * 3, axis=-1)

    rasterio = MagicMock()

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
    from src.carbon.species import create_species_data

    oak_only = create_species_data()
    for name, data in oak_only.items():
        data["default_coverage"] = float(name == "Oak")
    out = image_io.process_image(
        "unused.jp2", "unused.tif", pixel_area_m2=0.25, species_data=oak_only
    )

    results = out["results"]
    assert results["Vegetated Area"] == "0.0250 hectares"
    assert results["Mean Raw RGB Proxy (vegetated, unitless)"] == "0.500"
    assert out["species_mix"]["Oak"] == pytest.approx(1.0)
    assert not {"csi", "total_carbon", "interpretation"} & set(out)

    with pytest.raises(ValueError):
        image_io.process_image("unused.jp2", "unused.tif", pixel_area_m2=0)

    with pytest.raises(ValueError):
        image_io.process_image("unused.jp2", "unused.tif", pixel_area_m2=True)

    for name in ("src.utils.image_io", "src.vegetation.detection"):
        sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# Species probability validation & numerical stability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_ndvi",
    [float("nan"), float("inf"), float("-inf"), -1.01, 1.01, True, "0.5"],
)
def test_species_probabilities_rejects_invalid_ndvi(bad_ndvi):
    from src.carbon.species import calculate_species_probabilities, create_species_data

    with pytest.raises(ValueError):
        calculate_species_probabilities(bad_ndvi, create_species_data())


@pytest.mark.parametrize(
    "bad_coverage",
    [-0.1, float("nan"), float("inf"), float("-inf"), True, "0.3"],
)
def test_species_probabilities_rejects_invalid_coverage(bad_coverage):
    from src.carbon.species import calculate_species_probabilities, create_species_data

    species = create_species_data()
    species["Oak"]["default_coverage"] = bad_coverage
    with pytest.raises(ValueError):
        calculate_species_probabilities(0.5, species)


def test_species_probabilities_rejects_empty_and_all_zero_species():
    from src.carbon.species import calculate_species_probabilities, create_species_data

    with pytest.raises(ValueError):
        calculate_species_probabilities(0.5, {})

    all_zero = create_species_data()
    for data in all_zero.values():
        data["default_coverage"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        calculate_species_probabilities(0.5, all_zero)


@pytest.mark.parametrize(
    "bad_range",
    [(0.8, 0.4), (0.2, 1.2), (-1.2, 0.2), (0.5,), (float("nan"), 0.5), (0.1, float("inf")), (False, 0.5), "0.1-0.5"],
)
def test_species_probabilities_rejects_invalid_ndvi_range(bad_range):
    from src.carbon.species import calculate_species_probabilities, create_species_data

    species = create_species_data()
    species["Oak"]["ndvi_range"] = bad_range
    with pytest.raises(ValueError):
        calculate_species_probabilities(0.5, species)


def test_species_probabilities_rejects_missing_keys_and_bad_entry():
    from src.carbon.species import calculate_species_probabilities

    with pytest.raises(ValueError):
        calculate_species_probabilities(0.5, {"Oak": {"default_coverage": 1.0}})
    with pytest.raises(ValueError):
        calculate_species_probabilities(0.5, {"Oak": {"ndvi_range": (0.7, 0.9)}})
    with pytest.raises(ValueError):
        calculate_species_probabilities(0.5, {"Oak": "not-a-mapping"})


def test_species_probabilities_handles_extreme_valid_priors():
    from src.carbon.species import calculate_species_probabilities

    huge = {
        "Oak": {"ndvi_range": (0.7, 0.9), "default_coverage": 1e308},
        "Pine": {"ndvi_range": (0.7, 0.9), "default_coverage": 1e308},
    }
    p_huge = calculate_species_probabilities(0.8, huge)
    assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in p_huge.values())
    assert p_huge["Oak"] == pytest.approx(0.5)
    assert p_huge["Pine"] == pytest.approx(0.5)

    tiny = {
        "Oak": {"ndvi_range": (0.7, 0.9), "default_coverage": 1e-320},
        "Pine": {"ndvi_range": (0.7, 0.9), "default_coverage": 1e-320},
    }
    # At ndvi=-1.0 naive exp(-72) * 1e-320 underflows to 0.0 for both species.
    p_tiny = calculate_species_probabilities(-1.0, tiny)
    assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in p_tiny.values())
    assert p_tiny["Oak"] == pytest.approx(0.5)
    assert p_tiny["Pine"] == pytest.approx(0.5)

    disparate = {
        "Oak": {"ndvi_range": (0.7, 0.9), "default_coverage": 1e300},
        "Fescue": {"ndvi_range": (0.1, 0.3), "default_coverage": 1.0},
    }
    p_disp = calculate_species_probabilities(0.2, disparate)
    assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in p_disp.values())
    assert sum(p_disp.values()) == pytest.approx(1.0)
    assert p_disp["Oak"] == pytest.approx(1.0)


def test_species_probabilities_zero_weight_species_stay_exact_zero():
    from src.carbon.species import calculate_species_probabilities, create_species_data

    species = create_species_data()
    species["Fescue"]["default_coverage"] = 0.0
    species["Juniper"]["default_coverage"] = 0.0
    probs = calculate_species_probabilities(0.2, species)
    assert probs["Fescue"] == 0.0
    assert probs["Juniper"] == 0.0
    assert sum(probs.values()) == pytest.approx(1.0)

    oak_only = create_species_data()
    for name, data in oak_only.items():
        data["default_coverage"] = 1.0 if name == "Oak" else 0.0
    probs_oak = calculate_species_probabilities(0.1, oak_only)
    assert probs_oak["Oak"] == pytest.approx(1.0)
    assert all(v == 0.0 for k, v in probs_oak.items() if k != "Oak")


@pytest.mark.parametrize("ndvi", [-1.0, 0.0, 0.4, 0.7, 1.0])
def test_species_probabilities_matches_baseline_formula(ndvi):
    from src.carbon.species import calculate_species_probabilities, create_species_data

    species = create_species_data()
    expected_raw = {
        name: d["default_coverage"] * np.exp(-((ndvi - np.mean(d["ndvi_range"])) ** 2) / (2 * 0.15 ** 2))
        for name, d in species.items()
    }
    total = sum(expected_raw.values())
    expected = {k: v / total for k, v in expected_raw.items()}

    actual = calculate_species_probabilities(ndvi, species)
    assert set(actual) == set(expected)
    for name in expected:
        assert actual[name] == pytest.approx(expected[name], abs=1e-14)


def test_estimation_and_mix_handle_empty_masks_and_validate_inputs():
    from src.carbon.estimation import estimate_carbon, species_mix
    from src.carbon.species import create_species_data

    species = create_species_data()
    empty_mask = np.zeros((3, 4), dtype=np.uint8)
    ndvi = np.full((3, 4), 0.5, dtype=float)

    total, cmap = estimate_carbon(empty_mask, ndvi, 1.0, species_data=species)
    assert total == 0.0
    assert np.array_equal(cmap, np.zeros_like(empty_mask, dtype=np.float32))
    assert species_mix(empty_mask, ndvi, species) == {}

    zero_mask = np.zeros((0, 0), dtype=np.uint8)
    zero_ndvi = np.zeros((0, 0), dtype=float)
    z_total, z_map = estimate_carbon(zero_mask, zero_ndvi, 1.0, species_data=species)
    assert z_total == 0.0
    assert z_map.shape == (0, 0)
    assert species_mix(zero_mask, zero_ndvi, species) == {}

    bad_species = create_species_data()
    bad_species["Oak"]["default_coverage"] = -1.0
    with pytest.raises(ValueError):
        estimate_carbon(empty_mask, ndvi, 1.0, species_data=bad_species)
    with pytest.raises(ValueError):
        species_mix(empty_mask, ndvi, bad_species)

    one_mask = np.ones((1, 1), dtype=np.uint8)
    nan_ndvi = np.array([[float("nan")]])
    with pytest.raises(ValueError):
        estimate_carbon(one_mask, nan_ndvi, 1.0, species_data=species)
    with pytest.raises(ValueError):
        species_mix(one_mask, nan_ndvi, species)

    with pytest.raises(ValueError):
        estimate_carbon(one_mask, np.zeros((1, 2)), 1.0, species_data=species)
    with pytest.raises(ValueError):
        species_mix(one_mask, np.zeros((1, 2)), species)

    with pytest.raises(ValueError):
        estimate_carbon(one_mask, np.full((1, 1), 0.5), True, species_data=species)

    zero_max_species = create_species_data()
    zero_max_species["Oak"]["ndvi_range"] = (-0.5, 0.0)
    with pytest.raises(ValueError):
        estimate_carbon(one_mask, np.full((1, 1), 0.5), 1.0, species_data=zero_max_species)


# ---------------------------------------------------------------------------
# Vectorized / chunked estimator parity & chunk-boundary tests
# ---------------------------------------------------------------------------

def _scalar_reference(mask, ndvi, pixel_area_m2, species_data, return_co2=True):
    """Independent per-pixel scalar reference matching the documented formula."""
    from src.carbon.estimation import CO2_CONVERSION_FACTOR, URBAN_EFFICIENCY_FACTOR
    from src.carbon.species import calculate_species_probabilities

    cmap = np.zeros_like(mask, dtype=np.float32)
    total = 0.0
    mix = dict.fromkeys(species_data, 0.0)
    counted = 0

    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            if mask[y, x] <= 0:
                continue
            v = float(ndvi[y, x])
            if v <= 0.0:
                continue
            probs = calculate_species_probabilities(v, species_data)
            pixel_c = 0.0
            for name, prob in probs.items():
                data = species_data[name]
                factor = min(max(v / data["ndvi_range"][1], 0.3), 1.0)
                pixel_c += prob * data["biomass"] * factor * data["seq_rate"]
                mix[name] += prob
            pixel_c *= pixel_area_m2 * URBAN_EFFICIENCY_FACTOR
            if return_co2:
                pixel_c *= CO2_CONVERSION_FACTOR
            cmap[y, x] = pixel_c
            total += pixel_c
            counted += 1

    if counted == 0:
        return 0.0, cmap, {}
    return total, cmap, {k: v / counted for k, v in mix.items()}


@pytest.mark.parametrize("return_co2", [True, False])
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 16, 16384])
def test_estimate_and_mix_match_scalar_reference_across_chunks(return_co2, chunk_size):
    from src.carbon.estimation import estimate_carbon, species_mix
    from src.carbon.species import create_species_data

    # 5x5 grid with 18 active pixels (> chunk_size=1..16),
    # including clipping boundaries (low 0.01, ~0.3*max, mid, 1.0) and non-positive masked values.
    ndvi = np.array([
        [-0.2,  0.0,  0.01, 0.05, 0.12],
        [ 0.15, 0.21, 0.27, 0.30, 0.35],
        [ 0.42, 0.50, 0.58, 0.63, 0.70],
        [ 0.75, 0.80, 0.90, 0.95, 1.00],
        [ 0.27, 0.50, 0.70, 0.90, -0.5],
    ], dtype=np.float64)
    mask = np.ones((5, 5), dtype=np.uint8)
    mask[0, 0] = 1   # masked negative -> ignored
    mask[0, 1] = 1   # masked zero -> ignored
    mask[4, 0] = 0   # unmasked positive -> ignored
    mask[4, 1] = 0   # unmasked positive -> ignored
    mask[4, 2] = 0
    mask[4, 3] = 0
    mask[4, 4] = 1   # masked negative -> ignored
    # Remaining masked positive: 18 pixels.
    assert int(((mask > 0) & (ndvi > 0)).sum()) == 18

    species = create_species_data()
    ref_total, ref_map, ref_mix = _scalar_reference(mask, ndvi, 0.25, species, return_co2)
    got_total, got_map = estimate_carbon(
        mask, ndvi, 0.25, return_co2=return_co2, species_data=species, chunk_size=chunk_size
    )
    got_mix = species_mix(mask, ndvi, species, chunk_size=chunk_size)

    assert got_map.dtype == np.float32
    np.testing.assert_allclose(got_map, ref_map, rtol=1e-6, atol=1e-7)
    assert got_total == pytest.approx(ref_total, rel=1e-12, abs=1e-12)
    assert set(got_mix) == set(ref_mix)
    for name in ref_mix:
        assert got_mix[name] == pytest.approx(ref_mix[name], abs=1e-12)


@pytest.mark.parametrize("prior_mode", ["huge", "tiny", "disparate", "zero_subset"])
def test_estimate_and_mix_match_scalar_reference_on_extreme_and_zero_priors(prior_mode):
    from src.carbon.estimation import estimate_carbon, species_mix
    from src.carbon.species import create_species_data

    species = create_species_data()
    if prior_mode == "huge":
        for d in species.values():
            d["default_coverage"] = 1e308
    elif prior_mode == "tiny":
        for d in species.values():
            d["default_coverage"] = 1e-320
    elif prior_mode == "disparate":
        species["Oak"]["default_coverage"] = 1e300
        for name, d in species.items():
            if name != "Oak":
                d["default_coverage"] = 1.0
    elif prior_mode == "zero_subset":
        species["Fescue"]["default_coverage"] = 0.0
        species["Juniper"]["default_coverage"] = 0.0
        species["Maple"]["default_coverage"] = 0.0

    ndvi = np.array([[0.05, 0.25, 0.65], [0.85, 1.0, -0.3]], dtype=np.float64)
    mask = np.ones((2, 3), dtype=np.uint8)

    ref_total, ref_map, ref_mix = _scalar_reference(mask, ndvi, 1.0, species, True)
    got_total, got_map = estimate_carbon(mask, ndvi, 1.0, species_data=species, chunk_size=2)
    got_mix = species_mix(mask, ndvi, species, chunk_size=2)

    assert got_map.dtype == np.float32
    assert np.all(np.isfinite(got_map))
    assert np.isfinite(got_total)
    np.testing.assert_allclose(got_map, ref_map, rtol=1e-6, atol=1e-7)
    assert got_total == pytest.approx(ref_total, rel=1e-12, abs=1e-12)
    for name in ref_mix:
        assert got_mix[name] == pytest.approx(ref_mix[name], abs=1e-12)
        if species[name]["default_coverage"] == 0.0:
            assert got_mix[name] == 0.0


def test_estimate_and_mix_validate_species_once_per_call(monkeypatch):
    import src.carbon.estimation as est
    from src.carbon.species import create_species_data

    calls = 0
    real_validate = est.validate_species_data

    def counting_validate(species_data):
        nonlocal calls
        calls += 1
        return real_validate(species_data)

    monkeypatch.setattr(est, "validate_species_data", counting_validate)

    mask = np.ones((10, 10), dtype=np.uint8)
    ndvi = np.linspace(0.05, 0.95, 100).reshape(10, 10)
    species = create_species_data()

    est.estimate_carbon(mask, ndvi, 1.0, species_data=species, chunk_size=16)
    assert calls == 1

    est.species_mix(mask, ndvi, species, chunk_size=16)
    assert calls == 2


@pytest.mark.parametrize("bad_chunk", [0, -5, True, 2.5, "16"])
def test_estimate_and_mix_reject_invalid_chunk_size(bad_chunk):
    from src.carbon.estimation import estimate_carbon, species_mix
    from src.carbon.species import create_species_data

    mask = np.ones((1, 1), dtype=np.uint8)
    ndvi = np.array([[0.5]])
    species = create_species_data()
    with pytest.raises(ValueError):
        estimate_carbon(mask, ndvi, 1.0, species_data=species, chunk_size=bad_chunk)
    with pytest.raises(ValueError):
        species_mix(mask, ndvi, species, chunk_size=bad_chunk)


def test_estimate_and_mix_reject_out_of_range_and_bool_ndvi():
    from src.carbon.estimation import estimate_carbon, species_mix
    from src.carbon.species import create_species_data

    mask = np.ones((1, 1), dtype=np.uint8)
    species = create_species_data()
    for bad_ndvi in (np.array([[1.2]]), np.array([[-1.2]]), np.array([[True]])):
        with pytest.raises(ValueError):
            estimate_carbon(mask, bad_ndvi, 1.0, species_data=species)
        with pytest.raises(ValueError):
            species_mix(mask, bad_ndvi, species)

    bad_biomass = create_species_data()
    bad_biomass["Oak"]["biomass"] = -1.0
    with pytest.raises(ValueError):
        estimate_carbon(mask, np.array([[0.5]]), 1.0, species_data=bad_biomass)

    bad_seq = create_species_data()
    bad_seq["Oak"]["seq_rate"] = float("nan")
    with pytest.raises(ValueError):
        estimate_carbon(mask, np.array([[0.5]]), 1.0, species_data=bad_seq)


@pytest.mark.parametrize("mask_layout", ["c", "fortran", "transposed", "sliced"])
@pytest.mark.parametrize("ndvi_layout", ["c", "fortran", "transposed", "sliced"])
@pytest.mark.parametrize("chunk_size", [1, 7, 16384])
def test_estimate_and_mix_parity_for_noncontiguous_layouts(mask_layout, ndvi_layout, chunk_size):
    from src.carbon.estimation import estimate_carbon, species_mix
    from src.carbon.species import create_species_data

    def _to_layout(arr, layout):
        if layout == "c":
            return np.ascontiguousarray(arr)
        if layout == "fortran":
            return np.asfortranarray(arr)
        if layout == "transposed":
            return np.ascontiguousarray(arr.T).T
        if layout == "sliced":
            buf = np.zeros((arr.shape[0] * 2, arr.shape[1] * 2), dtype=arr.dtype)
            buf[::2, ::2] = arr
            return buf[::2, ::2]
        raise ValueError(layout)

    base_ndvi = np.array([
        [-0.2,  0.0,  0.01, 0.05, 0.12],
        [ 0.15, 0.21, 0.27, 0.30, 0.35],
        [ 0.42, 0.50, 0.58, 0.63, 0.70],
        [ 0.75, 0.80, 0.90, 0.95, 1.00],
        [ 0.27, 0.50, 0.70, 0.90, -0.5],
    ], dtype=np.float64)
    base_mask = np.ones((5, 5), dtype=np.uint8)
    base_mask[4, :4] = 0

    mask = _to_layout(base_mask, mask_layout)
    ndvi = _to_layout(base_ndvi, ndvi_layout)
    species = create_species_data()

    ref_total, ref_map, ref_mix = _scalar_reference(base_mask, base_ndvi, 0.25, species, True)
    got_total, got_map = estimate_carbon(
        mask, ndvi, 0.25, return_co2=True, species_data=species, chunk_size=chunk_size
    )
    got_mix = species_mix(mask, ndvi, species, chunk_size=chunk_size)

    assert got_map.dtype == np.float32
    assert got_map.flags.c_contiguous
    assert np.count_nonzero(got_map) == 18
    np.testing.assert_allclose(got_map, ref_map, rtol=1e-6, atol=1e-7)
    assert got_total == pytest.approx(ref_total, rel=1e-12, abs=1e-12)
    assert set(got_mix) == set(ref_mix)
    for name in ref_mix:
        assert got_mix[name] == pytest.approx(ref_mix[name], abs=1e-12)
