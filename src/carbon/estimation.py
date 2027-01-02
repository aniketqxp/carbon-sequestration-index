"""
carbon/estimation.py
--------------------
Core carbon sequestration estimation algorithms.

Pipeline:
  1. For each vegetated pixel, assign species weights from the raw RGB proxy.
  2. Compute a modelled annual uptake per pixel.
  3. Summarise the assumption-weighted species mix.

Units: biomass is kgC/m², sequestration rate is a fraction of biomass per year,
pixel area is m², so uptake is kgC/yr (kgCO₂/yr with the 3.67 factor). These
are outputs of unvalidated assumptions, not field measurements.
"""

from __future__ import annotations

import numpy as np

from src.carbon.species import (
    _as_finite_real,
    compute_active_probabilities,
    create_species_data,
    prepare_species_arrays,
    validate_species_data,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CO2_CONVERSION_FACTOR = 3.67   # kgCO₂ per kgC (molecular weight ratio)
URBAN_EFFICIENCY_FACTOR = 0.65  # Accounts for stress / maintenance losses in
                                 # suburban environments (conservative estimate)
DEFAULT_CHUNK_SIZE = 16384      # Bounded NumPy batch size for pixel processing


def _validate_chunk_size(chunk_size: int) -> int:
    if isinstance(chunk_size, (bool, np.bool_)) or not isinstance(chunk_size, (int, np.integer)):
        raise ValueError("chunk_size must be a positive integer.")
    size = int(chunk_size)
    if size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    return size


def _validate_masked_ndvi(
    vegetation_mask: np.ndarray,
    ndvi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate mask/ndvi shapes and return (mask_arr, veg_mask, ndvi_arr)."""
    mask_arr = np.asarray(vegetation_mask)
    ndvi_arr = np.asarray(ndvi)
    if mask_arr.shape != ndvi_arr.shape:
        raise ValueError("vegetation_mask and ndvi must have the same shape.")
    if (
        ndvi_arr.dtype == np.bool_
        or not np.issubdtype(ndvi_arr.dtype, np.number)
        or np.issubdtype(ndvi_arr.dtype, np.complexfloating)
    ):
        raise ValueError("ndvi must be a real numeric array.")

    veg_mask = mask_arr > 0
    if veg_mask.any():
        veg_ndvi = ndvi_arr[veg_mask]
        if not np.all(np.isfinite(veg_ndvi)):
            raise ValueError("Masked ndvi values must be finite.")
        if np.any((veg_ndvi < -1.0) | (veg_ndvi > 1.0)):
            raise ValueError("Masked ndvi values must be in [-1, 1].")
    return mask_arr, veg_mask, ndvi_arr


# ---------------------------------------------------------------------------
# Main estimation function
# ---------------------------------------------------------------------------

def estimate_carbon(
    vegetation_mask: np.ndarray,
    ndvi: np.ndarray,
    pixel_area_m2: float = 0.25,
    return_co2: bool = True,
    species_data: dict | None = None,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[float, np.ndarray]:
    """
    Estimate annual carbon sequestration for each vegetated pixel.

    For each pixel *p* in the vegetation mask:
      - Species probabilities P(s|NDVI_p) are computed (Gaussian model).
      - Per-species annual sequestration is: biomass(s) × ndvi_factor × seq_rate(s).
      - Weighted average is scaled to pixel area and the urban efficiency factor.
      - Optionally converted from kgC to kgCO₂e.

    Args:
        vegetation_mask: 2-D binary array (0 = non-veg, 1 = vegetation).
        ndvi:            2-D float array of raw (unstretched) proxy values.
        pixel_area_m2:   Physical area of one pixel in m².
        return_co2:      If True, output is in kgCO₂; otherwise kgC.
        species_data:    Species assumptions; defaults to create_species_data().
        chunk_size:      Maximum number of active pixels processed per batch.

    Returns:
        total_carbon: Scalar total sequestration across all vegetated pixels.
        carbon_map:   2-D float32 array of per-pixel sequestration values.
    """
    if species_data is None:
        species_data = create_species_data()
    validated = validate_species_data(species_data)
    batch_size = _validate_chunk_size(chunk_size)

    pixel_area = _as_finite_real(pixel_area_m2, "pixel_area_m2")
    if pixel_area <= 0.0:
        raise ValueError("pixel_area_m2 must be a positive finite number.")

    mask_arr, veg_mask, ndvi_arr = _validate_masked_ndvi(vegetation_mask, ndvi)

    max_ndvis = np.empty(len(validated), dtype=np.float64)
    biomasses = np.empty(len(validated), dtype=np.float64)
    seq_rates = np.empty(len(validated), dtype=np.float64)
    for i, name in enumerate(validated):
        data = species_data[name]
        max_ndvi = float(data["ndvi_range"][1])
        if max_ndvi <= 0.0:
            raise ValueError(f"NDVI range maximum for {name!r} must be positive.")
        biomass = _as_finite_real(data["biomass"], f"Biomass for {name!r}")
        if biomass < 0.0:
            raise ValueError(f"Biomass for {name!r} must be non-negative and finite.")
        seq_rate = _as_finite_real(data["seq_rate"], f"Sequestration rate for {name!r}")
        if seq_rate < 0.0:
            raise ValueError(f"Sequestration rate for {name!r} must be non-negative and finite.")
        max_ndvis[i] = max_ndvi
        biomasses[i] = biomass
        seq_rates[i] = seq_rate

    carbon_map = np.zeros(mask_arr.shape, dtype=np.float32)
    active_mask_2d = veg_mask & (ndvi_arr > 0)
    flat_indices = np.flatnonzero(active_mask_2d)
    if flat_indices.size == 0:
        return 0.0, carbon_map

    _, active_species, active_log_cov, active_mu = prepare_species_arrays(validated)
    active_max_ndvi = max_ndvis[active_species]
    active_biomass = biomasses[active_species]
    active_seq_rate = seq_rates[active_species]

    area_eff = pixel_area * URBAN_EFFICIENCY_FACTOR

    ndvi_flat = ndvi_arr.ravel(order="C")
    carbon_flat = carbon_map.ravel(order="C")
    total_carbon = 0.0

    for start in range(0, flat_indices.size, batch_size):
        idx = flat_indices[start:start + batch_size]
        x = ndvi_flat[idx].astype(np.float64, copy=False)
        probs = compute_active_probabilities(x, active_log_cov, active_mu)
        ndvi_factor = np.clip(x[:, None] / active_max_ndvi[None, :], 0.3, 1.0)
        annual_seq = (active_biomass[None, :] * ndvi_factor) * active_seq_rate[None, :]
        pixel_carbon = np.sum(probs * annual_seq, axis=1) * area_eff
        if return_co2:
            pixel_carbon *= CO2_CONVERSION_FACTOR
        carbon_flat[idx] = pixel_carbon.astype(np.float32)
        for val in pixel_carbon.tolist():
            total_carbon += val

    return total_carbon, carbon_map


# ---------------------------------------------------------------------------
# Species mix
# ---------------------------------------------------------------------------

def species_mix(
    vegetation_mask: np.ndarray,
    ndvi: np.ndarray,
    species_data: dict,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, float]:
    """
    Mean species weight over the pixels that estimate_carbon() counts
    (inside the mask with a positive proxy). Empty dict if there are none.
    """
    validated = validate_species_data(species_data)
    batch_size = _validate_chunk_size(chunk_size)
    _, veg_mask, ndvi_arr = _validate_masked_ndvi(vegetation_mask, ndvi)

    values, counts = np.unique(
        ndvi_arr[veg_mask & (ndvi_arr > 0)], return_counts=True
    )
    if values.size == 0:
        return {}

    names, active_species, active_log_cov, active_mu = prepare_species_arrays(validated)
    active_totals = np.zeros(active_log_cov.size, dtype=np.float64)

    for start in range(0, values.size, batch_size):
        v_chunk = values[start:start + batch_size].astype(np.float64, copy=False)
        c_chunk = counts[start:start + batch_size].astype(np.float64, copy=False)
        probs = compute_active_probabilities(v_chunk, active_log_cov, active_mu)
        active_totals += c_chunk @ probs

    n = float(np.sum(counts, dtype=np.float64))
    mix = dict.fromkeys(names, 0.0)
    active_names = [name for name, is_active in zip(names, active_species) if is_active]
    for name, total in zip(active_names, active_totals):
        mix[name] = float(total / n)
    return mix
