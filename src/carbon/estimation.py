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
    calculate_species_probabilities,
    create_species_data,
    validate_species_data,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CO2_CONVERSION_FACTOR = 3.67   # kgCO₂ per kgC (molecular weight ratio)
URBAN_EFFICIENCY_FACTOR = 0.65  # Accounts for stress / maintenance losses in
                                 # suburban environments (conservative estimate)


# ---------------------------------------------------------------------------
# Main estimation function
# ---------------------------------------------------------------------------

def estimate_carbon(
    vegetation_mask: np.ndarray,
    ndvi: np.ndarray,
    pixel_area_m2: float = 0.25,
    return_co2: bool = True,
    species_data: dict | None = None,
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

    Returns:
        total_carbon: Scalar total sequestration across all vegetated pixels.
        carbon_map:   2-D float32 array of per-pixel sequestration values.
    """
    if species_data is None:
        species_data = create_species_data()
    validate_species_data(species_data)

    if isinstance(pixel_area_m2, (bool, np.bool_)) or not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise ValueError("pixel_area_m2 must be a positive finite number.")

    vegetation_mask = np.asarray(vegetation_mask)
    ndvi = np.asarray(ndvi)
    if vegetation_mask.shape != ndvi.shape:
        raise ValueError("vegetation_mask and ndvi must have the same shape.")

    for name, data in species_data.items():
        max_ndvi = float(data["ndvi_range"][1])
        if max_ndvi <= 0.0:
            raise ValueError(f"NDVI range maximum for {name!r} must be positive.")
        if not np.isfinite(data["biomass"]) or data["biomass"] < 0:
            raise ValueError(f"Biomass for {name!r} must be non-negative and finite.")
        if not np.isfinite(data["seq_rate"]) or data["seq_rate"] < 0:
            raise ValueError(f"Sequestration rate for {name!r} must be non-negative and finite.")

    total_carbon = 0.0
    carbon_map = np.zeros_like(vegetation_mask, dtype=np.float32)

    veg_mask = vegetation_mask > 0
    if not np.all(np.isfinite(ndvi[veg_mask])):
        raise ValueError("Masked ndvi values must be finite.")

    veg_pixels = np.where(veg_mask)

    for y, x in zip(*veg_pixels):
        pixel_ndvi = ndvi[y, x]
        if pixel_ndvi <= 0:
            continue

        probs = calculate_species_probabilities(pixel_ndvi, species_data)
        pixel_carbon = 0.0

        for species, prob in probs.items():
            data = species_data[species]
            max_ndvi = data["ndvi_range"][1]
            ndvi_factor = np.clip(pixel_ndvi / max_ndvi, 0.3, 1.0)
            adj_biomass = data["biomass"] * ndvi_factor
            annual_seq = adj_biomass * data["seq_rate"]
            pixel_carbon += prob * annual_seq

        pixel_carbon *= pixel_area_m2 * URBAN_EFFICIENCY_FACTOR
        if return_co2:
            pixel_carbon *= CO2_CONVERSION_FACTOR

        carbon_map[y, x] = pixel_carbon
        total_carbon += pixel_carbon

    return total_carbon, carbon_map


# ---------------------------------------------------------------------------
# Species mix
# ---------------------------------------------------------------------------

def species_mix(
    vegetation_mask: np.ndarray,
    ndvi: np.ndarray,
    species_data: dict,
) -> dict[str, float]:
    """
    Mean species weight over the pixels that estimate_carbon() counts
    (inside the mask with a positive proxy). Empty dict if there are none.
    """
    validate_species_data(species_data)

    vegetation_mask = np.asarray(vegetation_mask)
    ndvi = np.asarray(ndvi)
    if vegetation_mask.shape != ndvi.shape:
        raise ValueError("vegetation_mask and ndvi must have the same shape.")

    veg_mask = vegetation_mask > 0
    if not np.all(np.isfinite(ndvi[veg_mask])):
        raise ValueError("Masked ndvi values must be finite.")

    values, counts = np.unique(
        ndvi[veg_mask & (ndvi > 0)], return_counts=True
    )
    if values.size == 0:
        return {}

    mix = dict.fromkeys(species_data, 0.0)
    for value, count in zip(values, counts):
        for name, prob in calculate_species_probabilities(value, species_data).items():
            mix[name] += float(prob * count)

    n = counts.sum()
    return {name: total / n for name, total in mix.items()}
