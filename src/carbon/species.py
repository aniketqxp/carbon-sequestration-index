"""
carbon/species.py
-----------------
Synthetic vegetation species data model and NDVI-based species probability
assignment.

The species parameters (biomass, sequestration rate, NDVI range, etc.) are
literature-informed estimates for a temperate/suburban environment.  They are
intentionally conservative to avoid over-reporting carbon sequestration for
urban canopy analyses.

References:
  - Jenkins et al. (2003). National-scale biomass estimators for United States
    tree species. Forest Science, 49(1), 12-35.
  - Nowak & Crane (2002). Carbon storage and sequestration by urban trees in
    the USA. Environmental Pollution, 116(3), 381-389.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Species data
# ---------------------------------------------------------------------------

def create_species_data() -> dict:
    """
    Return a dictionary of synthetic species parameters.

    Each entry represents a vegetation type commonly found in suburban / peri-
    urban landscapes.  Parameters are used by the carbon estimation pipeline.

    Schema per species:
        type            (str)   : 'Tree', 'Shrub', or 'Grass'
        ndvi_range      (tuple) : (min_ndvi, max_ndvi) typical for the species
        biomass         (float) : Above-ground carbon biomass in kgC/m²
        seq_rate        (float) : Annual sequestration as a fraction of biomass
        height          (tuple) : (min_height_m, max_height_m)
        canopy_factor   (float) : Relative canopy density multiplier
        default_coverage(float) : Prior probability weight for NDVI assignment
    """
    return {
        "Oak": {
            "type": "Tree",
            "ndvi_range": (0.7, 0.9),
            "biomass": 18.0,           # kgC/m²
            "seq_rate": 0.025,         # 2.5 % of biomass / year
            "height": (15, 25),
            "canopy_factor": 1.8,
            "default_coverage": 0.30,
        },
        "Pine": {
            "type": "Tree",
            "ndvi_range": (0.6, 0.8),
            "biomass": 12.5,
            "seq_rate": 0.03,          # Faster growth rate
            "height": (10, 20),
            "canopy_factor": 1.5,
            "default_coverage": 0.25,
        },
        "Maple": {
            "type": "Tree",
            "ndvi_range": (0.5, 0.7),
            "biomass": 10.0,
            "seq_rate": 0.02,
            "height": (8, 15),
            "canopy_factor": 1.2,
            "default_coverage": 0.15,
        },
        "Rhododendron": {
            "type": "Shrub",
            "ndvi_range": (0.4, 0.6),
            "biomass": 3.0,
            "seq_rate": 0.015,
            "height": (2, 4),
            "canopy_factor": 0.7,
            "default_coverage": 0.15,
        },
        "Juniper": {
            "type": "Shrub",
            "ndvi_range": (0.3, 0.5),
            "biomass": 2.0,
            "seq_rate": 0.01,
            "height": (1, 3),
            "canopy_factor": 0.5,
            "default_coverage": 0.10,
        },
        "Fescue": {
            "type": "Grass",
            "ndvi_range": (0.1, 0.3),
            "biomass": 0.5,
            "seq_rate": 0.02,          # Fast turnover compensates low biomass
            "height": (0.1, 0.3),
            "canopy_factor": 0.2,
            "default_coverage": 0.05,
        },
    }


def get_species_data_table() -> pd.DataFrame:
    """
    Return species parameters as a tidy DataFrame suitable for display.

    Returns:
        DataFrame with columns: Species, Type, NDVI Range, Biomass (kgC/m²),
        Seq Rate (fraction of biomass/yr), Height (m), Coverage (%).
    """
    species_data = create_species_data()
    rows = []
    for species, data in species_data.items():
        rows.append(
            {
                "Species": species,
                "Type": data["type"],
                "NDVI Range": f"{data['ndvi_range'][0]:.1f}–{data['ndvi_range'][1]:.1f}",
                "Biomass (kgC/m²)": data["biomass"],
                "Seq Rate (fraction of biomass/yr)": data["seq_rate"],
                "Height (m)": f"{data['height'][0]}–{data['height'][1]}",
                "Coverage (%)": f"{data['default_coverage'] * 100:.0f}%",
            }
        )
    return pd.DataFrame(rows)


def _as_finite_real(value: object, label: str) -> float:
    """Validate that value is a finite real scalar (excluding booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, np.number)):
        raise ValueError(f"{label} must be a finite real number.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{label} must be a finite real number.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{label} must be a finite real number.")
    return scalar


def validate_species_data(species_data: Mapping) -> dict[str, tuple[float, float]]:
    """
    Validate species priors and NDVI ranges used for probability assignment.

    Returns a mapping ``{species_name: (coverage, midpoint_ndvi)}``.
    Raises ``ValueError`` if the mapping is empty, any prior weight is
    negative or non-finite, any NDVI range is invalid, or all weights are zero.
    """
    if not isinstance(species_data, Mapping) or not species_data:
        raise ValueError("species_data must be a non-empty mapping.")

    validated: dict[str, tuple[float, float]] = {}
    has_positive_weight = False
    for name, data in species_data.items():
        if not isinstance(data, Mapping):
            raise ValueError(f"Species entry {name!r} must be a mapping.")
        if "default_coverage" not in data or "ndvi_range" not in data:
            raise ValueError(
                f"Species entry {name!r} must define 'default_coverage' and 'ndvi_range'."
            )

        coverage = _as_finite_real(
            data["default_coverage"], f"Coverage weight for {name!r}"
        )
        if coverage < 0.0:
            raise ValueError(f"Coverage weight for {name!r} must be non-negative.")

        ndvi_range = data["ndvi_range"]
        if isinstance(ndvi_range, (str, bytes)) or not hasattr(ndvi_range, "__len__"):
            raise ValueError(f"NDVI range for {name!r} must be a pair of numbers.")
        if len(ndvi_range) != 2:
            raise ValueError(f"NDVI range for {name!r} must have exactly two values.")
        lo = _as_finite_real(ndvi_range[0], f"NDVI range minimum for {name!r}")
        hi = _as_finite_real(ndvi_range[1], f"NDVI range maximum for {name!r}")
        if not (-1.0 <= lo <= hi <= 1.0):
            raise ValueError(
                f"NDVI range for {name!r} must satisfy -1 <= min <= max <= 1."
            )

        if coverage > 0.0:
            has_positive_weight = True
        validated[name] = (coverage, 0.5 * (lo + hi))

    if not has_positive_weight:
        raise ValueError("At least one species coverage weight must be positive.")

    return validated


# ---------------------------------------------------------------------------
# Species probability assignment
# ---------------------------------------------------------------------------

PROBABILITY_SIGMA = 0.15


def prepare_species_arrays(
    validated: Mapping[str, tuple[float, float]],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert validated species parameters into contiguous NumPy arrays for
    repeated log-space probability evaluation.

    Returns ``(names, active_mask, active_log_coverage, active_mu)``.
    Zero-weight species are excluded from ``active_log_coverage`` and
    ``active_mu`` so callers never evaluate ``log(0)``.
    """
    names = list(validated)
    coverages = np.fromiter(
        (validated[name][0] for name in names), dtype=np.float64, count=len(names)
    )
    mus = np.fromiter(
        (validated[name][1] for name in names), dtype=np.float64, count=len(names)
    )
    active_mask = coverages > 0.0
    active_log_cov = np.log(coverages[active_mask])
    active_mu = mus[active_mask]
    return names, active_mask, active_log_cov, active_mu


def compute_active_probabilities(
    ndvi_values: np.ndarray,
    active_log_cov: np.ndarray,
    active_mu: np.ndarray,
) -> np.ndarray:
    """
    Compute normalised probabilities for active (positive-prior) species over
    a 1-D float64 array of validated NDVI values in ``[-1, 1]``.

    Uses a per-row max-log shift so extreme valid priors neither overflow nor
    underflow to all-zero weights. Returns shape ``(n_values, n_active)``.
    """
    inv_two_sigma2 = 1.0 / (2.0 * PROBABILITY_SIGMA * PROBABILITY_SIGMA)
    diff = ndvi_values[:, None] - active_mu[None, :]
    log_weights = active_log_cov[None, :] - (diff * diff) * inv_two_sigma2
    max_log = np.max(log_weights, axis=1, keepdims=True)
    shifted = np.exp(log_weights - max_log)
    totals = np.sum(shifted, axis=1, keepdims=True)
    return shifted / totals


def calculate_species_probabilities(ndvi: float, species_data: dict) -> dict[str, float]:
    """
    Assign per-species probabilities for a single pixel using a Gaussian
    likelihood weighted by each species' prior coverage.

    The probability of species *s* at NDVI value *v* is:

        P(s | v) ∝ coverage(s) · exp( -(v - μ_s)² / (2 σ²) )

    where μ_s is the midpoint of the species' NDVI range and σ = 0.15.
    Evaluation is performed in log-space (log-sum-exp shift) so extreme valid
    priors do not overflow or underflow to all-zero probabilities.

    Args:
        ndvi:         NDVI value for the pixel (float in [-1, 1]).
        species_data: Dict returned by :func:`create_species_data`.

    Returns:
        Normalised probability dict {species_name: probability}.
    """
    ndvi_val = _as_finite_real(ndvi, "ndvi")
    if not (-1.0 <= ndvi_val <= 1.0):
        raise ValueError("ndvi must be in [-1, 1].")

    validated = validate_species_data(species_data)

    sigma = PROBABILITY_SIGMA
    inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)
    log_weights: dict[str, float] = {}
    for name, (coverage, mu) in validated.items():
        if coverage > 0.0:
            diff = ndvi_val - mu
            log_weights[name] = math.log(coverage) - (diff * diff) * inv_two_sigma2

    max_log = max(log_weights.values())
    shifted = {name: math.exp(lw - max_log) for name, lw in log_weights.items()}
    total = math.fsum(shifted.values())

    return {
        name: (shifted[name] / total if name in shifted else 0.0)
        for name in validated
    }
