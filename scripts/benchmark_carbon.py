"""Reproducible microbenchmark for estimate_carbon and species_mix.

Uses a fixed, invented 256x256 synthetic fixture (not field data) to compare
the pre-#1146 per-pixel scalar loop (commit 3828dea) against the current
chunked vectorized implementation in src.carbon.estimation.

Reported timings are observed on the local runtime/platform/fixture only and
should not be read as universal speed claims.

Usage:
    python scripts/benchmark_carbon.py
    python scripts/benchmark_carbon.py --repeats 5 --chunk-size 16384
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.carbon.estimation import (  # noqa: E402
    CO2_CONVERSION_FACTOR,
    DEFAULT_CHUNK_SIZE,
    URBAN_EFFICIENCY_FACTOR,
    estimate_carbon,
    species_mix,
)
from src.carbon.species import (  # noqa: E402
    calculate_species_probabilities,
    create_species_data,
    validate_species_data,
)


def make_fixture(
    shape: tuple[int, int] = (256, 256),
    seed: int = 20270102,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic invented mask/proxy fixture in valid ranges."""
    rng = np.random.default_rng(seed)
    mask = (rng.random(shape) < 0.65).astype(np.uint8)
    ndvi = rng.uniform(-0.2, 1.0, size=shape).astype(np.float64)
    return mask, ndvi


def scalar_reference_estimate_carbon(
    vegetation_mask: np.ndarray,
    ndvi: np.ndarray,
    pixel_area_m2: float = 0.25,
    return_co2: bool = True,
    species_data: dict | None = None,
) -> tuple[float, np.ndarray]:
    """Scalar reference matching pre-#1146 src/carbon/estimation.py (3828dea)."""
    if species_data is None:
        species_data = create_species_data()
    validate_species_data(species_data)

    total_carbon = 0.0
    carbon_map = np.zeros(vegetation_mask.shape, dtype=np.float32)
    veg_mask = vegetation_mask > 0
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


def scalar_reference_species_mix(
    vegetation_mask: np.ndarray,
    ndvi: np.ndarray,
    species_data: dict,
) -> dict[str, float]:
    """Scalar reference matching pre-#1146 src/carbon/estimation.py (3828dea)."""
    validate_species_data(species_data)
    veg_mask = vegetation_mask > 0
    values, counts = np.unique(ndvi[veg_mask & (ndvi > 0)], return_counts=True)
    if values.size == 0:
        return {}

    mix = dict.fromkeys(species_data, 0.0)
    for value, count in zip(values, counts):
        for name, prob in calculate_species_probabilities(value, species_data).items():
            mix[name] += float(prob * count)

    n = counts.sum()
    return {name: total / n for name, total in mix.items()}


def _time_repeats(fn, repeats: int) -> list[float]:
    fn()  # warmup
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return samples


def _fmt_stats(name: str, samples: list[float]) -> str:
    med = statistics.median(samples)
    return (
        f"{name}: median={med * 1000:.3f} ms "
        f"(min={min(samples) * 1000:.3f} ms, max={max(samples) * 1000:.3f} ms, "
        f"samples_ms={[round(s * 1000, 3) for s in samples]})"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args()

    if args.repeats <= 0:
        raise ValueError("--repeats must be positive.")

    mask, ndvi = make_fixture()
    species = create_species_data()
    active_count = int(((mask > 0) & (ndvi > 0)).sum())

    # Parity check before timing
    ref_total, ref_map = scalar_reference_estimate_carbon(mask, ndvi, 0.25, True, species)
    vec_total, vec_map = estimate_carbon(
        mask, ndvi, 0.25, return_co2=True, species_data=species, chunk_size=args.chunk_size
    )
    ref_mix = scalar_reference_species_mix(mask, ndvi, species)
    vec_mix = species_mix(mask, ndvi, species, chunk_size=args.chunk_size)

    map_max_abs = float(np.max(np.abs(vec_map - ref_map)))
    map_allclose = bool(np.allclose(vec_map, ref_map, rtol=1e-6, atol=1e-7))
    total_abs = abs(vec_total - ref_total)
    total_rel = total_abs / abs(ref_total) if ref_total else 0.0
    mix_max_abs = max(abs(vec_mix[k] - ref_mix[k]) for k in ref_mix)

    # Timings
    ref_est_s = _time_repeats(
        lambda: scalar_reference_estimate_carbon(mask, ndvi, 0.25, True, species),
        args.repeats,
    )
    vec_est_s = _time_repeats(
        lambda: estimate_carbon(
            mask, ndvi, 0.25, return_co2=True, species_data=species, chunk_size=args.chunk_size
        ),
        args.repeats,
    )
    ref_mix_s = _time_repeats(
        lambda: scalar_reference_species_mix(mask, ndvi, species),
        args.repeats,
    )
    vec_mix_s = _time_repeats(
        lambda: species_mix(mask, ndvi, species, chunk_size=args.chunk_size),
        args.repeats,
    )

    print("fixture: invented 256x256, seed=20270102, mask_p=0.65, ndvi~U(-0.2, 1.0)")
    print(f"active_pixels: {active_count} / {mask.size}")
    print(f"chunk_size: {args.chunk_size}, repeats: {args.repeats} (+1 warmup)")
    print(f"python: {sys.version.splitlines()[0]}")
    print(f"platform: {platform.platform()}")
    print(f"numpy: {np.__version__}, pandas: {pd.__version__}")
    print("note: observed local timings on this fixture only; no universal speed claim.")
    print()
    print(
        f"parity estimate_carbon: map_allclose={map_allclose}, "
        f"map_max_abs={map_max_abs:.3e}, total_abs={total_abs:.3e}, total_rel={total_rel:.3e}, "
        f"c_contiguous={vec_map.flags.c_contiguous}"
    )
    print(f"parity species_mix: max_abs={mix_max_abs:.3e}")
    print()
    print(_fmt_stats("scalar_ref estimate_carbon", ref_est_s))
    print(_fmt_stats("vectorized estimate_carbon", vec_est_s))
    print(
        f"observed_ratio estimate_carbon (scalar/vectorized): "
        f"{statistics.median(ref_est_s) / statistics.median(vec_est_s):.1f}x"
    )
    print(_fmt_stats("scalar_ref species_mix", ref_mix_s))
    print(_fmt_stats("vectorized species_mix", vec_mix_s))
    print(
        f"observed_ratio species_mix (scalar/vectorized): "
        f"{statistics.median(ref_mix_s) / statistics.median(vec_mix_s):.1f}x"
    )

    if not map_allclose or total_rel > 1e-12 or mix_max_abs > 1e-12:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
