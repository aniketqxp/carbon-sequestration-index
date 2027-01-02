"""
Offline demo: synthetic RGB tile -> raw G-R proxy -> species assumptions.

    python carbon-demo/server.py        then open http://127.0.0.1:8765

Every number comes from the functions in src/ (the page only draws them).
Needs numpy and pandas. No imagery files, tree detection, or network access.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from src.carbon.estimation import (  # noqa: E402
    CO2_CONVERSION_FACTOR,
    URBAN_EFFICIENCY_FACTOR,
    estimate_carbon,
    species_mix,
)
from src.carbon.species import create_species_data, validate_species_data  # noqa: E402
from src.vegetation.ndvi import (  # noqa: E402
    calculate_ndvi_from_rgb,
    normalise_masked_ndvi,
)

PATCH_H, PATCH_W = 16, 12

# (name, RGB, counted as vegetation). The mask is set by construction.
PATCHES = [
    ("Bright canopy", (30, 160, 20), True),
    ("Canopy", (40, 110, 35), True),
    ("Olive shrub", (70, 120, 60), True),
    ("Grass", (110, 170, 60), True),
    ("Bare soil", (150, 110, 80), False),
    ("Road", (128, 128, 128), False),
    ("Red roof", (180, 60, 50), False),
    ("Water", (40, 70, 130), False),
]


def synthetic_tile() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 32x48 uint8 RGB tile (4x2 patches) and its mask."""
    image = np.zeros((2 * PATCH_H, 4 * PATCH_W, 3), dtype=np.int16)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for i, (_, rgb, vegetated) in enumerate(PATCHES):
        row, col = divmod(i, 4)
        area = (
            slice(row * PATCH_H, (row + 1) * PATCH_H),
            slice(col * PATCH_W, (col + 1) * PATCH_W),
        )
        image[area] = rgb
        mask[area] = vegetated

    # Fixed green-channel texture so the display stretch has a range to show.
    yy, xx = np.indices(mask.shape)
    image[..., 1] += ((xx + yy) % 3 - 1) * 6
    return image.astype(np.uint8), mask


def default_weights() -> dict[str, float]:
    return {n: d["default_coverage"] * 100 for n, d in create_species_data().items()}


def run_model(weights: dict[str, float], pixel_size_m: float) -> dict:
    """Run the src/ functions on the synthetic tile with these assumptions."""
    if (
        isinstance(pixel_size_m, (bool, np.bool_))
        or not (np.isfinite(pixel_size_m) and 0 < pixel_size_m <= 100)
    ):
        raise ValueError("Pixel size must be between 0 and 100 m.")

    species = create_species_data()
    if set(weights) != set(species):
        raise ValueError("A weight is required for each species, and no others.")
    if not all(
        not isinstance(w, (bool, np.bool_)) and np.isfinite(w) and w >= 0
        for w in weights.values()
    ):
        raise ValueError("Weights must be non-negative numbers.")
    if not any(w > 0 for w in weights.values()):
        raise ValueError("At least one species weight must be positive.")
    for name, weight in weights.items():
        species[name]["default_coverage"] = weight / 100.0
    validate_species_data(species)

    image, mask = synthetic_tile()
    raw = calculate_ndvi_from_rgb(image)
    pixel_area = pixel_size_m ** 2
    total, per_pixel = estimate_carbon(mask, raw, pixel_area, species_data=species)
    area = int(mask.sum()) * pixel_area

    return {
        "raw": raw,
        "display": normalise_masked_ndvi(raw, mask),
        "per_pixel": per_pixel,
        "mix": species_mix(mask, raw, species),
        "vegetated_pixels": int(mask.sum()),
        "pixel_area_m2": pixel_area,
        "vegetated_area_m2": area,
        "rate_kgco2_m2_yr": float(total) / area,
        "output_kgco2_yr": float(total),
    }


def _hand_pixel(ndvi: float, species: dict, area: float) -> float:
    """The documented per-pixel formula, written out independently."""
    names = list(species)
    mid = np.array([sum(species[n]["ndvi_range"]) / 2 for n in names])
    weight = np.array([species[n]["default_coverage"] for n in names])
    weight = weight * np.exp(-((ndvi - mid) ** 2) / (2 * 0.15 ** 2))
    uptake = np.array([
        species[n]["biomass"]
        * min(max(ndvi / species[n]["ndvi_range"][1], 0.3), 1.0)
        * species[n]["seq_rate"]
        for n in names
    ])
    return float((weight / weight.sum()) @ uptake) * area * 0.65 * 3.67


@lru_cache(maxsize=1)
def run_checks() -> list[dict]:
    """Numeric checks, evaluated live by the page and asserted in the tests."""
    def proxy(r, g, b):
        return float(calculate_ndvi_from_rgb(np.array([[[r, g, b]]], np.uint8))[0, 0])

    species = create_species_data()
    one = np.ones((1, 1), np.uint8)
    pixel, _ = estimate_carbon(one, np.full((1, 1), 0.4), 1.0, species_data=species)
    base = run_model(default_weights(), 1.0)
    double = run_model(default_weights(), 2.0)
    scaled = run_model({n: w * 0.5 for n, w in default_weights().items()}, 1.0)
    oak = run_model({n: (100.0 if n == "Oak" else 0.0) for n in species}, 1.0)

    checks = [
        ("Channel order: pure red = -1, pure green = +1",
         abs(proxy(255, 0, 0) + 1.0) < 1e-9 and abs(proxy(0, 255, 0) - 1.0) < 1e-9),
        ("One pixel matches the formula written out by hand",
         abs(float(pixel) - _hand_pixel(0.4, species, 1.0)) < 1e-5),
        ("Doubling pixel size gives 4x area and output, same rate",
         abs(double["output_kgco2_yr"] / base["output_kgco2_yr"] - 4) < 1e-4
         and abs(double["rate_kgco2_m2_yr"] - base["rate_kgco2_m2_yr"]) < 1e-6),
        ("Only relative weights matter (all halved = same output)",
         abs(scaled["output_kgco2_yr"] - base["output_kgco2_yr"]) < 1e-3),
        ("Species controls reach the model (Oak only changes output)",
         abs(oak["mix"]["Oak"] - 1) < 1e-9
         and abs(oak["output_kgco2_yr"] - base["output_kgco2_yr"]) > 1),
    ]
    return [{"name": name, "passed": bool(ok)} for name, ok in checks]


@lru_cache(maxsize=32)
def baseline(pixel_size_m: float) -> dict:
    """Default-weight run, cached because it only depends on pixel size."""
    return run_model(default_weights(), pixel_size_m)


def payload(weights: dict[str, float], pixel_size_m: float) -> dict:
    """JSON-ready response for the page."""
    image, mask = synthetic_tile()
    mine = run_model(weights, pixel_size_m)
    base = baseline(pixel_size_m)

    patches = []
    for i, (name, rgb, vegetated) in enumerate(PATCHES):
        row, col = divmod(i, 4)
        cell = mine["raw"][row * PATCH_H:(row + 1) * PATCH_H,
                           col * PATCH_W:(col + 1) * PATCH_W]
        patches.append({"name": name, "rgb": rgb, "vegetated": vegetated,
                        "raw": float(cell.mean())})

    keys = ("vegetated_pixels", "pixel_area_m2", "vegetated_area_m2",
            "rate_kgco2_m2_yr", "output_kgco2_yr", "mix")
    return {
        "image": image.tolist(),
        "mask": mask.tolist(),
        "raw": mine["raw"].tolist(),
        "display": mine["display"].tolist(),
        "per_pixel_rate": (mine["per_pixel"] / mine["pixel_area_m2"]).tolist(),
        "patches": patches,
        "mine": {k: mine[k] for k in keys},
        "baseline": {k: base[k] for k in keys},
        "species": create_species_data(),
        "defaults": default_weights(),
        "constants": {"efficiency": URBAN_EFFICIENCY_FACTOR,
                      "co2_per_c": CO2_CONVERSION_FACTOR},
        "checks": run_checks(),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            page = (HERE / "index.html").read_bytes()
            return self._send(200, page, "text/html; charset=utf-8")
        if url.path != "/api/model":
            return self._send(404, b"Not found", "text/plain")
        try:
            query = {k: float(v[0]) for k, v in parse_qs(url.query).items()}
            pixel_size = query.pop("pixel_size", 1.0)
            data, status = payload({**default_weights(), **query}, pixel_size), 200
        except ValueError as exc:
            data, status = {"error": str(exc)}, 400
        self._send(status, json.dumps(data).encode(), "application/json")

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Demo on http://127.0.0.1:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
