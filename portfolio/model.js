/*
 * Deterministic JavaScript port of the synthetic RGB vegetation proxy model
 * from commit e9e79a7 (carbon-demo/server.py + src/vegetation/ndvi.py +
 * src/carbon/species.py + src/carbon/estimation.py).
 *
 * No external dependencies, no network calls, no real imagery.
 * Works as a plain browser <script> (global window.CarbonModel) and in Node.js.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.CarbonModel = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const TILE_W = 48;
  const TILE_H = 32;
  const PATCH_W = 12;
  const PATCH_H = 16;
  const EPSILON = 1e-10;
  const SIGMA = 0.15;
  const CO2_CONVERSION_FACTOR = 3.67;
  const URBAN_EFFICIENCY_FACTOR = 0.65;

  // (name, RGB, counted as vegetation). The mask is set by construction.
  const PATCHES = [
    { name: "Bright canopy", rgb: [30, 160, 20], vegetated: true },
    { name: "Canopy", rgb: [40, 110, 35], vegetated: true },
    { name: "Olive shrub", rgb: [70, 120, 60], vegetated: true },
    { name: "Grass", rgb: [110, 170, 60], vegetated: true },
    { name: "Bare soil", rgb: [150, 110, 80], vegetated: false },
    { name: "Road", rgb: [128, 128, 128], vegetated: false },
    { name: "Red roof", rgb: [180, 60, 50], vegetated: false },
    { name: "Water", rgb: [40, 70, 130], vegetated: false },
  ];

  // Exact species assumptions from src/carbon/species.py create_species_data().
  const BASE_SPECIES = {
    Oak: {
      type: "Tree",
      ndvi_range: [0.7, 0.9],
      biomass: 18.0,
      seq_rate: 0.025,
      height: [15, 25],
      canopy_factor: 1.8,
      default_coverage: 0.30,
    },
    Pine: {
      type: "Tree",
      ndvi_range: [0.6, 0.8],
      biomass: 12.5,
      seq_rate: 0.03,
      height: [10, 20],
      canopy_factor: 1.5,
      default_coverage: 0.25,
    },
    Maple: {
      type: "Tree",
      ndvi_range: [0.5, 0.7],
      biomass: 10.0,
      seq_rate: 0.02,
      height: [8, 15],
      canopy_factor: 1.2,
      default_coverage: 0.15,
    },
    Rhododendron: {
      type: "Shrub",
      ndvi_range: [0.4, 0.6],
      biomass: 3.0,
      seq_rate: 0.015,
      height: [2, 4],
      canopy_factor: 0.7,
      default_coverage: 0.15,
    },
    Juniper: {
      type: "Shrub",
      ndvi_range: [0.3, 0.5],
      biomass: 2.0,
      seq_rate: 0.01,
      height: [1, 3],
      canopy_factor: 0.5,
      default_coverage: 0.10,
    },
    Fescue: {
      type: "Grass",
      ndvi_range: [0.1, 0.3],
      biomass: 0.5,
      seq_rate: 0.02,
      height: [0.1, 0.3],
      canopy_factor: 0.2,
      default_coverage: 0.05,
    },
  };

  const GRASS_HEAVY_PRESET = {
    Oak: 5,
    Pine: 5,
    Maple: 5,
    Rhododendron: 10,
    Juniper: 15,
    Fescue: 60,
  };

  // Recorded reference outputs computed directly from Python src/ at commit e9e79a7.
  const PYTHON_REFERENCE_CASES = [
    {
      id: "default_1m",
      label: "Default weights, 1 m",
      pixel_size_m: 1.0,
      weights: { Oak: 30, Pine: 25, Maple: 15, Rhododendron: 15, Juniper: 10, Fescue: 5 },
      vegetated_area_m2: 768.0,
      rate_kgco2_m2_yr: 0.1698341457,
      output_kgco2_yr: 130.4326238874,
    },
    {
      id: "grass_heavy_1m",
      label: "Grass-heavy preset, 1 m",
      pixel_size_m: 1.0,
      weights: { Oak: 5, Pine: 5, Maple: 5, Rhododendron: 10, Juniper: 15, Fescue: 60 },
      vegetated_area_m2: 768.0,
      rate_kgco2_m2_yr: 0.0973141354,
      output_kgco2_yr: 74.7372560114,
    },
    {
      id: "default_2m",
      label: "Default weights, 2 m",
      pixel_size_m: 2.0,
      weights: { Oak: 30, Pine: 25, Maple: 15, Rhododendron: 15, Juniper: 10, Fescue: 5 },
      vegetated_area_m2: 3072.0,
      rate_kgco2_m2_yr: 0.1698341457,
      output_kgco2_yr: 521.7304955496,
    },
    {
      id: "default_0.5m",
      label: "Default weights, 0.5 m",
      pixel_size_m: 0.5,
      weights: { Oak: 30, Pine: 25, Maple: 15, Rhododendron: 15, Juniper: 10, Fescue: 5 },
      vegetated_area_m2: 192.0,
      rate_kgco2_m2_yr: 0.1698341457,
      output_kgco2_yr: 32.6081559719,
    },
    {
      id: "halved_1m",
      label: "All weights halved, 1 m",
      pixel_size_m: 1.0,
      weights: { Oak: 15, Pine: 12.5, Maple: 7.5, Rhododendron: 7.5, Juniper: 5, Fescue: 2.5 },
      vegetated_area_m2: 768.0,
      rate_kgco2_m2_yr: 0.1698341457,
      output_kgco2_yr: 130.4326238874,
    },
    {
      id: "oak_only_1m",
      label: "Oak only (100%), 1 m",
      pixel_size_m: 1.0,
      weights: { Oak: 100, Pine: 0, Maple: 0, Rhododendron: 0, Juniper: 0, Fescue: 0 },
      vegetated_area_m2: 768.0,
      rate_kgco2_m2_yr: 0.4582492247,
      output_kgco2_yr: 351.9354045395,
    },
  ];

  function createSpeciesData() {
    const out = {};
    for (const [name, data] of Object.entries(BASE_SPECIES)) {
      out[name] = {
        ...data,
        ndvi_range: [data.ndvi_range[0], data.ndvi_range[1]],
        height: [data.height[0], data.height[1]],
      };
    }
    return out;
  }

  function defaultWeights() {
    const out = {};
    for (const [name, data] of Object.entries(BASE_SPECIES)) {
      out[name] = data.default_coverage * 100;
    }
    return out;
  }

  /**
   * Deterministic 32x48 uint8 RGB tile (4x2 patches) and its mask.
   * Matches carbon-demo/server.py synthetic_tile() pixel-for-pixel.
   */
  function syntheticTile() {
    const image = new Array(TILE_H);
    const mask = new Array(TILE_H);
    for (let y = 0; y < TILE_H; y++) {
      image[y] = new Array(TILE_W);
      mask[y] = new Array(TILE_W);
    }

    for (let i = 0; i < PATCHES.length; i++) {
      const patch = PATCHES[i];
      const row = Math.floor(i / 4);
      const col = i % 4;
      for (let dy = 0; dy < PATCH_H; dy++) {
        const y = row * PATCH_H + dy;
        for (let dx = 0; dx < PATCH_W; dx++) {
          const x = col * PATCH_W + dx;
          // Fixed green-channel texture so the display stretch has a range to show.
          const delta = ((x + y) % 3 - 1) * 6;
          const r = patch.rgb[0] & 0xff;
          const g = (patch.rgb[1] + delta) & 0xff;
          const b = patch.rgb[2] & 0xff;
          image[y][x] = [r, g, b];
          mask[y][x] = patch.vegetated ? 1 : 0;
        }
      }
    }
    return { image, mask };
  }

  /**
   * Raw pseudo-NDVI RGB proxy: (G - R) / (G + R + B + 1e-10).
   * Matches src/vegetation/ndvi.py calculate_ndvi_from_rgb().
   */
  function calculateNdviFromRgb(image) {
    const h = image.length;
    const w = image[0].length;
    const out = new Array(h);
    for (let y = 0; y < h; y++) {
      const row = new Array(w);
      for (let x = 0; x < w; x++) {
        const [r, g, b] = image[y][x];
        row[x] = (g - r) / (g + r + b + EPSILON);
      }
      out[y] = row;
    }
    return out;
  }

  /**
   * Min-max stretch over masked pixels for display only; zero outside mask.
   * Matches src/vegetation/ndvi.py normalise_masked_ndvi().
   */
  function normaliseMaskedNdvi(ndvi, mask) {
    const h = ndvi.length;
    const w = ndvi[0].length;
    let lo = Infinity;
    let hi = -Infinity;
    let hasInside = false;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (mask[y][x] > 0) {
          hasInside = true;
          const v = ndvi[y][x];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
    }

    const out = new Array(h);
    for (let y = 0; y < h; y++) {
      const row = new Array(w);
      for (let x = 0; x < w; x++) {
        if (!hasInside || mask[y][x] <= 0) {
          row[x] = 0.0;
        } else if (hi > lo) {
          row[x] = (ndvi[y][x] - lo) / (hi - lo);
        } else {
          row[x] = Math.min(Math.max(ndvi[y][x], 0.0), 1.0);
        }
      }
      out[y] = row;
    }
    return out;
  }

  /**
   * Gaussian species probability assignment.
   * Matches src/carbon/species.py calculate_species_probabilities().
   */
  function calculateSpeciesProbabilities(ndviValue, speciesData) {
    const probs = {};
    let total = 0;
    for (const [name, data] of Object.entries(speciesData)) {
      const mu = (data.ndvi_range[0] + data.ndvi_range[1]) / 2;
      const p =
        data.default_coverage *
        Math.exp(-((ndviValue - mu) ** 2) / (2 * SIGMA * SIGMA));
      probs[name] = p;
      total += p;
    }
    if (total <= 0) {
      throw new Error("At least one species coverage weight must be positive.");
    }
    for (const name of Object.keys(probs)) {
      probs[name] /= total;
    }
    return probs;
  }

  /**
   * Annual modelled uptake across masked pixels.
   * Matches src/carbon/estimation.py estimate_carbon().
   */
  function estimateCarbon(mask, ndvi, pixelAreaM2, speciesData, returnCo2 = true) {
    const h = mask.length;
    const w = mask[0].length;
    const carbonMap = new Array(h);
    let totalCarbon = 0.0;

    for (let y = 0; y < h; y++) {
      const row = new Array(w);
      for (let x = 0; x < w; x++) {
        if (mask[y][x] <= 0 || ndvi[y][x] <= 0) {
          row[x] = 0.0;
          continue;
        }
        const pixelNdvi = ndvi[y][x];
        const probs = calculateSpeciesProbabilities(pixelNdvi, speciesData);
        let pixelCarbon = 0.0;
        for (const [name, prob] of Object.entries(probs)) {
          const data = speciesData[name];
          const maxNdvi = data.ndvi_range[1];
          const ndviFactor = Math.min(Math.max(pixelNdvi / maxNdvi, 0.3), 1.0);
          const adjBiomass = data.biomass * ndviFactor;
          const annualSeq = adjBiomass * data.seq_rate;
          pixelCarbon += prob * annualSeq;
        }
        pixelCarbon *= pixelAreaM2 * URBAN_EFFICIENCY_FACTOR;
        if (returnCo2) pixelCarbon *= CO2_CONVERSION_FACTOR;
        row[x] = pixelCarbon;
        totalCarbon += pixelCarbon;
      }
      carbonMap[y] = row;
    }

    return { total: totalCarbon, map: carbonMap };
  }

  /**
   * Mean species weight over counted pixels (mask > 0 && ndvi > 0).
   * Matches src/carbon/estimation.py species_mix().
   */
  function speciesMix(mask, ndvi, speciesData) {
    const mix = {};
    for (const name of Object.keys(speciesData)) mix[name] = 0.0;
    let count = 0;

    for (let y = 0; y < mask.length; y++) {
      for (let x = 0; x < mask[0].length; x++) {
        if (mask[y][x] > 0 && ndvi[y][x] > 0) {
          const probs = calculateSpeciesProbabilities(ndvi[y][x], speciesData);
          for (const [name, p] of Object.entries(probs)) {
            mix[name] += p;
          }
          count += 1;
        }
      }
    }
    if (count === 0) return {};
    for (const name of Object.keys(mix)) mix[name] /= count;
    return mix;
  }

  function validateInputs(weights, pixelSizeM) {
    if (!Number.isFinite(pixelSizeM) || pixelSizeM <= 0 || pixelSizeM > 100) {
      throw new Error("Pixel size must be between 0 and 100 m.");
    }
    const baseKeys = Object.keys(BASE_SPECIES);
    const weightKeys = Object.keys(weights || {});
    if (
      weightKeys.length !== baseKeys.length ||
      !baseKeys.every((k) => Object.prototype.hasOwnProperty.call(weights, k))
    ) {
      throw new Error("A weight is required for each species, and no others.");
    }
    let sum = 0;
    for (const k of baseKeys) {
      const w = weights[k];
      if (!Number.isFinite(w) || w < 0) {
        throw new Error("Weights must be non-negative numbers.");
      }
      sum += w;
    }
    if (sum <= 0) {
      throw new Error("At least one species weight must be positive.");
    }
  }

  function runModel(weights, pixelSizeM) {
    validateInputs(weights, pixelSizeM);
    const species = createSpeciesData();
    for (const [name, w] of Object.entries(weights)) {
      species[name].default_coverage = w / 100.0;
    }

    const { image, mask } = syntheticTile();
    const raw = calculateNdviFromRgb(image);
    const display = normaliseMaskedNdvi(raw, mask);
    const pixelArea = pixelSizeM * pixelSizeM;
    const { total, map } = estimateCarbon(mask, raw, pixelArea, species, true);

    let vegPixels = 0;
    for (let y = 0; y < TILE_H; y++) {
      for (let x = 0; x < TILE_W; x++) {
        if (mask[y][x] > 0) vegPixels += 1;
      }
    }
    const area = vegPixels * pixelArea;

    const perPixelRate = map.map((row) => row.map((v) => v / pixelArea));
    const patches = PATCHES.map((p, i) => {
      const r0 = Math.floor(i / 4) * PATCH_H;
      const c0 = (i % 4) * PATCH_W;
      let sum = 0;
      for (let dy = 0; dy < PATCH_H; dy++) {
        for (let dx = 0; dx < PATCH_W; dx++) {
          sum += raw[r0 + dy][c0 + dx];
        }
      }
      return { ...p, raw: sum / (PATCH_H * PATCH_W) };
    });

    return {
      image,
      mask,
      raw,
      display,
      perPixel: map,
      perPixelRate,
      patches,
      mix: speciesMix(mask, raw, species),
      vegetated_pixels: vegPixels,
      pixel_area_m2: pixelArea,
      vegetated_area_m2: area,
      rate_kgco2_m2_yr: total / area,
      output_kgco2_yr: total,
    };
  }

  function handPixel(ndviVal, speciesData, area) {
    let denom = 0;
    let numer = 0;
    for (const data of Object.values(speciesData)) {
      const mid = (data.ndvi_range[0] + data.ndvi_range[1]) / 2;
      const w =
        data.default_coverage *
        Math.exp(-((ndviVal - mid) ** 2) / (2 * SIGMA * SIGMA));
      const uptake =
        data.biomass *
        Math.min(Math.max(ndviVal / data.ndvi_range[1], 0.3), 1.0) *
        data.seq_rate;
      denom += w;
      numer += w * uptake;
    }
    return (numer / denom) * area * URBAN_EFFICIENCY_FACTOR * CO2_CONVERSION_FACTOR;
  }

  function runChecks() {
    const proxy = (r, g, b) => calculateNdviFromRgb([[[r, g, b]]])[0][0];
    const species = createSpeciesData();
    const one = estimateCarbon([[1]], [[0.4]], 1.0, species, true).total;
    const base = runModel(defaultWeights(), 1.0);
    const dbl = runModel(defaultWeights(), 2.0);
    const halvedWeights = {};
    const oakWeights = {};
    for (const [n, w] of Object.entries(defaultWeights())) {
      halvedWeights[n] = w * 0.5;
      oakWeights[n] = n === "Oak" ? 100.0 : 0.0;
    }
    const scaled = runModel(halvedWeights, 1.0);
    const oak = runModel(oakWeights, 1.0);

    const checks = [
      [
        "Channel order: pure red = -1, pure green = +1",
        Math.abs(proxy(255, 0, 0) + 1.0) < 1e-9 &&
          Math.abs(proxy(0, 255, 0) - 1.0) < 1e-9,
      ],
      [
        "One pixel matches the formula written out by hand",
        Math.abs(one - handPixel(0.4, species, 1.0)) < 1e-9,
      ],
      [
        "Doubling pixel size gives 4× area and output, same rate",
        Math.abs(dbl.output_kgco2_yr / base.output_kgco2_yr - 4.0) < 1e-9 &&
          Math.abs(dbl.rate_kgco2_m2_yr - base.rate_kgco2_m2_yr) < 1e-9,
      ],
      [
        "Only relative weights matter (all halved = same output)",
        Math.abs(scaled.output_kgco2_yr - base.output_kgco2_yr) < 1e-9,
      ],
      [
        "Species controls reach the model (Oak only changes output)",
        Math.abs(oak.mix.Oak - 1.0) < 1e-9 &&
          Math.abs(oak.output_kgco2_yr - base.output_kgco2_yr) > 1.0,
      ],
    ];
    return checks.map(([name, passed]) => ({ name, passed: Boolean(passed) }));
  }

  return {
    TILE_W,
    TILE_H,
    PATCHES,
    GRASS_HEAVY_PRESET,
    CO2_CONVERSION_FACTOR,
    URBAN_EFFICIENCY_FACTOR,
    SIGMA,
    PYTHON_REFERENCE_CASES,
    createSpeciesData,
    defaultWeights,
    syntheticTile,
    calculateNdviFromRgb,
    normaliseMaskedNdvi,
    calculateSpeciesProbabilities,
    estimateCarbon,
    speciesMix,
    runModel,
    runChecks,
  };
});
