<div align="center">
  <img src="assets/hero_banner_sleek.png" alt="Carbon Sequestration Estimator Banner" width="100%">

  # Carbon Sequestration Estimator
  
  **A hackathon experiment in turning limited RGB aerial imagery into a useful vegetation proxy**

  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/downloads/)
  [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)

  *[Live interactive exhibit (synthetic demo)](https://carbon-sequestration.aniketshinde.dev)*
</div>

---

## Project Overview

This hackathon project tests how far limited **RGB-only** aerial/satellite imagery (with no Near-Infrared band) can go as a practical vegetation proxy. The **Carbon Sequestration Estimator** detects candidate canopy pixels, computes a raw RGB pseudo-NDVI proxy, and shows how assumed species parameters shape an illustrative uptake pattern. It reports vegetated area, the raw RGB proxy, and a species mix; it does not report carbon totals or an index.

> **Scope of the numbers.** The vegetation signal is an RGB pseudo-NDVI proxy, not measured NDVI. Species, biomass and sequestration parameters are synthetic, literature-informed assumptions. Nothing has been field-validated, and the outputs are not verified carbon accounting or carbon credits.

---

## System Architecture

The workflow integrates geospatial data processing, computer vision, and ecological modeling into a unified pipeline:

```mermaid
graph TD
    %% Node Definitions
    A[/Raw Imagery: JP2/TIF/] --> B(Vegetation Detector: Random Forest)
    B --> C{Confidence Threshold Check}
    C -->|Pass| D[Morphology: Close/Open/Clean]
    C -->|Fail| B
    D --> E[(Canopy Mask)]
    E --> F([Raw RGB Pseudo-NDVI])
    F --> G[Gaussian Species Assignment]
    G --> H[Species Mix & Relative Model Map]
    F --> I>Stretched Copy for Display Only]
    H --> J[/Visual Maps & CSV Exports/]

    %% Styling
    style A fill:#2d3436,stroke:#000,color:#fff
    style B fill:#0984e3,stroke:#000,color:#fff
    style C fill:#6c5ce7,stroke:#000,color:#fff
    style D fill:#00b894,stroke:#000,color:#fff
    style E fill:#00b894,stroke:#000,color:#fff
    style F fill:#fdcb6e,stroke:#000,color:#000
    style G fill:#e17055,stroke:#000,color:#fff
    style H fill:#d63031,stroke:#000,color:#fff
    style I fill:#636e72,stroke:#000,color:#fff
    style J fill:#2d3436,stroke:#000,color:#fff
```

---

## Technical Methodology

The platform leverages a multi-stage analytical pipeline to explore vegetation from RGB imagery:

### 1. Vegetation Detection
Utilizes a Random Forest classifier (via `detectree`) to segment canopy pixels. A morphological cleanup pass removes sensor noise.

### 2. Spectral Analysis (Pseudo-NDVI)
No Near-Infrared (NIR) band is used. The green channel stands in for it, giving a colour-based greenness proxy:

$$
\text{pseudo-NDVI} = \frac{\text{Green} - \text{Red}}{\text{Green} + \text{Red} + \text{Blue} + \epsilon}
$$

The species model reads this raw value. A copy min-max stretched within each image's vegetation mask is used for display only.

### 3. Species model
A Gaussian assignment weights six synthetic species by their assumed coverage. Per pixel, uptake is the weighted `biomass (kgC/m²) × proxy factor × rate (1/yr)`, times pixel area, an assumed 0.65 urban factor and 3.67 kgCO₂/kgC. The app shows this only as a relative map and a species mix. Pixel size is entered by the user (1 m for the GeoNRW samples) and never guessed.

## Offline Demo (synthetic data)

A browser-only static version of this synthetic demo is available at [carbon-sequestration.aniketshinde.dev](https://carbon-sequestration.aniketshinde.dev) (source in `carbon-static/` and `portfolio/`). To run the Python-backed local version instead:

```bash
python carbon-demo/server.py   # then open http://127.0.0.1:8765
```

Needs only NumPy and pandas. It runs the same `src/` functions on a hand-made 48×32 colour tile, with live species and pixel-size controls. Its numbers describe that synthetic tile, not any real place.

![Offline synthetic demo](carbon-demo/preview.png)
*Capture of the Python-backed synthetic demo (`carbon-demo/preview.png`), not a screenshot of the static browser port.*

---

## Visual Demonstrations

> These screenshots were captured before a channel-order fix (the proxy was computing Green − Blue instead of Green − Red). They show the interface layout only; the carbon figures, CSI and NDVI/carbon maps in them are outdated and have not been regenerated.

![Main Dashboard Interface](docs/screenshots/dashboard_main.png)
*Figure 1: Main application interface featuring the region selector, coordinate preview, and analysis parameters.*

![Carbon Sequestration Report](docs/screenshots/analysis_report.png)
*Figure 2: Automated Carbon Sequestration Report from the earlier version (the CSI and carbon totals shown have since been removed).*

![Processed Spatial Outputs](docs/screenshots/processed_outputs.png)
*Figure 3: Multi-spectral analysis pipeline outputs including vegetation masks, the supplied segmentation mask (display only), NDVI proxies, and carbon density maps.*

---

## Getting Started

### Prerequisites
- **Python 3.10+**
- **System Dependencies**: GDAL and Rasterio (Required for geospatial processing).

### Installation

```bash
# Clone the repository
git clone https://github.com/aniketqxp/carbon-sequestration-index.git
cd carbon-sequestration-index

# Initialize environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start

Launch the interactive dashboard to analyze sample imagery or upload your own:

```bash
streamlit run app.py
```

Find sample data in the `geonrw_samples/` directory to try the pipeline immediately.

---

## Repository Structure

*   `app.py`: Main Streamlit presentation layer.
*   `src/`: Core scientific packages (Carbon modules, Vegetation detection, Geospatial utilities).
*   `carbon-demo/`: Offline synthetic demo.
*   `carbon-static/`: Standalone static browser port of the synthetic demo.
*   `portfolio/`: Static portfolio landing page and exhibit root.
*   `scripts/`: Batch processing and hardware debugging tools.
*   `tests/`: `test_numerics.py` and `test_demo.py` hold the synthetic checks (`python -m pytest tests/test_numerics.py tests/test_demo.py`); the other files are manual integration scripts.
*   `assets/`: Project branding and UI visuals.

---

## License

Distributed under the **MIT License**. See `LICENSE` for more information.
