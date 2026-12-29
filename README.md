<div align="center">
  <img src="assets/hero_banner_sleek.png" alt="Carbon Sequestration Estimator Banner" width="100%">

  # Carbon Sequestration Estimator
  
  **Exploring urban carbon sinks from high-resolution RGB aerial imagery**

  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/downloads/)
  [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)

  *A modelling prototype: RGB imagery in, illustrative carbon estimates out.*
</div>

---

## Project Overview

Urban green spaces are often unquantified assets in the fight against climate change. The **Carbon Sequestration Estimator** turns high-resolution aerial imagery into a modelled estimate of annual sequestration and a **Carbon Sequestration Index (CSI)**, using computer vision and a probabilistic species model.

> **Scope of the numbers.** The vegetation signal is an RGB pseudo-NDVI proxy, not measured NDVI. Species, biomass and sequestration parameters are synthetic, literature-informed assumptions. Nothing has been field-validated, and the outputs are not verified carbon accounting or carbon credits. The CSI bands are an illustrative heuristic.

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
    E --> F([Spectral Analysis: Pseudo-NDVI])
    F --> G[Gaussian Species Assignment]
    G --> H[Biomass & Sequestration Logic]
    H --> I>Final CSI Score]
    I --> J[/Visual Heatmaps & CSV Exports/]

    %% Styling
    style A fill:#2d3436,stroke:#000,color:#fff
    style B fill:#0984e3,stroke:#000,color:#fff
    style C fill:#6c5ce7,stroke:#000,color:#fff
    style D fill:#00b894,stroke:#000,color:#fff
    style E fill:#00b894,stroke:#000,color:#fff
    style F fill:#fdcb6e,stroke:#000,color:#000
    style G fill:#e17055,stroke:#000,color:#fff
    style H fill:#d63031,stroke:#000,color:#fff
    style I fill:#2d3436,stroke:#000,color:#fff
    style J fill:#2d3436,stroke:#000,color:#fff
```

---

## Technical Methodology

The platform leverages a multi-stage analytical pipeline to derive carbon estimates from RGB imagery:

### 1. Vegetation Detection
Utilizes a Random Forest classifier (via `detectree`) to segment canopy pixels. A morphological cleanup pass removes sensor noise.

### 2. Spectral Analysis (Pseudo-NDVI)
No Near-Infrared (NIR) band is used. The green channel stands in for it, giving a colour-based greenness proxy:

$$
\text{pseudo-NDVI} = \frac{\text{Green} - \text{Red}}{\text{Green} + \text{Red} + \text{Blue} + \epsilon}
$$

The proxy is then min-max stretched within each image's vegetation mask, so values are relative to that image and are not comparable between images.

### 3. Carbon Sequestration Index (CSI)
We model sequestration rates across six species using a Gaussian assignment model. The final **Carbon Sequestration Index** is expressed on a logarithmic scale:

$$
\text{CSI} = \log_{10}\left(\frac{C_{\text{t/ha/yr}}}{0.25} + 1\right)
$$

---

## Visual Demonstrations

> These screenshots were captured before a channel-order fix (the proxy was computing Green − Blue instead of Green − Red). They show the interface layout only; the carbon figures, CSI and NDVI/carbon maps in them are outdated and have not been regenerated.

![Main Dashboard Interface](docs/screenshots/dashboard_main.png)
*Figure 1: Main application interface featuring the region selector, coordinate preview, and analysis parameters.*

![Carbon Sequestration Report](docs/screenshots/analysis_report.png)
*Figure 2: Automated Carbon Sequestration Report featuring the revamped CSI gradient scale and high-fidelity metric cards.*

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
*   `scripts/`: Batch processing and hardware debugging tools.
*   `tests/`: `test_numerics.py` holds the synthetic numerical checks (`python -m pytest tests/test_numerics.py`); the other files are manual integration scripts.
*   `assets/`: Project branding and UI visuals.

---

## License

Distributed under the **MIT License**. See `LICENSE` for more information.
