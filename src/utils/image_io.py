"""
utils/image_io.py
-----------------
I/O helpers and the master image processing pipeline.

Responsibilities:
  - Persist Streamlit UploadedFile objects to disk so that rasterio / detectree
    (which require real file paths) can read them.
  - Orchestrate the end-to-end pipeline: load → detect → NDVI → carbon →
    visualise → return result dict consumed by the Streamlit UI.
"""

from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.vegetation.ndvi import calculate_ndvi_from_rgb, normalise_masked_ndvi
from src.vegetation.detection import get_red_contour_mask
from src.carbon.estimation import estimate_carbon, species_mix
from src.carbon.species import create_species_data, validate_species_data


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def save_uploaded_file(uploaded_file) -> str:
    """
    Write a Streamlit UploadedFile to a named temporary file on disk.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        Absolute path to the temporary file (caller is responsible for
        deleting it via ``os.unlink`` when done).
    """
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


def load_jp2_as_rgb(jp2_path: str) -> np.ndarray:
    """
    Load a JP2 (JPEG2000) file with OpenCV and return an HxWx3 uint8 array.

    Args:
        jp2_path: Absolute path to the JP2 file.

    Returns:
        HxWx3 numpy array (BGR order, converted to RGB).
    """
    image_bgr = cv2.imread(jp2_path)
    if image_bgr is None:
        # Fallback to rasterio only if OpenCV fails
        import rasterio as rio
        with rio.open(jp2_path) as src:
            image = src.read()
            image = np.transpose(image, (1, 2, 0))
            if image.ndim == 2:
                image = np.stack([image] * 3, axis=-1)
            elif image.shape[2] > 3:
                image = image[:, :, :3]
            return image

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Main processing pipeline
# ---------------------------------------------------------------------------

def process_image(
    jp2_path: str,
    tif_path: str,
    confidence_thresh: float = 0.1,
    min_area: float = 700.0,
    *,
    pixel_area_m2: float,
    species_data: dict | None = None,
) -> dict:
    """
    End-to-end pipeline: raw imagery → relative model map, species mix + visuals.

    Steps
    -----
    1.  Load RGB image from JP2 with rasterio.
    2.  Write a temporary GeoTIFF so detectree can classify trees.
    3.  Build the refined vegetation mask (red-contour method).
    4.  Compute the raw RGB proxy (and a stretched copy for display only).
    5.  Load the segmentation TIF and colourise it.
    6.  Run the species model on the raw proxy with the supplied assumptions.
    7.  Colourise the proxy and relative uptake maps.

    Args:
        jp2_path: Path to the aerial JP2 image.
        tif_path: Path to the segmentation mask TIF.
        confidence_thresh: Minimum detectree probability to consider [0-1].
        min_area: Minimum area of a vegetation patch (pixels).
        pixel_area_m2: Ground area of one pixel, supplied by the caller. It is
            never guessed from the file.
        species_data: Species assumptions; defaults to create_species_data().

    Returns:
        Dict with keys listed in docstring...
    """
    # ------------------------------------------------------------------
    # 1. Load RGB image
    # ------------------------------------------------------------------
    if (
        isinstance(pixel_area_m2, (bool, np.bool_))
        or not pixel_area_m2
        or not np.isfinite(pixel_area_m2)
        or pixel_area_m2 <= 0
    ):
        raise ValueError("pixel_area_m2 must be a positive number.")
    if species_data is None:
        species_data = create_species_data()
    validate_species_data(species_data)

    image = load_jp2_as_rgb(jp2_path)
    height, width = image.shape[:2]

    # ------------------------------------------------------------------
    # 2. Write temp GeoTIFF for detectree (Normalised)
    # ------------------------------------------------------------------
    # Some models expect specific dynamic ranges. Pre-stretching the image
    # from its 1%-99% range to 0-255 uint8 helps ensure the forest
    # classifier sees a consistent signal.
    def _stretch(img_chan):
        p1, p99 = np.percentile(img_chan, [1, 99])
        if p99 == p1: return img_chan
        rescaled = np.clip(img_chan, p1, p99)
        return ((rescaled - p1) / (p99 - p1) * 255).astype(np.uint8)
    
    proc_image = np.zeros_like(image)
    for i in range(3):
        proc_image[..., i] = _stretch(image[..., i])

    tmp_tif = tempfile.NamedTemporaryFile(suffix=".tif", delete=False).name
    try:
        import rasterio as rio
        with rio.open(
            tmp_tif, "w",
            driver="GTiff",
            height=height,
            width=width,
            count=3,
            dtype=np.uint8,
        ) as dst:
            dst.write(np.transpose(proc_image, (2, 0, 1)))

        # ------------------------------------------------------------------
        # 3. Vegetation detection
        # ------------------------------------------------------------------
        import detectree as dtr
        y_pred = dtr.Classifier().predict_img(tmp_tif)
        
        # Logging stats to diagnose blank masks
        print(f"Detectree Raw Stats: min={y_pred.min():.4f}, max={y_pred.max():.4f}, mean={y_pred.mean():.4f}")
    finally:
        os.unlink(tmp_tif)

    biased_y_pred = np.where(y_pred > confidence_thresh, 1, 0)
    
    px_count = np.sum(biased_y_pred)
    print(f"Thresholded ({confidence_thresh}) raw pixels: {px_count} ({px_count/(height*width)*100:.2f}%)")
    
    binary_mask   = (biased_y_pred * 255).astype(np.uint8)

    red_contour_mask = get_red_contour_mask(biased_y_pred, binary_mask, min_area=min_area)

    # ------------------------------------------------------------------
    # 4. Raw proxy (model input) and stretched copy (display only)
    # ------------------------------------------------------------------
    ndvi         = calculate_ndvi_from_rgb(image)
    display_ndvi = normalise_masked_ndvi(ndvi, red_contour_mask)

    # ------------------------------------------------------------------
    # 5. Segmentation TIF → colourised array
    # ------------------------------------------------------------------
    seg_data = cv2.imread(tif_path, cv2.IMREAD_UNCHANGED)
    if seg_data is None:
        import rasterio as rio
        with rio.open(tif_path) as seg_src:
            seg_data = seg_src.read(1)

    norm_seg    = (seg_data - seg_data.min()) / (seg_data.max() - seg_data.min() + 1e-8)
    colored_seg = (plt.cm.viridis(norm_seg)[:, :, :3] * 255).astype(np.uint8)

    # Colourised vegetation output: Apply viridis colormap to the final mask.
    # Cast to float32 first so 0.0 maps to purple and 1.0 maps to yellow.
    veg_colored = (plt.cm.viridis(red_contour_mask.astype(np.float32))[:, :, :3] * 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # 6. Species model on the raw proxy
    # ------------------------------------------------------------------
    # The total is deliberately discarded: it is not a field measurement.
    _, carbon_map = estimate_carbon(
        red_contour_mask, ndvi, pixel_area_m2, species_data=species_data
    )

    vegetated = red_contour_mask > 0
    n_veg = int(vegetated.sum())
    results = {
        "Vegetated Area": f"{n_veg * pixel_area_m2 / 10_000:.4f} hectares",
        "Assumed Pixel Area": f"{pixel_area_m2:g} m²",
        "Mean Raw RGB Proxy (vegetated, unitless)": (
            f"{ndvi[vegetated].mean():.3f}" if n_veg else "n/a"
        ),
        "Vegetated Pixels with Positive Proxy": (
            f"{(ndvi[vegetated] > 0).mean() * 100:.1f}%" if n_veg else "n/a"
        ),
    }

    # ------------------------------------------------------------------
    # 8. Visualisation arrays
    # ------------------------------------------------------------------
    # NDVI → JET colourmap (BGR→RGB)
    ndvi_viz    = (display_ndvi * 255).astype(np.uint8)
    ndvi_bgr    = cv2.applyColorMap(ndvi_viz, cv2.COLORMAP_JET)
    ndvi_bgr[red_contour_mask == 0] = 0
    ndvi_rgb    = cv2.cvtColor(ndvi_bgr, cv2.COLOR_BGR2RGB)

    # Carbon map → VIRIDIS colourmap (BGR→RGB)
    carbon_norm = carbon_map / (np.max(carbon_map) + 1e-10)
    carbon_viz  = (carbon_norm * 255).astype(np.uint8)
    carbon_bgr  = cv2.applyColorMap(carbon_viz, cv2.COLORMAP_VIRIDIS)
    carbon_rgb  = cv2.cvtColor(carbon_bgr, cv2.COLOR_BGR2RGB)

    return {
        "original_image":    image,
        "vegetation_mask":   veg_colored,
        "segmentation_mask": colored_seg,
        "ndvi_image":        ndvi_rgb,
        "carbon_map":        carbon_rgb,
        "results":           results,
        "species_mix":       species_mix(red_contour_mask, ndvi, species_data),
    }
