"""
vegetation/ndvi.py
------------------
Pseudo-NDVI calculation from RGB aerial imagery.

True NDVI requires a Near-Infrared (NIR) band. This module does not use one:
it computes a Green-Red-Blue colour proxy from the visible channels. The proxy
is not measured NDVI and has not been validated against field data.
"""

import numpy as np


def calculate_ndvi_from_rgb(image: np.ndarray) -> np.ndarray:
    """
    Calculate pseudo-NDVI from an RGB image array.

    The formula uses the green channel in place of NIR:

        pseudo-NDVI = (Green - Red) / (Green + Red + Blue + ε)

    Args:
        image: HxWx3 uint8 or float numpy array in RGB channel order.

    Returns:
        2-D float array of the same spatial dimensions with values in [-1, 1].
    """
    red   = image[:, :, 0].astype(float)
    green = image[:, :, 1].astype(float)
    blue  = image[:, :, 2].astype(float)

    epsilon = 1e-10  # Avoid division by zero
    pseudo_ndvi = (green - red) / (green + red + blue + epsilon)
    return pseudo_ndvi


def normalise_masked_ndvi(ndvi: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Min-max stretch the proxy over the masked pixels; zero everywhere else.

    A uniform region cannot be stretched, so it keeps its own value clipped to
    [0, 1] (a negative value would wrap around in the uint8 visualisation).
    """
    inside = mask > 0
    if not inside.any():
        return np.zeros_like(ndvi, dtype=float)

    lo, hi = ndvi[inside].min(), ndvi[inside].max()
    scaled = (ndvi - lo) / (hi - lo) if hi > lo else np.clip(ndvi, 0.0, 1.0)
    return np.where(inside, scaled, 0.0)
