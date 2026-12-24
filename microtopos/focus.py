"""Focus measures: per-pixel maps (for shape-from-focus) and global scores (for live state detection)."""

from __future__ import annotations

import cv2
import numpy as np

MEASURES = ("DoG band-pass", "Tenengrad", "SML", "Vollath F4", "Vollath F5")


def _as_float(img: np.ndarray) -> np.ndarray:
    """Float working copy of a frame. Integer frames (uint8, uint16) must be converted BEFORE any differencing or
    squaring: on uint8 a - b wraps modulo 256 and d * d overflows. Intensity scale is preserved (a uint16 frame
    stored as 257 x its uint8 equivalent scores 257 x higher in amplitude, 257^2 x in energy)."""
    return np.asarray(img, dtype=np.float32)


def _box(a: np.ndarray, win: int) -> np.ndarray:
    return cv2.boxFilter(a, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REFLECT)


def _shift_left(img: np.ndarray, k: int) -> np.ndarray:
    """img(x + k) with the right border reflected (np.roll would wrap the left edge onto the right)."""
    padded = cv2.copyMakeBorder(img, 0, 0, 0, k, cv2.BORDER_REFLECT)
    return padded[:, k:]


def focus_map(img: np.ndarray, measure: str = "DoG band-pass", window: int = 9, psf_sigma_px: float = 1.0) -> np.ndarray:
    """Local focus energy, averaged over a window x window box (no subsampling, no spatial offset)."""
    img = _as_float(img)
    if measure == "DoG band-pass":
        s1 = max(0.8, 0.8 * psf_sigma_px)
        bp = cv2.GaussianBlur(img, (0, 0), s1) - cv2.GaussianBlur(img, (0, 0), 2.5 * s1)
        return _box(bp * bp, window)
    if measure == "Tenengrad":
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        return _box(gx * gx + gy * gy, window)
    if measure == "SML":
        k = np.array([[-1, 2, -1]], np.float32)
        lx = np.abs(cv2.filter2D(img, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT))
        ly = np.abs(cv2.filter2D(img, cv2.CV_32F, k.T, borderType=cv2.BORDER_REFLECT))
        return _box(lx + ly, window)
    if measure in ("Vollath F4", "Vollath F5"):
        i1 = _shift_left(img, 1)
        p1 = _box(img * i1, window)
        if measure == "Vollath F4":
            i2 = _shift_left(img, 2)
            return np.maximum(p1 - _box(img * i2, window), 0.0)
        # F5 = sum I(x)I(x+1) - N * mean(I)^2  (local version)
        m = _box(img, window)
        return np.maximum(p1 - m * m, 0.0)
    raise ValueError(f"unknown focus measure {measure!r}")


# Contrast normalisation of a focus map (contrast_normalise): the local brightness is the mean over a square of
# BRIGHTNESS_WINDOWS focus windows, and brightness below BRIGHTNESS_FLOOR_DN (on the 0..255 scale) counts as that
# floor, so that black, dark-subtracted areas do not turn noise into contrast.
BRIGHTNESS_WINDOWS = 3
BRIGHTNESS_FLOOR_DN = 2.0


def brightness_reach_px(window: int) -> int:
    """Half width (px) of the local-brightness box contrast_normalise uses for this focus window."""
    return (BRIGHTNESS_WINDOWS * window) // 2


def contrast_normalise(fm: np.ndarray, img: np.ndarray, window: int) -> np.ndarray:
    """Focus map divided by the square of the local brightness: the focus energy of a band-pass or gradient
    measure scales with the square of the light falling on the surface, its ratio to the squared local mean does
    not. Under light that varies across the field and changes during a sweep (a lamp switched on, moved or
    dimmed; daylight), a pixel's focus curve then follows only the sharpness of the image, and its peak stays at
    the height of the surface. A light that is the same in every frame only rescales each pixel's curve, which
    leaves the fitted peak and its confidence (computed on log values) unchanged. Light that adds to the image
    without passing through the specimen's reflectance (stray light, glare in the optics) is not removed; the
    dark frame (camera offset) must be subtracted first, as the corrector does."""
    side = 2 * brightness_reach_px(window) + 1
    m = cv2.boxFilter(_as_float(img), cv2.CV_32F, (side, side), borderType=cv2.BORDER_REFLECT)
    np.maximum(m, BRIGHTNESS_FLOOR_DN, out=m)
    return (fm / (m * m)).astype(np.float32)


def brenner(img: np.ndarray) -> float:
    """Mean squared 2-pixel horizontal difference (Brenner), a fast global sharpness score."""
    img = _as_float(img)
    d = img[:, 2:] - img[:, :-2]
    return float(np.mean(d * d, dtype=np.float64))


def tile_scores(img: np.ndarray, grid: int = 4, measure_sigma: float = 1.0) -> np.ndarray:
    """Band-pass energy per tile of a grid x grid layout (used for sweep segmentation and coverage)."""
    img = _as_float(img)
    bp = cv2.GaussianBlur(img, (0, 0), measure_sigma) - cv2.GaussianBlur(img, (0, 0), 2.5 * measure_sigma)
    e = bp * bp
    h, w = e.shape
    th, tw = h // grid, w // grid
    return e[: th * grid, : tw * grid].reshape(grid, th, grid, tw).mean(axis=(1, 3)).ravel()
