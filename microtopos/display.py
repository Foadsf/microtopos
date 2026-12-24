"""Finishing of pictures that are meant to be looked at: the live view, still images, the colour all-in-focus image.

Nothing here feeds a measurement. The functions take a copy of the camera's values and return 8-bit pictures for the
screen or for files that say they are display-processed; heights, focus measures, recordings, darks and flats are
made from the camera's own values, elsewhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from .calibration import white_balance_gains

STRETCH_LO_PCT, STRETCH_HI_PCT = 0.5, 99.7
STRETCH_MIN_SPAN = 4.0  # DN: never stretch a flat frame's noise to full contrast
STRETCH_SMOOTH = 0.3  # weight of the new frame, so the brightness does not flicker frame to frame

# A frame's darkest pixels are taken as the sensor's black only up to this level; a brighter darkest pixel is specimen
# and keeps its brightness. The ToupTek's measured pedestal was 10-12 DN in all its recordings (December 2026).
BLACK_MAX_DN = 12.0
PICTURE_MIN_SPAN = 25.0  # DN: a frame with less than this above black stays dark (at most 10x brighter), noise and all
# Display curve x^0.6 for frames that are proportional to the light (raw Bayer data): a screen expects gamma-encoded
# values. 0.6 matched the camera vendor's own program by eye (ToupTek, 2026-12-24). Cameras that send JPEG or YUV have
# encoded their frames already; a second curve only washed them out (MikrOkular recording of 2026-12-04).
LINEAR_EXPONENT = 0.6
LOOK_SAMPLES = 10000  # pixels a look is estimated from
AUTO_GAIN_LIMIT = 3.0  # an automatic gain beyond this (or its inverse) would be the specimen's colour, not the lamp's

BALANCE_AUTO, BALANCE_SET = "automatic", "set by the user"
BALANCE_NONE, BALANCE_GREY = "none", "grey image"


def frame_percentile(img: np.ndarray, pct: float) -> float:
    """Percentile of the finite pixels, on a subsample (the live preview is redrawn several times a second)."""
    step = max(1, int(np.sqrt(img.size / 40000)))
    v = img[::step, ::step]
    v = v[np.isfinite(v)]
    return float(np.percentile(v, pct)) if v.size else 0.0


def stretch_levels(img: np.ndarray, previous: tuple[float, float] | None = None) -> tuple[float, float]:
    """Display levels (low, high) that spread the frame's own brightness range over the whole grey scale.
    For display only: the pixel values themselves (and the cursor readout) are unchanged."""
    lo = frame_percentile(img, STRETCH_LO_PCT)
    hi = frame_percentile(img, STRETCH_HI_PCT)
    if hi - lo < STRETCH_MIN_SPAN:
        lo = max(0.0, 0.5 * (lo + hi) - STRETCH_MIN_SPAN / 2)
        hi = lo + STRETCH_MIN_SPAN
    if previous is not None:
        a = STRETCH_SMOOTH
        lo, hi = a * lo + (1 - a) * previous[0], a * hi + (1 - a) * previous[1]
    return lo, hi


@dataclass(frozen=True)
class PictureLook:
    """How a colour frame is turned into a picture: 255 * clip((DN - black) * gains / white, 0, 1) ** exponent."""
    black: tuple[float, float, float]  # B, G, R, in DN
    gains: tuple[float, float, float]  # B, G, R
    white: float  # DN above black, after the gains, shown as full white
    exponent: float
    balance: str  # one of the BALANCE_ words

    def brief(self) -> str:
        """describe() in a few words, for a status line that must stay on one row."""
        balance = {BALANCE_AUTO: "automatic white balance (a guess)", BALANCE_SET: "your white balance",
                   BALANCE_NONE: "camera's colours", BALANCE_GREY: "grey image"}[self.balance]
        return balance + (f", x^{self.exponent:g}" if self.exponent != 1.0 else "")

    def describe(self) -> str:
        """One line for the user: what was done to the picture."""
        balance = {BALANCE_AUTO: "automatic white balance (can be wrong on a coloured specimen)",
                   BALANCE_SET: "your white balance",
                   BALANCE_NONE: "the camera's own colour balance (too few usable pixels to balance)",
                   BALANCE_GREY: "grey image"}[self.balance]
        curve = f", brightness curve x^{self.exponent:g}" if self.exponent != 1.0 else ""
        return f"{balance}, black and white levels from the image{curve}"

    def eased_from(self, previous: PictureLook | None) -> PictureLook:
        """This look approached gradually from the one shown before, so that a live view does not flicker. A change
        of balance or curve is taken over at once."""
        if previous is None or (previous.balance, previous.exponent) != (self.balance, self.exponent):
            return self

        def ease(new, old):
            return STRETCH_SMOOTH * new + (1 - STRETCH_SMOOTH) * old

        return replace(self, black=tuple(map(ease, self.black, previous.black)),
                       gains=tuple(map(ease, self.gains, previous.gains)), white=ease(self.white, previous.white))

    def as_dict(self) -> dict:
        """The numbers, for a file's provenance."""
        return {"display_processed": True, "description": self.describe(), "channel_order": "B, G, R", **asdict(self)}


def picture_look(bgr: np.ndarray, *, balanced: bool, linear: bool) -> PictureLook:
    """Choose the look of a colour frame (H x W x 3, B, G, R, 0..255 scale).

    balanced: the user's white balance is already in the values, so the colours are left alone; otherwise the gains
    are estimated here with calibration.white_balance_gains (grey world), the function behind the White balance button.
    linear: the values are proportional to the light (raw Bayer data) and get the display curve LINEAR_EXPONENT."""
    step = max(1, int(np.sqrt(bgr.shape[0] * bgr.shape[1] / LOOK_SAMPLES)))
    f = bgr[::step, ::step].astype(np.float32)
    black = np.array([min(frame_percentile(f[..., c], STRETCH_LO_PCT), BLACK_MAX_DN) for c in range(3)], np.float32)
    x = np.maximum(f - black, 0.0)

    def white_of(img) -> float:
        return max(PICTURE_MIN_SPAN, *(frame_percentile(img[..., c], STRETCH_HI_PCT) for c in range(3)))

    gains, balance = np.ones(3, np.float32), BALANCE_SET
    if np.array_equal(f[..., 0], f[..., 1]) and np.array_equal(f[..., 1], f[..., 2]):
        balance = BALANCE_GREY
    elif not balanced:
        try:  # on the 0..255 scale of the picture, so that a dim frame has usable pixels too
            gains = np.clip(white_balance_gains(x * (255.0 / white_of(x))), 1 / AUTO_GAIN_LIMIT, AUTO_GAIN_LIMIT)
            balance = BALANCE_AUTO
        except ValueError:
            balance = BALANCE_NONE
    white = white_of(x * gains)
    exponent = LINEAR_EXPONENT if linear else 1.0
    return PictureLook(tuple(float(v) for v in black), tuple(float(v) for v in gains), float(white), exponent, balance)


def product_look(product: dict, bgr: np.ndarray) -> PictureLook:
    """The look for a finished colour image (all-in-focus, stack, super-resolution). `product` is its result dict:
    "white_balance" says whether the user's gains are already in it, "focus_channel" whether the camera sent raw
    Bayer data (calibration.native_focus_channel)."""
    return picture_look(bgr, balanced=bool(product.get("white_balance")),
                        linear=product.get("focus_channel") == "green")


def finish_picture(bgr: np.ndarray, look: PictureLook) -> np.ndarray:
    """The picture (H x W x 3, uint8, R, G, B) of a colour frame (B, G, R, 0..255 scale). The input is not changed."""
    k = np.array(look.gains) / look.white
    to_rgb = np.zeros((3, 4))  # one matrix: subtract black, scale, and reverse the channel order
    for c in range(3):
        to_rgb[2 - c, c], to_rgb[2 - c, 3] = k[c], -look.black[c] * k[c]
    x = np.clip(cv2.transform(np.ascontiguousarray(bgr, np.float32), to_rgb), 0.0, 1.0)
    if look.exponent != 1.0:
        x = cv2.pow(x, look.exponent)
    return cv2.convertScaleAbs(x, alpha=255.0)
