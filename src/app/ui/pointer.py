"""Pressing things with a hand, on the screens that have no camera behind them.

The radial menu does this around a fingertip; home and the gallery do it on
rectangles laid out on paper. The shared parts are here: where the hand is
pointing, how long it has been pointing there, and how that looks.

**Nothing here draws text.** Korean goes through PIL and that costs a frame
conversion, so the screens collect every label and draw them in one pass (see
app/ui/text.py). These functions draw shapes only, which lets the screens bake
their resting state into one cached image and leave just the hover and the
cursor to be drawn per frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core import config

ACCENT = (40, 170, 230)     # BGR: the gold from the logo, warm against the paper
FACE = (214, 222, 230)      # button face, a shade down from the paper
EDGE = (150, 150, 155)
CURSOR = (60, 60, 64)


def to_screen(point, camera: tuple[int, int], screen: tuple[int, int]):
    """Fingertip in camera pixels -> pointer position on screen.

    config.POINTER_REACH is stretched to fill the screen, the way a trackpad
    maps a small pad onto a large display. Without it the bottom of the screen
    is unreachable: pointing down there puts the hand itself out of frame, and a
    hand the detector cannot see cannot press anything.

    Beyond the reachable box the pointer clamps to the edge rather than
    stopping short, so the far corners stay usable.
    """
    if point is None:
        return None
    x0, y0, x1, y1 = config.POINTER_REACH
    across = (point[0] / camera[0] - x0) / (x1 - x0)
    down = (point[1] / camera[1] - y0) / (y1 - y0)
    return (min(max(across, 0.0), 1.0) * screen[0],
            min(max(down, 0.0), 1.0) * screen[1])


@dataclass(frozen=True)
class Button:
    """A rectangle the hand can press. `key` is what it means to the caller."""

    key: str
    rect: tuple[int, int, int, int]      # x, y, w, h
    label: str = ""

    def contains(self, point: tuple[float, float] | None) -> bool:
        if point is None:
            return False
        x, y, w, h = self.rect
        return x <= point[0] <= x + w and y <= point[1] <= y + h

    @property
    def centre(self) -> tuple[int, int]:
        x, y, w, h = self.rect
        return x + w // 2, y + h // 2


class Dwell:
    """Hover a button long enough and it fires.

    The same bargain the radial menu makes: with no click to press, time spent
    is the only signal of intent that cannot be given by accident. Moving off
    the button abandons it, so there is always a way out before it fires.
    """

    def __init__(self) -> None:
        self.target: str | None = None
        self._since_ms: int | None = None
        self._spent = False

    def update(self, point, buttons: list[Button], now: int, hold_ms: int) -> str | None:
        """Returns the key of a button whose dwell just completed, else None.

        Once per visit, not once per hold: a hand resting on a button would
        otherwise fire it again every few seconds. Moving off and back is a new
        press, which is the same rule the gesture layer uses for a held pose.
        """
        over = next((b.key for b in buttons if b.contains(point)), None)
        if over != self.target:
            self.target, self._since_ms, self._spent = over, now, False
            return None
        if over is None or self._since_ms is None or self._spent:
            return None
        if now - self._since_ms < hold_ms:
            return None
        self._spent = True
        return over

    def progress(self, now: int, hold_ms: int) -> float:
        if self.target is None or self._since_ms is None or self._spent:
            return 0.0
        return min(1.0, max(0.0, (now - self._since_ms) / hold_ms))

    def reset(self) -> None:
        self.target = self._since_ms = None
        self._spent = False


def draw_button(frame: np.ndarray, button: Button) -> None:
    """The resting state, meant to be baked into a screen's cached background."""
    x, y, w, h = button.rect
    cv2.rectangle(frame, (x, y), (x + w, y + h), FACE, -1, cv2.LINE_AA)
    cv2.rectangle(frame, (x, y), (x + w, y + h), EDGE, 1, cv2.LINE_AA)


def draw_press(frame: np.ndarray, button: Button, progress: float) -> None:
    """The hover: a glow, and the dwell filling the button from the top down.

    The fill is translucent and goes over the label rather than under it, so the
    cached background can keep the text and this can still be drawn on top of it
    every frame without re-rendering any.
    """
    x, y, w, h = button.rect
    filled = int(h * min(max(progress, 0.0), 1.0))
    if filled > 0:
        band = frame[y:y + filled, x:x + w]
        tint = np.empty_like(band)
        tint[:] = ACCENT
        cv2.addWeighted(tint, 0.45, band, 0.55, 0, dst=band)
    for step, thickness in enumerate((3, 2, 1)):
        grow = 2 + step * 3
        cv2.rectangle(frame, (x - grow, y - grow), (x + w + grow, y + h + grow),
                      ACCENT, thickness, cv2.LINE_AA)


def draw_cursor(frame: np.ndarray, point: tuple[float, float] | None,
                radius: int = 13) -> None:
    """Where the hand is pointing. A ring with a dot in it rather than a drawn
    hand: the point being aimed with has to be unambiguous."""
    if point is None:
        return
    centre = (int(point[0]), int(point[1]))
    cv2.circle(frame, centre, radius + 2, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(frame, centre, radius, CURSOR, 2, cv2.LINE_AA)
    cv2.circle(frame, centre, 3, CURSOR, -1, cv2.LINE_AA)


def blit(frame: np.ndarray, image: np.ndarray, centre: tuple[int, int]) -> None:
    """Draw an RGBA image centred at `centre`, clipped to the frame.

    The logos carry real transparency, unlike the tutorial silhouettes, which
    are flat black-on-white and get thresholded instead.
    """
    h, w = image.shape[:2]
    x0, y0 = centre[0] - w // 2, centre[1] - h // 2
    sx, sy = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    piece = image[sy:sy + frame.shape[0] - y0, sx:sx + frame.shape[1] - x0]
    if piece.size == 0:
        return
    region = frame[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]]
    if piece.shape[2] == 4:
        alpha = piece[:, :, 3:4].astype(np.float32) / 255.0
        region[:] = (region * (1 - alpha) + piece[:, :, :3] * alpha).astype(np.uint8)
    else:
        region[:] = piece


def fit(image: np.ndarray, box: tuple[int, int]) -> np.ndarray:
    """Scale to fit inside `box` without distorting it."""
    h, w = image.shape[:2]
    scale = min(box[0] / w, box[1] / h)
    return cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)
