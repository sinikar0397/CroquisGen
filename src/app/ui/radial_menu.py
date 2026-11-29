"""The radial menu that opens around the fingertip.

Drawn over the live camera view, not the croquis: the user is looking at their own
hand while choosing, so the menu has to appear where the hand is.

One wedge per entry in gestures.MENU_SECTORS, laid out from the same two angle
constants the hit test uses, and in a ring set by config.MENU_INNER_RADIUS /
MENU_OUTER_RADIUS. Nothing about the geometry is written down twice: when the
drawing had its own fixed 150 px and the hit test used a fraction of the frame
height, what the user aimed at and what they hit were different shapes.

The hovered wedge fills from its inner edge outward as the dwell runs, and wears
a halo. The halo is a few arcs of decreasing thickness, not a blurred copy: this
is redrawn on the main thread on every display pass, up to 60 times a second, and
a GaussianBlur here would be the most expensive thing in the loop.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from app.gestures import MENU_SECTORS, SECTOR_SPAN, SECTOR_START
from core import config
from core.types import Style, Target

_ACCENT = (209, 199, 61)      # BGR teal
_DIM = (120, 112, 104)
_TEXT = (245, 245, 245)
_WEDGE = (64, 60, 56)         # resting wedge
_HOT = (96, 92, 70)           # wedge under the fingertip, before the fill
_FILL = (228, 214, 120)       # the dwell filling in, bright against _HOT

# Where each wedge starts, taken from the same two constants the hit test uses
# so the drawing cannot drift away from what is actually selectable.
_WEDGE_START = tuple(SECTOR_START + i * SECTOR_SPAN for i in range(len(MENU_SECTORS)))
_SPAN = SECTOR_SPAN
_GAP = 2        # degrees trimmed off each end so the wedges read as buttons


def _wedge(centre, inner: float, outer: float, start: float, steps: int = 20) -> np.ndarray:
    """Polygon for one ring segment: out along the outer arc, back along the inner.

    cv2.ellipse can draw a thick arc, which looks like it should do this in one
    call, but a thickness of ~100 px gets round end caps and bulges into a blob
    rather than a wedge. The polygon is the honest shape.
    """
    angles = np.radians(np.linspace(start + _GAP, start + _SPAN - _GAP, steps))
    cos, sin = np.cos(angles), np.sin(angles)
    out = np.stack([centre[0] + outer * cos, centre[1] + outer * sin], axis=1)
    back = np.stack([centre[0] + inner * cos[::-1], centre[1] + inner * sin[::-1]], axis=1)
    return np.round(np.vstack([out, back])).astype(np.int32)


def draw_hold_progress(
    frame: np.ndarray, tip: tuple[float, float], progress: float, radius: int = 34
) -> None:
    """Arc that fills while the user holds a raised finger or an open palm.

    Without it a one-second hold feels like the app is ignoring them.
    """
    if progress <= 0.0:
        return
    centre = (int(tip[0]), int(tip[1]))
    cv2.circle(frame, centre, radius, _DIM, 2, cv2.LINE_AA)
    cv2.ellipse(frame, centre, (radius, radius), -90, 0, 360 * progress, _ACCENT, 4, cv2.LINE_AA)


def draw_menu(
    frame: np.ndarray,
    anchor: tuple[float, float],
    active: tuple[Style, Target, bool],
    hover: int | None = None,
    progress: float = 0.0,
) -> None:
    """Four wedges around `anchor`.

    active: (style, target, showing the camera) in use now, so the user can
        see where they are.
    hover: index into MENU_SECTORS the fingertip is over, or None.
    progress: 0..1 of that wedge's dwell.
    """
    centre = (int(anchor[0]), int(anchor[1]))
    height = frame.shape[0]
    inner = int(config.MENU_INNER_RADIUS * height)
    outer = int(config.MENU_OUTER_RADIUS * height)
    band = max(outer - inner, 2)
    mid = inner + band // 2

    overlay = frame.copy()
    for index, start in enumerate(_WEDGE_START):
        hot = index == hover
        cv2.fillPoly(overlay, [_wedge(centre, inner, outer, start)],
                     _HOT if hot else _WEDGE, cv2.LINE_AA)
        if hot and progress > 0.0:
            # The dwell fills the wedge from its inner edge outward.
            edge = inner + band * min(progress, 1.0)
            cv2.fillPoly(overlay, [_wedge(centre, inner, edge, start)], _FILL, cv2.LINE_AA)
    if hover is not None:
        # Halo: the wedge's own outline, repeated a little wider and thinner each
        # time. A blurred copy would look the same and cost far more, and this is
        # redrawn on every display pass.
        start = _WEDGE_START[hover]
        for step, thickness in enumerate((3, 2, 1)):
            # Outward only: growing inward too would spill the halo across the
            # dead-zone circle, which reads as a smudge rather than a glow.
            cv2.polylines(overlay, [_wedge(centre, inner + 1, outer + 3 + step * 4, start)],
                          True, _ACCENT, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)

    # Dead zone: inside this the fingertip has not committed to a direction yet.
    cv2.circle(frame, centre, inner, _TEXT, 1, cv2.LINE_AA)

    style, target, on_camera = active
    for index, sector in enumerate(MENU_SECTORS):
        a = math.radians(_WEDGE_START[index] + _SPAN / 2)
        cx = centre[0] + mid * math.cos(a)
        cy = centre[1] + mid * math.sin(a)
        current = (sector.camera if on_camera
                   else (sector.style, sector.target) == (style, target))
        lines = [line for line in sector.labels if line]
        for row, text in enumerate(lines):
            size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = cy - (len(lines) - 1) * 9
            position = (int(cx - size[0] / 2), int(top + row * 18 - 4))
            cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        _ACCENT if current else _TEXT, 1, cv2.LINE_AA)
