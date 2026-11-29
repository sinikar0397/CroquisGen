"""The renderer contract.

A renderer takes a PerceptionResult and returns an image. It never touches the
camera, the OpenCV window or application state. Two reasons that boundary is
strict: the two conversion models are being written by different people and only
have to satisfy this one signature, and a pure landmarks->image function is what
ports cleanly to the browser later, where MediaPipe produces the same landmarks
from JS.
"""
from __future__ import annotations

import random
from typing import Protocol

import cv2
import numpy as np

from core import config
from core.types import PerceptionResult, Target


class CroquisRenderer(Protocol):
    """Implemented by each croquis style."""

    name: str
    # True when render() keeps nothing between calls, which lets the threaded
    # loop run several render workers over different frames. This is the one
    # thing the loop needs to know beyond render() itself, and it is a statement
    # about the renderer, not a threading API: a renderer that smooths across
    # frames says False and is called from a single thread, as before.
    stateless: bool = False

    def render(
        self, result: PerceptionResult, target: Target, size: tuple[int, int]
    ) -> np.ndarray:
        """Draw one frame.

        Args:
            result: landmarks for this frame. May have no pose or no hand - return
                blank paper rather than raising.
            target: whether to draw the whole body or just the hand.
            size: (width, height) of the image to return.

        Returns:
            A BGR uint8 image of exactly `size`.
        """
        ...


# How far the window into the grain sheet can slide, and how far it is allowed to
# move between two frames. Generating 2.7 MB of noise per frame at 720p would cost
# more than drawing the croquis, so the sheet is built once and oversized by
# _GRAIN_SHIFT; each call takes a slightly different window of it, which is a
# slice and a copy.
#
# How often the window moves is the setting that matters, and it is config's
# PAPER_GRAIN_HOLD. Fibre is high-frequency by construction, so sliding it even
# one pixel re-rolls it to the eye (measured: a 1 px step changes a pixel by the
# same 6 levels an independent sheet would). There is therefore no "slight wobble"
# available - a sheet that moves every frame boils like sensor noise. Holding it
# for a stretch of frames and then stepping is what reads as paper.
_GRAIN_SHIFT = 48
_GRAIN_DRIFT = 2
_sheets: dict[tuple, np.ndarray] = {}
_window = [_GRAIN_SHIFT // 2, _GRAIN_SHIFT // 2]
_held = 0


def _grain_sheet(size: tuple[int, int], color: tuple[int, int, int], strength: float) -> np.ndarray:
    """An oversized sheet of paper-coloured grain. Cached; the key covers the
    colour and strength so editing either in config still takes effect."""
    key = (size, tuple(color), strength)
    sheet = _sheets.get(key)
    if sheet is not None:
        return sheet

    width, height = size
    h, w = height + _GRAIN_SHIFT, width + _GRAIN_SHIFT
    # Fixed seed: the variation between frames comes from moving the window, not
    # from rebuilding the sheet, so there is nothing to gain from a random one.
    rng = np.random.default_rng(0)
    # Fibre carries almost all of it. A little low-frequency mottling stops it
    # reading as digital noise, but it has to stay faint - at full canvas size an
    # equal share of blotches looks like concrete, not paper. The two variances
    # sum to about strength**2, so PAPER_GRAIN really is the resulting deviation.
    fibre = rng.normal(0.0, strength * 0.94, (h, w, 1))
    blotch = rng.normal(0.0, strength * 0.34, (max(h // 40, 2), max(w // 40, 2)))
    blotch = cv2.resize(blotch, (w, h), interpolation=cv2.INTER_CUBIC)[:, :, None]
    # One value per pixel rather than per channel, so the grain shades the paper
    # instead of tinting it.
    sheet = np.clip(np.asarray(color, dtype=float) + fibre + blotch, 0, 255).astype(np.uint8)

    if len(_sheets) > 3:  # a run uses one or two canvas sizes; do not grow forever
        _sheets.clear()
    _sheets[key] = sheet
    return sheet


def blank_paper(size: tuple[int, int]) -> np.ndarray:
    """A fresh sheet of paper to draw on.

    With config.PAPER_GRAIN the sheet carries a paper texture, re-laid every
    PAPER_GRAIN_HOLD calls. Every renderer gets its canvas from here, so both
    styles and the "nothing rendered yet" screen are on the same paper.
    """
    global _held
    width, height = size
    if not config.PAPER_GRAIN:
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:] = config.PAPER_COLOR
        return canvas

    sheet = _grain_sheet(size, config.PAPER_COLOR, config.PAPER_GRAIN)
    if _held <= 0:
        _held = max(int(config.PAPER_GRAIN_HOLD), 1)
        limit = _GRAIN_SHIFT - 1
        # Never a no-op: a step of zero, or one clamped flat against an edge,
        # would re-lay the sheet to exactly where it already was. Hence a
        # non-zero step on one axis, and reflecting off the edges rather than
        # clamping to them.
        steps = [random.randint(-_GRAIN_DRIFT, _GRAIN_DRIFT) for _ in (0, 1)]
        if not any(steps):
            steps[0] = _GRAIN_DRIFT
        for axis, step in enumerate(steps):
            moved = _window[axis] + step
            if moved < 0:
                moved = -moved
            elif moved > limit:
                moved = 2 * limit - moved
            _window[axis] = moved
    _held -= 1
    y, x = _window
    return sheet[y:y + height, x:x + width].copy()


def scaled_points(
    normalised: np.ndarray, size: tuple[int, int], fit: float | None = None
) -> np.ndarray:
    """Normalised landmarks -> pixel coordinates in an image of `size`.

    `fit` is a margin fraction; passing it re-centres and zooms the subject to fill
    the canvas, which is what hand mode needs - a hand occupies a small part of the
    frame, and drawing it at frame scale would waste most of the paper. Note that
    stroke widths then have to be derived from the returned points, not from the
    frame size, or they end up scaled for the wrong subject.
    """
    width, height = size
    points = normalised[:, :2].astype(np.float32).copy()

    if fit is not None:
        margin = fit
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        scale = (1.0 - 2 * margin) / span.max()
        centre = (lo + hi) / 2.0
        points = (points - centre) * scale + 0.5

    points[:, 0] *= width
    points[:, 1] *= height
    return points


def tapered_line(
    canvas: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    start_width: float,
    end_width: float,
    color: tuple[int, int, int] = config.INK_COLOR,
) -> None:
    """A stroke that changes thickness along its length.

    Uniform-width lines are what make generated skeletons read as diagrams rather
    than drawings; varying the width is most of the difference.
    """
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 1e-3:
        return
    normal = np.array([-direction[1], direction[0]], dtype=np.float32) / length

    quad = np.array(
        [
            start + normal * start_width / 2,
            end + normal * end_width / 2,
            end - normal * end_width / 2,
            start - normal * start_width / 2,
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(canvas, quad, color, lineType=cv2.LINE_AA)


def body_scale(points: np.ndarray) -> float:
    """A length to size strokes and shapes against: the shoulder span.

    Everything derived from this stays consistent whether the subject is close to
    the camera or far from it.
    """
    from core.landmarks import L_SHOULDER, R_SHOULDER

    span = float(np.linalg.norm(points[L_SHOULDER] - points[R_SHOULDER]))
    return max(span, 1.0)


def visible(
    result: PerceptionResult, *indices: int, threshold: float = config.MIN_VISIBILITY
) -> bool:
    """True when every listed pose landmark is confidently seen.

    Skipping low-confidence limbs is better than drawing them: a guessed elbow
    produces a bent arm that is not there, and the point of the reference image is
    anatomical correctness.
    """
    if result.pose_visibility is None:
        return False
    return all(float(result.pose_visibility[i]) >= threshold for i in indices)
