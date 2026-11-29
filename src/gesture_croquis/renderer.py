"""Gesture croquis - the flow of the pose in a few loose lines.

Owner: 박준현.

Two engines, picked by config.GESTURE_CROQUIS_ENGINE.

**"s4"** (default) runs this package's real abstraction stage,
s4_gesture.build_croquis: candidate line-of-action chains scored and fitted as
cubic Béziers, rhythm lines per limb, torso squash, and the line-weight model.
See realtime.py for how a PerceptionResult becomes the PoseFrame it wants.

That frame is in 3D mode whenever MediaPipe's metric landmarks place onto the 2D
ones, so S3's static load runs too and the weight model gets its full set of
terms. A frame whose placement does not reproject degrades to 2D mode on its own.

Two things here exist because this is video rather than a photo, and both are the
reason the renderer is no longer stateless:

* **The previous frame's line of action is handed back** as prefer_loa. Candidate
  chains often score within a few percent of each other, and without the 15%
  hysteresis in S4Params the winner flips frame to frame and the heaviest line in
  the drawing jumps between the spine and an arm.
* **MediaPipe's depth is smoothed** across frames. It is far noisier than its xy,
  and the front/behind accents are a threshold on depth differences, so raw depth
  makes strokes blink between accented and lost.

**"placeholder"** draws the line of action and tapered limb strokes straight from
the landmarks. Geometric, about 7 ms, and the cheapest path by a wide margin. It
is what `--placeholder` selects, what the hand target always draws, and where a
frame S4 cannot handle falls back to.

S4 is still missing S5, the stroke stylisation.

The planned further replacement is an unpaired skeleton -> croquis model trained
CycleGAN-style, since no paired dataset exists. When it lands, it only has to keep
the render() signature below; everything it needs is already in PerceptionResult
(2D landmarks, visibility, metric 3D landmarks, segmentation mask).

Dataset preparation runs offline and is not bound by the 30 ms frame budget, so it
is free to use heavier pose models than the one driving the live app. Note that
neither MediaPipe nor OpenPose extracts reliable skeletons from line art, so
pulling skeletons out of scraped croquis images is the risky half of the data plan
- rendered 3D poses are the dependable source.
"""
from __future__ import annotations

import cv2
import numpy as np

from core import config
from core.landmarks import HAND_EDGES, L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, MIDDLE_TIP, NOSE, R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST, WRIST
from core.types import PerceptionResult, Target
from render.base import blank_paper, body_scale, scaled_points, tapered_line, visible
from render.outline import draw_silhouette

from . import realtime

# Limb chains drawn as single continuous strokes. Drawing a limb as one stroke
# rather than two segments is what gives it flow.
_LIMB_CHAINS = (
    (L_SHOULDER, L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW, R_WRIST),
    (L_HIP, L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE, R_ANKLE),
)

# Weight of the new frame in the pose_world smoothing. Same order as the
# constructive renderer uses on the same array.
_WORLD_ALPHA = 0.4


class GestureCroquisRenderer:
    name = "Gesture Croquis"
    # Carries the previous frame's line of action and smoothed depth, so the
    # render stage keeps this on one thread. It used to be stateless; the
    # declaration cannot be per-engine because it is read per frame while
    # --placeholder is fixed at start-up, and the stateful engine is the default.
    stateless = False

    def __init__(self) -> None:
        # Why the last S4 failure is kept instead of raised: a renderer that
        # throws kills the render thread, and an unusual pose is not a bug worth
        # stopping the app for. Read it when a croquis looks wrong.
        self.last_s4_error: str | None = None
        self._loa_name: str | None = None
        self._world: np.ndarray | None = None

    def render(
        self, result: PerceptionResult, target: Target, size: tuple[int, int]
    ) -> np.ndarray:
        # Read per frame so --s4 can switch engines without rebuilding anything.
        # The hand target has no S4 path: every stage of it is about a body.
        if config.GESTURE_CROQUIS_ENGINE == "s4" and target is not Target.HAND:
            canvas = self._draw_s4(result, size)
            if canvas is not None:
                return canvas

        canvas = blank_paper(size)
        if target is Target.HAND:
            self._draw_hand(canvas, result, size)
        else:
            self._draw_body(canvas, result, size)
        return canvas

    def _smooth_world(self, result: PerceptionResult) -> np.ndarray | None:
        """MediaPipe's metric landmarks, smoothed across frames.

        Its depth is much noisier than its xy, and the front/behind accents are a
        threshold on depth differences between strokes, so raw depth makes them
        blink. One exponential pass is enough and costs nothing measurable.
        """
        world = result.pose_world
        if world is None:
            self._world = None
            return None
        if self._world is None or self._world.shape != world.shape:
            self._world = np.asarray(world, dtype=np.float32).copy()
        else:
            self._world = (_WORLD_ALPHA * world
                           + (1 - _WORLD_ALPHA) * self._world).astype(np.float32)
        return self._world

    def _draw_s4(
        self, result: PerceptionResult, size: tuple[int, int]
    ) -> np.ndarray | None:
        """build_croquis rasterised onto paper. None = fall back.

        Imported here rather than at module scope so the placeholder engine
        never pays for loading S4 and its dependencies.
        """
        from . import s4_gesture

        frame = realtime.pose_frame(result, size, pose_world=self._smooth_world(result))
        if frame is None:
            # Nobody in the frame: the placeholder returns blank paper. Drop the
            # remembered chain too, or the next person inherits it.
            self._loa_name = None
            return None
        paper = blank_paper(size)
        if config.S4_CONTOUR:
            # Into the background rather than over the finished croquis: on top it
            # would cut across every stroke it touches, and it is context sitting
            # behind the drawing, not part of it.
            draw_silhouette(paper, result.segmentation, thickness=2, alpha=0.25)
        try:
            croquis = s4_gesture.build_croquis(frame, layers=config.S4_LAYERS,
                                               prefer_loa=self._loa_name)
            # fit=False keeps the strokes in the canvas's own pixels, which is
            # what realtime.pose_frame set img_hw to. supersample=1 because the
            # 2x pass costs more than the anti-aliasing is worth here.
            canvas = s4_gesture.render_preview(
                croquis, size=(size[1], size[0]), bg=paper, fit=False,
                supersample=1, color=config.INK_COLOR, loa_color=config.LOA_COLOR,
            )
        except Exception as exc:  # noqa: BLE001 - see last_s4_error above
            self.last_s4_error = f"{type(exc).__name__}: {exc}"
            return None
        self._loa_name = croquis.loa["name"]
        self.last_s4_error = None
        return canvas

    def _draw_body(
        self, canvas: np.ndarray, result: PerceptionResult, size: tuple[int, int]
    ) -> None:
        if result.pose is None:
            return

        draw_silhouette(canvas, result.segmentation, thickness=2, alpha=0.25)

        points = scaled_points(result.pose, size)
        scale = body_scale(points)

        # Line of action: head -> chest -> pelvis, the curve the whole pose hangs
        # off. Drawn heaviest because it is the thing a croquis is actually about.
        chest = (points[L_SHOULDER] + points[R_SHOULDER]) / 2
        pelvis = (points[L_HIP] + points[R_HIP]) / 2
        if visible(result, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP):
            tapered_line(canvas, points[NOSE], chest, scale * 0.10, scale * 0.16)
            tapered_line(canvas, chest, pelvis, scale * 0.16, scale * 0.11)

        # Limbs taper toward the extremities, the way a brush empties out.
        for chain in _LIMB_CHAINS:
            if not visible(result, *chain):
                continue
            widths = np.linspace(scale * 0.11, scale * 0.04, len(chain))
            for i in range(len(chain) - 1):
                tapered_line(
                    canvas,
                    points[chain[i]],
                    points[chain[i + 1]],
                    float(widths[i]),
                    float(widths[i + 1]),
                )

        head_radius = int(scale * 0.30)
        if head_radius > 1:
            cv2.circle(
                canvas,
                tuple(points[NOSE].astype(int)),
                head_radius,
                config.INK_COLOR,
                max(2, int(scale * 0.05)),
                lineType=cv2.LINE_AA,
            )

    def _draw_hand(
        self, canvas: np.ndarray, result: PerceptionResult, size: tuple[int, int]
    ) -> None:
        if result.hand is None:
            return
        points = scaled_points(result.hand, size, fit=0.12)
        # Hand length, measured after the fit-to-canvas zoom.
        span = float(np.linalg.norm(points[WRIST] - points[MIDDLE_TIP])) or 1.0
        for a, b in HAND_EDGES:
            tapered_line(canvas, points[a], points[b], span * 0.026, span * 0.015)
