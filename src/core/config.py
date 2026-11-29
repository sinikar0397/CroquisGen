"""Tunables in one place.

Numbers that affect the frame budget are commented with what they cost. Measured
on an M-series CPU at 1280x720 with tools/bench_perception.py.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
CAPTURE_DIR = PROJECT_ROOT / "captures"

# Which landmark source perception.get_backend() builds. This is the line that
# changes when the RTMPose stack in gesture_croquis/ grows a real-time path;
# everything downstream sees the same PerceptionResult either way.
POSE_BACKEND = "mediapipe"

# "full" costs ~25 ms/frame, "lite" ~15 ms. Drop to lite if the renderers push the
# loop under 30 fps - lite loses accuracy mostly on occluded limbs.
POSE_MODEL = MODEL_DIR / "pose_landmarker_full.task"
# GestureRecognizer is a superset of HandLandmarker - same 21 landmarks plus a
# pre-trained label at the same cost - so hand_landmarker.task is not needed.
GESTURE_MODEL = MODEL_DIR / "gesture_recognizer.task"

CAMERA_INDEX = 0
# Capture resolution barely affects inference time - MediaPipe resizes to the
# model's own input internally - so there is no speed reason to capture small.
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MIRROR = True  # selfie view: the user's right hand should appear on the right

# Pose runs every frame; hand runs every Nth. Gestures are slow enough to track at
# ~10 fps, and this is what keeps the combined loop above 30 fps:
# pose 25 ms + hand 19/3 ms = ~31 ms.
HAND_EVERY_N_FRAMES = 3

# Segmentation adds ~2 ms in VIDEO mode and gives a clean person silhouette, which
# is far more robust than running an edge filter over the raw frame.
OUTPUT_SEGMENTATION = True

POSE_MIN_CONFIDENCE = 0.5
HAND_MIN_CONFIDENCE = 0.5
# Landmarks below this confidence are not drawn - better a missing limb than one
# the model invented.
MIN_VISIBILITY = 0.5

# --- gesture event tuning -------------------------------------------------
# A label must hold for this many consecutive hand reads before it fires, which
# filters the single-frame misclassifications that happen during motion blur.
GESTURE_STABLE_READS = 2
# No second event for this long after one fires.
GESTURE_COOLDOWN_MS = 800
# "손가락 하나 세워서 1초 이상" from the plan.
MENU_HOLD_MS = 1000
# Fingertip must travel this far from the menu centre, as a fraction of frame
# height, before a sector counts as chosen.
MENU_SELECT_RADIUS = 0.12

# --- rendering ------------------------------------------------------------
# All three are BGR, not RGB - that is OpenCV's order and what every drawing call
# here expects. Writing a warm colour in RGB order gets you a cool one on screen,
# so the RGB value is spelled out next to each.
PAPER_COLOR = (225, 235, 240)  # = RGB(240, 235, 225), warm sketchbook cream
# Grain under the drawing, as a standard deviation in 8-bit levels. 0 = flat
# colour. Around 6 reads as paper fibre; past ~12 it looks like sensor noise
# instead of a page. Costs nothing per frame - in fact the croquis got ~4 ms
# faster, because slicing a prepared sheet beats broadcasting a colour across
# 2.7 MB. See render.base.blank_paper for how the sheet is made and reused.
PAPER_GRAIN = 6
# Croquis frames a sheet is held before the grain is re-laid.
#
# There is no "slightly wobbling" grain to be had: fibre is high-frequency, so
# shifting it one pixel changes every pixel as much as a completely new sheet
# would. Re-laying every frame therefore boils like sensor noise rather than
# looking like paper. What works is holding a sheet still and re-laying it now
# and then. 20 is about half a second at the croquis rate - the page reads as
# fixed while you hold a pose, and freshens as you move. 1 = re-lay every frame
# (boils), a large number = one fixed sheet for the whole run, which is the
# pre-rendered-background look without the file.
PAPER_GRAIN_HOLD = 20
INK_COLOR = (48, 44, 40)
# The line of action, deliberately not the ink colour: it is the one abstract
# stroke in the drawing and is meant to read apart from the anatomy. S4 had this
# hardcoded (s4_gesture.LOA_COLOR), which was the only colour in the croquis that
# did not come from this file. Set it to INK_COLOR for a single-colour drawing.
LOA_COLOR = (40, 40, 220)
TOAST_FRAMES = 60

# How many threads the render stage runs. Only read by the threaded loop, and
# only honoured for renderers that declare themselves stateless - the
# constructive renderer smooths across frames and has to stay on one thread.
# Workers claim different frames and drop their result if a later frame was
# already published, so extra workers buy throughput, never ordering.
#
# 1 is right on this machine (4 performance cores), including for the S4 engine.
# S4 alone scales 1.4x on two threads and 1.7x on three, but that disappears
# once the perception stage is running beside it: 1.2x on two, and three threads
# come out *worse* than two. Measured with tools/bench_threading.py and
# tools/smoke_threading.py --s4 --workers 1 2 3. Worth retrying on a machine with
# more performance cores.
RENDER_WORKERS = 1

# Which gesture-croquis implementation renders.
#   "s4"          ~21 ms  the real S4 abstraction, 3D mode (see S4_USE_3D)
#   "placeholder"  ~4 ms  geometric lines straight from the landmarks
# S4 is the default: it is the drawing the project is actually for, and the
# placeholder was only ever a stand-in, which the hand target still uses.
#
# Both numbers are a whole renderer.render() at 1280x720, re-measured after the
# vectorised Bezier fit landed in s4_gesture. **The 56 ms this comment used to
# claim is obsolete by a factor of three** - the line-of-action search was 39 ms
# of it and is now a few. S4 no longer has to be the slowest stage: perception
# (~22 ms with the hand cadence) is in the same range, so the threaded loop is
# no longer dominated by the drawing. Re-measure with tools/smoke_threading.py
# rather than trusting any of these.
GESTURE_CROQUIS_ENGINE = "s4"
# S4 in 3D mode: MediaPipe's metric pose_world placed at its true depth by
# gesture_croquis.realtime (a 3-parameter translation fit, not S2), then S3's
# static load on top. Buys the terms that read as zero in 2D mode - effort,
# support, the muscle-side bow on the rhythm lines - plus the depth-ordered line
# weights (near, and the front/behind accent where two strokes cross).
#
# Costs 7.8 ms a frame at 1280x720: 13.2 ms in 2D mode against 21.0 ms in 3D, of
# which 2.3 ms is the placement and S3 together and the rest is S4 itself having
# more terms to evaluate. False keeps the 2D keypoint path. A frame whose
# placement does not reproject onto the 2D landmarks falls back to 2D on its own.
S4_USE_3D = True
# Draw the segmentation-mask contour under the S4 strokes. Off by default;
# `--contour` turns it on. The placeholder path draws its own unconditionally
# either way, which is why a contour on screen with this off means S4 failed on
# that frame and degraded - it is a useful tell, not a distance effect.
# Costs 1.2 ms a frame at 1280x720 (20.8 -> 22.0 ms for the whole renderer),
# nearly all of it the full-canvas addWeighted that keeps the line faint.
# Not drawn for the hand target: the mask is the body's, at body scale, while the
# hand target zooms the hand to fill the canvas.
S4_CONTOUR = False
# S4 layers: A line of action, B rhythm/torso, C construction volumes. "C" is a
# mannequin hint and costs little, but it fights the loose look of a croquis.
S4_LAYERS = "AB"
# Subject height prior. Sets S4's stroke scale; it does not need to be exact.
BODY_HEIGHT_M = 1.70
