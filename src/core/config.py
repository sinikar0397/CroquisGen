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

# --- home and gallery -----------------------------------------------------
# The part of the camera's picture a fingertip can actually reach, as
# (x0, y0, x1, y1) fractions. It is mapped onto the whole screen, so the corners
# of the UI are reachable without the hand leaving the frame.
#
# Why it is not the whole picture: to point at the bottom of the screen you drop
# your hand, and by the time the fingertip is down there the rest of the hand
# has left the view - the detector loses it and the button cannot be pressed at
# all. The same happens reaching across the body to the far side. Measured by
# eye on one person at one distance, so it is a calibration, not a constant:
# if the cursor hits the edge too early, widen it.
#
# The cost is that hand jitter is magnified by the same factor (about 1.5x
# here). That is small against a button a few hundred pixels wide, but a much
# tighter box would start to feel twitchy.
POINTER_REACH = (0.15, 0.08, 0.85, 0.72)
# The logo, split out of the two-colour sheet and cropped: the warm pair, since
# the paper is cream and the slate/sky one fights it.
LOGO_MARK = PROJECT_ROOT / "assets" / "logo_mark.png"
LOGO_TEXT = PROJECT_ROOT / "assets" / "logo_text.png"
# Hover a home button this long to press it. Slow on purpose - all three
# choices change what the app is doing, and there is no undo for leaving.
HOME_DWELL_MS = 3000
# Shorter in the gallery. Twelve thumbnails at three seconds each is miserable
# to browse, and opening the wrong photo costs nothing.
GALLERY_DWELL_MS = 1200
GALLERY_COLS = 4
GALLERY_ROWS = 3

# --- tutorial -------------------------------------------------------------
# Korean text goes through PIL (app/ui/text.py); cv2.putText is ASCII only.
FONT_REGULAR = PROJECT_ROOT / "fonts" / "HancomMalangMalang-Regular.otf"
FONT_BOLD = PROJECT_ROOT / "fonts" / "HancomMalangMalang-Bold.otf"
# Black-on-white silhouettes. Dark pixels are the figure, everything else is
# masked - see app/tutorial.py for why they are thresholded rather than carrying
# an alpha channel.
TUTORIAL_DIR = PROJECT_ROOT / "assets" / "tutorial"
# How far everything outside the example pose is dimmed. 0 = black, 1 = nothing.
# Only the first step uses it, and only to say "stand about here" - dark enough
# to read the shape, light enough to still see the room you are standing in.
TUTORIAL_SCRIM = 0.40
# The silhouette fills its own frame edge to edge, so it is sat at this fraction
# of the frame height instead - otherwise the guide asks the user to stand with
# their head against the top of the picture.
TUTORIAL_POSE_HEIGHT = 0.85
# The hand shape on the gesture steps: height as a fraction of the frame, and
# where its centre sits as fractions of the CAMERA COLUMN - the right 30% of the
# window is the text panel, and anything placed under it is simply not there.
# High and to the right, which is roughly where a raised hand already is in a
# mirrored view, so the shape and the hand copying it end up in the same place.
TUTORIAL_HAND_HEIGHT = 0.46
TUTORIAL_HAND_CENTRE = (0.72, 0.30)
# Whole body in frame for this long finishes the first step.
TUTORIAL_BODY_MS = 1000
# How long the tick stays up before moving on.
TUTORIAL_DONE_MS = 900
# Holding a fist for the real QUIT_HOLD_MS to be told what a fist does is a long
# time to stand still for nothing, so the tutorial shortens it.
TUTORIAL_QUIT_HOLD_MS = 3000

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
# All of these are milliseconds of real elapsed time. PerceptionResult.timestamp_ms
# carries it; the counter MediaPipe needs is separate and runs fast.
#
# A label must survive this many *hand reads* before it counts. The hand only
# runs every HAND_EVERY_N_FRAMES frames and the result is reused in between, so
# the gesture layer skips the repeats (PerceptionResult.hand_is_new) - counting
# them cleared this threshold on its own and let one misread fire an event.
GESTURE_STABLE_READS = 2
# No second event for this long after one fires.
GESTURE_COOLDOWN_MS = 800

# Capture is a self-timer: hold the palm up this long to arm it, and the shot is
# taken CAPTURE_COUNTDOWN_MS later whether or not the hand is still there. Arming
# is what stops a palm that flashes past during a pose change from capturing; the
# countdown is the time to drop the hand and settle into the pose. Holding the
# palm through the countdown would only ever photograph someone holding a palm up.
CAPTURE_ARM_MS = 1000
CAPTURE_COUNTDOWN_MS = 2000

# A closed fist held this long quits. Long on purpose, and still the weakest
# gesture in the set: a fist is a shape a relaxed hand falls into, and this app
# exists for people to hold poses for a minute at a time. Most poses where the
# arm is not extended have a closed hand in them. If it fires during sessions,
# raise this or move GESTURE_QUIT to "ILoveYou", which nobody strikes by
# accident. The hold ring shows the whole 10 s, so it is at least visible coming.
QUIT_HOLD_MS = 10000

# "손가락 하나 세워서 1초 이상" from the plan: how long the raised index finger
# opens the radial menu.
MENU_HOLD_MS = 1000
# Once open the menu ignores the hand's label entirely - a tilted hand stops
# reading as Pointing_Up and used to close it mid-choice. Only the fingertip matters.
# Dwell this long inside a wedge to pick it.
MENU_DWELL_MS = 1000
# The menu closes on its own after this, or when the fingertip leaves
# MENU_OUTER_RADIUS, or when the hand is gone for HAND_LOST_GRACE_MS. There is no
# close wedge: one would sit next to the real choices and swallow a slow hand.
MENU_TIMEOUT_MS = 10000
# Ring the wedges occupy, as a fraction of frame height. Inside the inner radius
# the fingertip has not committed to a direction; outside the outer one the user
# has left the menu. Both the hit test and the drawing read these, so they cannot
# drift apart the way the old 0.12-of-height test and 150 px drawing had.
MENU_INNER_RADIUS = 0.10
MENU_OUTER_RADIUS = 0.26
# The hand detector runs at a third of the frame rate and drops out for a frame
# or two; closing the menu on the first missing hand made it flicker shut.
HAND_LOST_GRACE_MS = 500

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
