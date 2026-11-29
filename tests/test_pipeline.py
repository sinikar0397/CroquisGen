"""Tests that run without a camera or a model download.

Everything here feeds synthetic landmarks straight into the pure parts of the
pipeline. Anything that needs MediaPipe belongs in a script, not a test.

    python -m pytest tests -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.gestures import (  # noqa: E402
    GESTURE_CAPTURE,
    GESTURE_POINT,
    GESTURE_QUIT,
    Event,
    GestureEvent,
    GestureInterpreter,
    MENU_SECTORS,
    SECTOR_SPAN,
    SECTOR_START,
    sector_at,
)
from app.ui.radial_menu import draw_menu  # noqa: E402
from app.hand_roi import crop_with_padding, hand_roi_from_pose  # noqa: E402
from core import config  # noqa: E402
from render import base  # noqa: E402
from render.base import blank_paper  # noqa: E402
from render.registry import get_renderer  # noqa: E402
from app.state import StateMachine  # noqa: E402
from core.landmarks import INDEX_TIP, L_ELBOW, L_WRIST  # noqa: E402
from core.types import PerceptionResult, Style, Target  # noqa: E402

SIZE = (320, 240)


def make_pose() -> np.ndarray:
    """A roughly upright figure, normalised.

    Every landmark the renderers read is filled in. Leaving one at the 0.5
    default puts it in the middle of the chest, which looks like a plausible
    coordinate but silently changes what the renderer draws - the constructive
    renderer reads ears, heels and foot tips as well as the main joints.
    """
    pose = np.full((33, 3), 0.5, dtype=np.float32)
    pose[0] = (0.50, 0.15, 0.0)    # nose
    pose[2] = (0.48, 0.14, 0.0)    # left eye
    pose[5] = (0.52, 0.14, 0.0)
    pose[7] = (0.46, 0.15, 0.0)    # left ear
    pose[8] = (0.54, 0.15, 0.0)
    pose[11] = (0.42, 0.30, 0.0)   # left shoulder
    pose[12] = (0.58, 0.30, 0.0)
    pose[13] = (0.38, 0.45, 0.0)   # left elbow
    pose[14] = (0.62, 0.45, 0.0)
    pose[15] = (0.35, 0.58, 0.0)   # left wrist
    pose[16] = (0.65, 0.58, 0.0)
    pose[17] = (0.34, 0.61, 0.0)   # left pinky (pose model's hand extremity)
    pose[18] = (0.66, 0.61, 0.0)
    pose[19] = (0.35, 0.62, 0.0)   # left index
    pose[20] = (0.65, 0.62, 0.0)
    pose[23] = (0.45, 0.58, 0.0)   # left hip
    pose[24] = (0.55, 0.58, 0.0)
    pose[25] = (0.44, 0.75, 0.0)   # left knee
    pose[26] = (0.56, 0.75, 0.0)
    pose[27] = (0.43, 0.92, 0.0)   # left ankle
    pose[28] = (0.57, 0.92, 0.0)
    pose[29] = (0.43, 0.95, 0.0)   # left heel
    pose[30] = (0.57, 0.95, 0.0)
    pose[31] = (0.45, 0.97, 0.0)   # left foot index
    pose[32] = (0.55, 0.97, 0.0)
    return pose


def make_hand(tip: tuple[float, float] = (0.5, 0.3)) -> np.ndarray:
    hand = np.linspace(0.4, 0.6, 21 * 3).reshape(21, 3).astype(np.float32)
    hand[INDEX_TIP] = (tip[0], tip[1], 0.0)
    return hand


def make_result(**kwargs) -> PerceptionResult:
    base = dict(width=SIZE[0], height=SIZE[1], timestamp_ms=0)
    base.update(kwargs)
    return PerceptionResult(**base)


# --- paper ----------------------------------------------------------------

def test_flat_paper_is_exactly_the_configured_colour(monkeypatch):
    monkeypatch.setattr(config, "PAPER_GRAIN", 0)
    paper = blank_paper(SIZE)
    assert paper.shape == (SIZE[1], SIZE[0], 3)
    assert (paper == np.array(config.PAPER_COLOR, dtype=np.uint8)).all()


def test_grain_still_looks_like_the_configured_paper(monkeypatch):
    monkeypatch.setattr(config, "PAPER_GRAIN", 6)
    paper = blank_paper(SIZE)
    assert paper.shape == (SIZE[1], SIZE[0], 3)
    # Right colour on average, and the grain shades the paper rather than tinting
    # it, so each channel carries the same deviation.
    assert np.abs(paper.mean(axis=(0, 1)) - np.array(config.PAPER_COLOR)).max() < 2.0
    per_channel = paper.reshape(-1, 3).std(axis=0)
    assert np.abs(per_channel - config.PAPER_GRAIN).max() < 2.0, per_channel


def test_a_sheet_is_held_then_re_laid(monkeypatch):
    """Re-laying every frame boils; holding it is what reads as paper."""
    monkeypatch.setattr(config, "PAPER_GRAIN", 6)
    monkeypatch.setattr(config, "PAPER_GRAIN_HOLD", 3)
    monkeypatch.setattr(base, "_held", 0)
    sheets = [blank_paper(SIZE) for _ in range(7)]
    assert np.array_equal(sheets[0], sheets[1]) and np.array_equal(sheets[1], sheets[2])
    assert not np.array_equal(sheets[2], sheets[3]), "the sheet was never re-laid"


def test_grain_follows_the_configured_colour(monkeypatch):
    """Editing PAPER_COLOR must not be defeated by a cached sheet of the old one."""
    monkeypatch.setattr(config, "PAPER_GRAIN", 6)
    monkeypatch.setattr(config, "PAPER_COLOR", (10, 120, 230))
    assert np.abs(blank_paper(SIZE).mean(axis=(0, 1))
                  - np.array(config.PAPER_COLOR)).max() < 2.0


# --- renderers ------------------------------------------------------------

@pytest.mark.parametrize("style", list(Style))
def test_renders_body_at_requested_size(style):
    result = make_result(pose=make_pose(), pose_visibility=np.ones(33, dtype=np.float32))
    image = get_renderer(style).render(result, Target.FULL_BODY, SIZE)
    assert image.shape == (SIZE[1], SIZE[0], 3)
    assert image.dtype == np.uint8
    # Something was actually drawn, i.e. the canvas is not uniform paper.
    assert image.std() > 1.0


@pytest.mark.parametrize("style", list(Style))
def test_renders_hand(style):
    result = make_result(hand=make_hand())
    image = get_renderer(style).render(result, Target.HAND, SIZE)
    assert image.shape == (SIZE[1], SIZE[0], 3)
    assert image.std() > 1.0


@pytest.mark.parametrize("style", list(Style))
def test_blank_input_does_not_raise(style):
    """No person in frame is normal, not an error."""
    image = get_renderer(style).render(make_result(), Target.FULL_BODY, SIZE)
    assert image.shape == (SIZE[1], SIZE[0], 3)


@pytest.mark.parametrize("style", list(Style))
def test_low_visibility_limbs_are_skipped(style):
    """A limb the model is unsure about should not be drawn."""
    visibility = np.ones(33, dtype=np.float32)
    confident = get_renderer(style).render(
        make_result(pose=make_pose(), pose_visibility=visibility), Target.FULL_BODY, SIZE
    )
    visibility[[L_ELBOW, L_WRIST]] = 0.1
    partial = get_renderer(style).render(
        make_result(pose=make_pose(), pose_visibility=visibility), Target.FULL_BODY, SIZE
    )
    assert not np.array_equal(confident, partial)


# --- hand ROI -------------------------------------------------------------

def test_hand_roi_sits_beyond_the_wrist():
    result = make_result(pose=make_pose(), pose_visibility=np.ones(33, dtype=np.float32))
    box = hand_roi_from_pose(result, prefer="Left")
    assert box is not None
    x, y, w, h = box
    assert w == h and w > 0
    points = result.pose_px()
    centre = (x + w / 2, y + h / 2)
    # The ROI centre must be further from the elbow than the wrist is.
    assert np.linalg.norm(np.array(centre) - points[L_ELBOW]) > np.linalg.norm(
        points[L_WRIST] - points[L_ELBOW]
    )


def test_hand_roi_returns_none_without_pose():
    assert hand_roi_from_pose(make_result()) is None


def test_crop_keeps_requested_shape_off_frame():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    crop = crop_with_padding(frame, (-40, -30, 100, 100))
    assert crop.shape[:2] == (100, 100)


# --- gestures -------------------------------------------------------------

def feed(interpreter, ts, **kwargs):
    """One real hand read. hand_is_new is what the interpreter counts."""
    kwargs.setdefault("hand_is_new", True)
    return interpreter.update(make_result(timestamp_ms=ts, **kwargs))


MENU_AT = (0.5, 0.5)


def open_menu(interpreter):
    """Hold the index finger past MENU_HOLD_MS, leaving the menu open."""
    for ts in (0, 100, 1500):
        feed(interpreter, ts, hand=make_hand(MENU_AT), gesture=GESTURE_POINT)
    assert interpreter.menu_open
    return interpreter


def tip_at(dx, dy):
    """Fingertip dx, dy pixels from the menu anchor, as a normalised landmark.

    The wedges live between MENU_INNER_RADIUS and MENU_OUTER_RADIUS of the frame
    *height*, so offsets have to be written in pixels to land in the ring at all.
    """
    return (MENU_AT[0] + dx / SIZE[0], MENU_AT[1] + dy / SIZE[1])


def test_a_reused_hand_read_is_not_counted_again():
    """The bug behind capture firing during pose changes: the hand runs every
    third frame and the result is reused, so one misread was counted three times
    and cleared GESTURE_STABLE_READS on its own."""
    interpreter = GestureInterpreter()
    kinds = []
    for i in range(240):  # 8 s at 33 ms: room for arm + countdown + cooldown
        result = make_result(timestamp_ms=i * 33, hand=make_hand(),
                             gesture=GESTURE_CAPTURE, hand_is_new=(i % 3 == 0))
        kinds += [e.kind for e in interpreter.update(result)]
    # Once per palm, not once per cooldown: a hand resting in view that happens
    # to read as an open palm is the "capture fires constantly" complaint.
    assert kinds.count(Event.CAPTURE) == 1, "a held palm must not capture repeatedly"

    stale_only = GestureInterpreter()
    for i in range(240):
        stale_only.update(make_result(timestamp_ms=i * 33, hand=make_hand(),
                                      gesture=GESTURE_CAPTURE, hand_is_new=False))
    assert stale_only.capture_countdown(make_result(timestamp_ms=9999)) is None


def test_capture_arms_then_counts_down():
    """Palm held CAPTURE_ARM_MS arms it; the shot follows CAPTURE_COUNTDOWN_MS
    later whether or not the hand is still up, so the user can take a pose."""
    interpreter = GestureInterpreter()
    assert [e.kind for e in feed(interpreter, 0, hand=make_hand(),
                                 gesture=GESTURE_CAPTURE)] == []
    armed = feed(interpreter, config.CAPTURE_ARM_MS, hand=make_hand(), gesture=GESTURE_CAPTURE)
    assert [e.kind for e in armed] == [Event.CAPTURE_ARMED], "arming is not the capture"
    assert interpreter.capture_countdown(make_result(timestamp_ms=config.CAPTURE_ARM_MS)) is not None

    # Hand gone, pose being struck. The countdown still runs out.
    half = config.CAPTURE_ARM_MS + config.CAPTURE_COUNTDOWN_MS // 2
    assert [e.kind for e in feed(interpreter, half)] == []
    late = config.CAPTURE_ARM_MS + config.CAPTURE_COUNTDOWN_MS
    assert [e.kind for e in feed(interpreter, late)] == [Event.CAPTURE]


def test_a_palm_that_flashes_past_does_not_arm():
    """A pose change that briefly looks like an open palm must not capture."""
    interpreter = GestureInterpreter()
    kinds = []
    for ts, label in ((0, GESTURE_CAPTURE), (100, GESTURE_CAPTURE), (200, None),
                      (300, GESTURE_CAPTURE), (400, None)):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(), gesture=label)]
    for ts in range(500, 5000, 100):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(), gesture=None)]
    assert kinds == []


def test_menu_needs_a_sustained_hold():
    interpreter = GestureInterpreter()
    early = feed(interpreter, 100, hand=make_hand(), gesture=GESTURE_POINT)
    feed(interpreter, 400, hand=make_hand(), gesture=GESTURE_POINT)
    late = feed(interpreter, 1500, hand=make_hand(), gesture=GESTURE_POINT)
    assert [e.kind for e in early] == []
    assert [e.kind for e in late] == [Event.MENU_OPENED]


def test_an_open_menu_survives_the_hand_losing_its_label():
    """The tilted-hand bug: Pointing_Up stops matching and the menu vanished."""
    interpreter = open_menu(GestureInterpreter())
    events = feed(interpreter, 1600, hand=make_hand(tip_at(0, 0)), gesture=None)
    assert [e.kind for e in events] == []
    assert interpreter.menu_open


def test_dwelling_in_a_wedge_selects_its_style_and_target():
    interpreter = open_menu(GestureInterpreter())
    up_left = make_hand(tip_at(-30, -30))  # the GESTURE / BODY wedge
    assert [e.kind for e in feed(interpreter, 1600, hand=up_left,
                                 gesture=GESTURE_POINT)] == []
    hover, progress = interpreter.menu_hover(make_result(timestamp_ms=1600))
    assert hover == 0 and progress == 0.0

    half = 1600 + config.MENU_DWELL_MS // 2
    feed(interpreter, half, hand=up_left, gesture=GESTURE_POINT)
    assert 0.3 < interpreter.menu_hover(make_result(timestamp_ms=half))[1] < 0.7

    done = 1600 + config.MENU_DWELL_MS
    events = feed(interpreter, done, hand=up_left, gesture=GESTURE_POINT)
    assert [e.kind for e in events] == [Event.STYLE_SELECTED]
    assert events[0].style is Style.GESTURE_CROQUIS
    assert events[0].target is Target.FULL_BODY
    assert not interpreter.menu_open


def test_passing_through_a_wedge_does_not_select_it():
    """Dwell is the point: crossing a wedge on the way to another is not a choice."""
    interpreter = open_menu(GestureInterpreter())
    kinds = []
    for ts, (dx, dy) in ((1600, (-30, -30)), (1900, (30, -30)), (2200, (30, 30))):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(tip_at(dx, dy)),
                                       gesture=GESTURE_POINT)]
    assert kinds == []
    assert interpreter.menu_open


def test_leaving_the_ring_closes_the_menu():
    interpreter = open_menu(GestureInterpreter())
    out = int(config.MENU_OUTER_RADIUS * SIZE[1]) + 10
    events = feed(interpreter, 1600, hand=make_hand(tip_at(0, out)), gesture=GESTURE_POINT)
    assert [e.kind for e in events] == [Event.MENU_CANCELLED]


def test_the_dead_zone_is_not_a_choice():
    """Resting at the anchor must not dwell into whichever wedge rounding picks."""
    interpreter = open_menu(GestureInterpreter())
    kinds = []
    for ts in range(1600, 1600 + 3 * config.MENU_DWELL_MS, 200):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(tip_at(2, 2)),
                                       gesture=GESTURE_POINT)]
    assert kinds == []
    assert interpreter.menu_hover(make_result(timestamp_ms=9999)) == (None, 0.0)


def test_the_menu_times_out():
    interpreter = open_menu(GestureInterpreter())
    events = feed(interpreter, 1500 + config.MENU_TIMEOUT_MS,
                  hand=make_hand(tip_at(0, 0)), gesture=GESTURE_POINT)
    assert [e.kind for e in events] == [Event.MENU_CANCELLED]


def test_losing_the_hand_cancels_the_menu_after_a_grace_period():
    """One dropped frame must not shut the menu; the hand runs at a third rate."""
    interpreter = open_menu(GestureInterpreter())
    assert [e.kind for e in feed(interpreter, 1600)] == []
    assert interpreter.menu_open
    late = 1600 + config.HAND_LOST_GRACE_MS
    assert [e.kind for e in feed(interpreter, late)] == [Event.MENU_CANCELLED]


def test_a_still_raised_finger_does_not_reopen_the_menu():
    """After choosing, the finger is usually still up. Reopening on the spot
    would make every choice bounce straight back into the menu."""
    interpreter = open_menu(GestureInterpreter())
    up_left = make_hand(tip_at(-30, -30))
    feed(interpreter, 1600, hand=up_left, gesture=GESTURE_POINT)
    feed(interpreter, 1600 + config.MENU_DWELL_MS, hand=up_left, gesture=GESTURE_POINT)
    assert not interpreter.menu_open

    kinds = []
    for ts in range(4000, 12000, 200):  # finger never lowered
        kinds += [e.kind for e in feed(interpreter, ts, hand=up_left, gesture=GESTURE_POINT)]
    assert kinds == []

    # Lowering it and raising it again is a new pose, and does reopen.
    feed(interpreter, 12200, hand=up_left, gesture=None)
    for ts in (12400, 12600, 13800):
        kinds += [e.kind for e in feed(interpreter, ts, hand=up_left, gesture=GESTURE_POINT)]
    assert kinds == [Event.MENU_OPENED]


def test_a_running_self_timer_can_be_dropped():
    """The tutorial finishes its capture step at arming, and has to be able to
    stop the countdown owning the hand for the two seconds after that."""
    interpreter = GestureInterpreter()
    feed(interpreter, 0, hand=make_hand(), gesture=GESTURE_CAPTURE)
    feed(interpreter, config.CAPTURE_ARM_MS, hand=make_hand(), gesture=GESTURE_CAPTURE)
    assert interpreter.capture_countdown(make_result(timestamp_ms=1200)) is not None

    interpreter.cancel_pending()
    assert interpreter.capture_countdown(make_result(timestamp_ms=1200)) is None
    late = config.CAPTURE_ARM_MS + config.CAPTURE_COUNTDOWN_MS + 500
    assert [e.kind for e in feed(interpreter, late)] == [], "the shot still went off"


def test_the_fist_hold_can_be_shortened():
    """The tutorial asks for a shorter one than the real thing."""
    interpreter = GestureInterpreter()
    interpreter.quit_hold_ms = 3000
    kinds = []
    for ts in range(0, 3000, 500):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(),
                                       gesture=GESTURE_QUIT)]
    assert kinds == []
    assert [e.kind for e in feed(interpreter, 3000, hand=make_hand(),
                                 gesture=GESTURE_QUIT)] == [Event.QUIT]


def test_a_held_fist_quits():
    interpreter = GestureInterpreter()
    kinds = []
    for ts in range(0, config.QUIT_HOLD_MS, 500):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(),
                                       gesture=GESTURE_QUIT)]
    assert kinds == [], "nothing should fire before the hold is up"
    assert 0.9 < interpreter.hold_progress(
        make_result(timestamp_ms=config.QUIT_HOLD_MS - 500)) < 1.0
    quit_now = feed(interpreter, config.QUIT_HOLD_MS, hand=make_hand(), gesture=GESTURE_QUIT)
    assert [e.kind for e in quit_now] == [Event.QUIT]


def test_a_fist_that_lets_go_restarts_the_hold():
    """A fist is a shape a hand falls into; only an unbroken hold should count."""
    interpreter = GestureInterpreter()
    kinds = []
    for ts in range(0, config.QUIT_HOLD_MS, 1000):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(),
                                       gesture=GESTURE_QUIT)]
        kinds += [e.kind for e in feed(interpreter, ts + 100, hand=make_hand(),
                                       gesture=None)]  # pose changes, fist opens
    assert kinds == []


def test_an_open_menu_swallows_the_quit_gesture():
    """Whatever the hand reads as, the open menu owns it until it closes."""
    interpreter = open_menu(GestureInterpreter())
    kinds = []
    for ts in range(1600, 1600 + config.QUIT_HOLD_MS, 500):
        kinds += [e.kind for e in feed(interpreter, ts, hand=make_hand(tip_at(0, 0)),
                                       gesture=GESTURE_QUIT)]
    assert Event.QUIT not in kinds


def test_quitting_is_not_the_state_machine_s_business():
    """What the fist means depends on which screen you are on, so the loop
    decides (app.loop.Screens.leave) rather than the state machine."""
    machine = StateMachine()
    machine.apply([GestureEvent(Event.QUIT)], None)
    assert machine.state.quit_requested is False


def test_the_wedges_cover_every_view():
    """Four drawing views plus the plain camera, and nothing listed twice."""
    drawing = {(s.style, s.target) for s in MENU_SECTORS if not s.camera}
    assert drawing == {(style, target) for style in Style for target in Target}
    assert sum(s.camera for s in MENU_SECTORS) == 1
    assert len(MENU_SECTORS) == len(drawing) + 1


def _at(degrees, radius=100):
    """Offset from the menu centre at a screen angle, OpenCV's convention."""
    return (radius * math.cos(math.radians(degrees)),
            radius * math.sin(math.radians(degrees)))


@pytest.mark.parametrize("index", range(len(MENU_SECTORS)))
def test_each_wedge_is_hit_at_its_own_centre(index):
    """The hit test and the drawing share SECTOR_START and SECTOR_SPAN, so
    aiming at the middle of a wedge has to land on that wedge."""
    middle = SECTOR_START + index * SECTOR_SPAN + SECTOR_SPAN / 2
    assert sector_at(*_at(middle)) == index


def test_the_camera_wedge_is_straight_down():
    """Away from the four drawing views, and where a hand naturally drops."""
    assert MENU_SECTORS[sector_at(*_at(90))].camera


def test_a_fingertip_on_a_boundary_keeps_the_wedge_it_had():
    """Jitter on a boundary would otherwise flip between two wedges and restart
    the dwell every frame."""
    edge = SECTOR_START + SECTOR_SPAN            # between wedge 0 and wedge 1
    assert sector_at(*_at(edge - 2), current=0) == 0
    assert sector_at(*_at(edge + 2), current=1) == 1
    # Clear of the boundary, the fingertip really has moved.
    assert sector_at(*_at(edge + SECTOR_SPAN / 2), current=0) == 1


# --- menu drawing ---------------------------------------------------------

_ANCHOR = (SIZE[0] / 2, SIZE[1] / 2)


def _menu_shot(hover, progress):
    frame = np.full((SIZE[1], SIZE[0], 3), 120, dtype=np.uint8)
    draw_menu(frame, _ANCHOR, (Style.GESTURE_CROQUIS, Target.FULL_BODY, False),
              hover=hover, progress=progress)
    return frame.astype(int)


def _filled(hover, progress):
    """Pixels the dwell fill painted, against the same menu at 0 %.

    A diff rather than a colour match: the fill is alpha-blended onto whatever is
    behind it, so it never equals the constant it was drawn with. Everything else
    - wedges, halo, labels - is identical in both shots and cancels.
    """
    diff = np.abs(_menu_shot(hover, progress) - _menu_shot(hover, 0.0)).sum(2)
    ys, xs = np.nonzero(diff > 25)
    return xs, ys, np.hypot(xs - _ANCHOR[0], ys - _ANCHOR[1])


def test_the_dwell_fill_grows_outward_from_the_inner_edge():
    """What "방사방향으로 채워진다" has to mean on screen, measured not eyeballed."""
    inner = config.MENU_INNER_RADIUS * SIZE[1]
    outer = config.MENU_OUTER_RADIUS * SIZE[1]
    band = outer - inner

    assert len(_filled(0, 0.0)[0]) == 0, "nothing should be filled yet"

    _, _, quarter = _filled(0, 0.25)
    _, _, most = _filled(0, 0.9)
    for radii in (quarter, most):
        assert len(radii) > 0
        # Near the inner edge rather than exactly on it: the halo's inner rim is
        # drawn over the first few pixels of the fill, in both shots, so the diff
        # cannot see them.
        assert radii.min() < inner + 0.2 * band, "the fill must start from the inside"
    assert quarter.max() < inner + 0.5 * band, "a quarter of the dwell filled over half"
    assert quarter.max() < most.max(), "more dwell must reach further out"
    assert most.max() <= outer + 2, "the fill must stop at the outer edge"


@pytest.mark.parametrize("index", range(len(MENU_SECTORS)))
def test_only_the_hovered_wedge_fills(index):
    """The others stay untouched while one of them counts down. Checked by
    angle rather than by quadrant, so it still holds if the layout changes."""
    xs, ys, _ = _filled(hover=index, progress=1.0)
    assert len(xs) > 0
    angles = np.degrees(np.arctan2(ys - _ANCHOR[1], xs - _ANCHOR[0]))
    into = (angles - (SECTOR_START + index * SECTOR_SPAN)) % 360
    assert into.max() <= SECTOR_SPAN + 1, \
        f"fill reached {into.max():.0f} degrees into a {SECTOR_SPAN} degree wedge"


# --- state ----------------------------------------------------------------

def test_capture_writes_a_file_and_raises_a_toast(tmp_path):
    machine = StateMachine(capture_dir=tmp_path)
    croquis = np.zeros((120, 160, 3), dtype=np.uint8)
    written = machine.capture(croquis)
    assert written is not None and written.exists()
    assert machine.state.toast_frames > 0
    assert machine.state.toast_thumbnail is not None


def test_toast_expires():
    machine = StateMachine()
    machine.state.toast_frames = 2
    machine.tick()
    machine.tick()
    assert machine.state.toast_frames == 0
    assert machine.state.toast_thumbnail is None


def test_target_toggles():
    machine = StateMachine()
    assert machine.state.target is Target.FULL_BODY
    machine.toggle_target()
    assert machine.state.target is Target.HAND
    machine.toggle_target()
    assert machine.state.target is Target.FULL_BODY
