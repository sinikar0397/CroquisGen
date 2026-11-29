"""The guided tutorial: stepping, what it intercepts, and the assets it needs.

No camera and no models - synthetic landmarks and a blank frame.

    python -m pytest tests -q -k tutorial
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.gestures import Event, GestureEvent  # noqa: E402
from app import tutorial as tutorial_mod  # noqa: E402
from app.tutorial import STEPS, Tutorial  # noqa: E402
from app.ui.text import width_of  # noqa: E402
from core import config  # noqa: E402
from core.types import PerceptionResult  # noqa: E402

from test_pipeline import make_pose  # noqa: E402  (same directory)

SIZE = (320, 240)


def result(ts=0, pose=None, visibility=None):
    return PerceptionResult(width=SIZE[0], height=SIZE[1], timestamp_ms=ts, pose=pose,
                            pose_visibility=visibility)


def whole_body(ts):
    return result(ts, make_pose(), np.ones(33, dtype=np.float32))


def advance(tutorial, kind, ts):
    """Fire the step's gesture, then wait out the confirmation tick."""
    tutorial.handle([GestureEvent(kind)], result(ts))
    tutorial.handle([], result(ts + config.TUTORIAL_DONE_MS))


# --- stepping -------------------------------------------------------------

def test_it_starts_closed_and_opens_at_the_first_step():
    tutorial = Tutorial()
    assert not tutorial.active
    tutorial.open()
    assert tutorial.active and tutorial.index == 0


def test_the_first_step_needs_the_whole_body_in_frame_for_a_moment():
    """One flickering frame of a detection must not count as standing there."""
    tutorial = Tutorial(active=True)
    tutorial.handle([], whole_body(0))
    assert tutorial.index == 0

    tutorial.handle([], result(500))  # nobody there: the hold restarts
    tutorial.handle([], whole_body(600))
    tutorial.handle([], whole_body(600 + config.TUTORIAL_BODY_MS - 1))
    assert tutorial.index == 0, "advanced before the body hold was up"

    tutorial.handle([], whole_body(600 + config.TUTORIAL_BODY_MS))
    tutorial.handle([], whole_body(600 + config.TUTORIAL_BODY_MS + config.TUTORIAL_DONE_MS))
    assert tutorial.index == 1


def test_a_partly_visible_body_does_not_pass_the_first_step():
    visibility = np.ones(33, dtype=np.float32)
    visibility[[27, 28]] = 0.0  # both ankles out of frame
    tutorial = Tutorial(active=True)
    for ts in range(0, 4 * config.TUTORIAL_BODY_MS, 200):
        tutorial.handle([], result(ts, make_pose(), visibility))
    assert tutorial.index == 0


def test_each_remaining_step_advances_on_its_own_gesture():
    tutorial = Tutorial(active=True)
    tutorial.index = 1
    ts = 0
    for expected in STEPS[1:]:
        assert tutorial.step is expected
        before = tutorial.index
        tutorial.handle([GestureEvent(Event.MENU_CANCELLED)], result(ts))
        assert tutorial.index == before, "an unrelated gesture must not advance"
        advance(tutorial, expected.done_on, ts)
        ts += 5000
    assert not tutorial.active, "finishing the last step closes the tutorial"


def test_the_tick_is_shown_before_moving_on():
    """A step that advanced the same instant would never confirm anything."""
    tutorial = Tutorial(active=True)
    tutorial.index = 1
    tutorial.handle([GestureEvent(STEPS[1].done_on)], result(0))
    assert tutorial.index == 1, "still on the step while the tick shows"
    tutorial.handle([], result(config.TUTORIAL_DONE_MS))
    assert tutorial.index == 2


# --- what reaches the app -------------------------------------------------

def test_capture_and_quit_are_swallowed():
    """Teaching how to quit must not quit, and teaching capture must not write."""
    tutorial = Tutorial(active=True)
    tutorial.index = 1
    passed = tutorial.handle([GestureEvent(Event.CAPTURE), GestureEvent(Event.QUIT)],
                             result(0))
    assert passed == []


def test_menu_events_reach_the_app():
    """The menu has to really open, or the user cannot be shown how to use it."""
    tutorial = Tutorial(active=True)
    tutorial.index = 2
    events = [GestureEvent(Event.MENU_OPENED, position=(1.0, 2.0)),
              GestureEvent(Event.STYLE_SELECTED)]
    assert [e.kind for e in tutorial.handle(events, result(0))] == \
        [Event.MENU_OPENED, Event.STYLE_SELECTED]


# --- keys -----------------------------------------------------------------

def test_space_skips_and_esc_leaves():
    tutorial = Tutorial(active=True)
    assert tutorial.key(ord(" ")) is True
    assert tutorial.index == 1
    assert tutorial.key(27) is True
    assert not tutorial.active


def test_keys_are_ignored_while_closed():
    """Otherwise esc would stop closing the app once the tutorial had been seen."""
    tutorial = Tutorial()
    assert tutorial.key(27) is False
    assert tutorial.key(ord(" ")) is False


def test_skipping_past_the_last_step_closes_it():
    tutorial = Tutorial(active=True)
    for _ in STEPS:
        tutorial.key(ord(" "))
    assert not tutorial.active


# --- assets and drawing ---------------------------------------------------

@pytest.mark.parametrize("step", STEPS, ids=[s.title for s in STEPS])
def test_every_step_has_the_art_it_names(step):
    for name in (step.pose, step.hand):
        if name is not None:
            assert (config.TUTORIAL_DIR / f"{name}.png").exists()


def test_only_the_standing_step_masks_the_camera():
    """After "stand here" the task is a hand shape, and a raised-arm silhouette
    left standing there is an instruction that is no longer true."""
    assert STEPS[0].pose is not None and STEPS[0].hand is None
    for step in STEPS[1:]:
        assert step.pose is None, f"{step.title} still masks the camera"
        assert step.hand is not None, f"{step.title} shows nothing to copy"


def _mask_of(index):
    """The keep-map a step actually draws with, placement and all."""
    tutorial = Tutorial(active=True)
    tutorial.index = index
    tutorial._frame = SIZE
    return tutorial._mask(*tutorial._guide(*SIZE))


@pytest.mark.parametrize("index", range(len(STEPS)))
def test_every_step_cuts_a_usable_hole(index):
    """Both kinds of guide are a hole in the same scrim; only placement differs."""
    mask = _mask_of(index)
    assert mask is not None
    assert mask.shape == (SIZE[1], SIZE[0])
    assert mask.min() >= 0.0 and mask.max() > 0.99, "the shape must be fully clear"
    covered = (mask > 0.5).mean()
    assert 0.01 < covered < 0.40, f"covers {covered:.0%} of the frame"
    # Inside the frame rather than against its edges, which is the whole reason
    # the art is cropped and placed: the source PNGs run edge to edge.
    rows = np.nonzero((mask > 0.5).any(axis=1))[0]
    assert rows.min() > 0, "the shape reaches the top of the frame"


def test_the_hand_guide_clears_the_text_panel():
    """Placed by fractions of the camera column, because the right 30% is panel
    and a guide under it is simply not there."""
    panel_left = SIZE[0] * (1 - tutorial_mod._PANEL)
    for index in range(1, len(STEPS)):
        cols = np.nonzero((_mask_of(index) > 0.5).any(axis=0))[0]
        assert cols.max() < panel_left, \
            f"step {index + 1} puts its hand {cols.max() - panel_left:.0f} px under the panel"


@pytest.mark.parametrize("step", STEPS, ids=[s.title for s in STEPS])
def test_no_line_overruns_the_panel(step):
    """Korean is hand-wrapped here, and OpenCV clips without complaining - the
    first draft lost the end of three lines off the right edge."""
    width, height = 1280, 720
    panel = width - int(width * (1 - tutorial_mod._PANEL))
    margin = int(height * 0.039)
    room = panel - 2 * margin
    sizes = [(step.title, int(height * 0.044), True)]
    sizes += [(line, max(16, int(height * 0.040)), False) for line in step.body]
    for line, size, bold in sizes:
        if line:
            assert width_of(line, size, bold) <= room, f"{line!r} overruns by " \
                f"{width_of(line, size, bold) - room} px"


@pytest.mark.parametrize("index", range(len(STEPS)))
def test_the_panel_holds_everything_it_draws(index):
    """The long steps ran their last line into the keyboard hints, and then off
    the bottom of the panel. Nothing may touch the floor of the column."""
    tutorial = Tutorial(active=True)
    wide, tall = 384, 720
    panel = tutorial._panel(index, wide, tall)
    floor = panel[tall - 6:]
    assert (floor == np.array(tutorial_mod._PANEL_BG, np.uint8)).all(), \
        "something is drawn against the bottom edge, so it is probably cut off"


def test_a_missing_asset_does_not_raise():
    """Art is the one part of this that arrives separately."""
    tutorial = Tutorial(active=True)
    tutorial._frame = SIZE
    assert tutorial._mask("no_such_pose", 100, (50, 50)) is None
    assert tutorial._gain("no_such_pose", 100, (50, 50)) is None
    assert tutorial._gain(None, 0, (0, 0)) is None


@pytest.mark.parametrize("index", range(len(STEPS)))
def test_every_step_draws(index):
    tutorial = Tutorial(active=True)
    tutorial.index = index
    frame = np.full((SIZE[1], SIZE[0], 3), 160, dtype=np.uint8)
    screen = tutorial.draw(frame, whole_body(0))
    assert screen.shape == frame.shape and screen.dtype == np.uint8
    assert not np.array_equal(screen, frame), "nothing was drawn"


@pytest.mark.parametrize("index", range(len(STEPS)))
def test_the_scrim_dims_outside_the_shape_and_not_inside(index):
    tutorial = Tutorial(active=True)
    tutorial.index = index
    frame = np.full((SIZE[1], SIZE[0], 3), 200, dtype=np.uint8)
    screen = tutorial.draw(frame, whole_body(0))
    mask = _mask_of(index)

    inside = screen[..., 0][mask > 0.99]
    # Left edge only: the panel on the right is opaque by design.
    outside = screen[..., 0][:, :40][mask[:, :40] < 0.01]
    assert inside.mean() > 190, "the shape should show the camera untouched"
    assert outside.mean() < 0.6 * 200, "outside the shape should be dimmed"
