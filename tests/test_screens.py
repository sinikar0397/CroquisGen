"""Home, the gallery, and the navigation rule that connects them.

No camera and no models: a hand position is just a point.

    python -m pytest tests -q -k screens
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from app import loop as app_loop  # noqa: E402
from app.gallery import BACK, NEXT, PREV, Gallery  # noqa: E402
from app.home import DRAW, GALLERY, TUTORIAL, Home  # noqa: E402
from app.state import StateMachine  # noqa: E402
from app.tutorial import Tutorial  # noqa: E402
from app.ui import pointer  # noqa: E402
from app.ui.pointer import Button, Dwell  # noqa: E402
from core import config  # noqa: E402
from core.types import Screen  # noqa: E402

SIZE = (960, 540)


def press(screen, button, hold_ms, step=100):
    """Hold the pointer on a button until its dwell completes."""
    point = button.centre
    fired = None
    for ts in range(0, hold_ms + 2 * step, step):
        fired = fired or screen.update(point, SIZE, ts)
    return fired


# --- the pointer ----------------------------------------------------------

def test_a_button_fires_only_after_the_full_hold():
    dwell = Dwell()
    buttons = [Button("a", (10, 10, 100, 50))]
    assert dwell.update((50, 30), buttons, 0, 1000) is None
    assert dwell.update((50, 30), buttons, 999, 1000) is None
    assert dwell.update((50, 30), buttons, 1000, 1000) == "a"


def test_leaving_a_button_abandons_it():
    """There has to be a way out before it fires, or a dwell is a trap."""
    dwell = Dwell()
    buttons = [Button("a", (10, 10, 100, 50))]
    dwell.update((50, 30), buttons, 0, 1000)
    dwell.update(None, buttons, 500, 1000)            # hand gone
    assert dwell.update((50, 30), buttons, 900, 1000) is None, "the hold carried over"
    assert dwell.progress(900, 1000) == 0.0


def test_a_fired_button_does_not_repeat_while_held():
    dwell = Dwell()
    buttons = [Button("a", (10, 10, 100, 50))]
    fired = [dwell.update((50, 30), buttons, ts, 1000) for ts in range(0, 4000, 100)]
    assert fired.count("a") == 1


# --- home -----------------------------------------------------------------

@pytest.mark.parametrize("key", [TUTORIAL, DRAW, GALLERY])
def test_each_home_choice_can_be_pressed(key):
    home = Home()
    button = next(b for b in home.buttons(SIZE) if b.key == key)
    assert press(home, button, config.HOME_DWELL_MS) == key


# --- reaching the screen with a hand --------------------------------------

def test_the_reachable_box_is_stretched_over_the_whole_screen():
    """Found on a real camera: to point at the bottom of the picture you drop
    your hand, and by then the rest of it has left the view, so the detector
    loses the hand and nothing down there can be pressed. The usable part of
    the camera is mapped onto the whole screen instead."""
    x0, y0, x1, y1 = config.POINTER_REACH
    camera = (1280, 720)
    at = lambda fx, fy: pointer.to_screen((fx * camera[0], fy * camera[1]), camera, SIZE)

    assert at(x0, y0) == pytest.approx((0.0, 0.0))
    assert at(x1, y1) == pytest.approx((SIZE[0], SIZE[1]))
    assert at((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx((SIZE[0] / 2, SIZE[1] / 2))


def test_the_gallery_arrows_are_reachable_without_leaving_the_frame(gallery):
    """The complaint that prompted this: the page arrows sit near the bottom of
    the screen, and that is exactly where a hand stops being detectable."""
    camera = (1280, 720)
    x0, y0, x1, y1 = config.POINTER_REACH
    assert y1 < 1.0, "a reachable box that is the whole frame changes nothing"

    arrow = max(gallery.buttons(SIZE), key=lambda b: b.centre[1])
    # The camera position that lands on it, and where in the picture that is.
    cam_x = (x0 + arrow.centre[0] / SIZE[0] * (x1 - x0)) * camera[0]
    cam_y = (y0 + arrow.centre[1] / SIZE[1] * (y1 - y0)) * camera[1]
    assert cam_y / camera[1] <= y1, "the fingertip would be out of frame"
    assert arrow.contains(pointer.to_screen((cam_x, cam_y), camera, SIZE))


def test_pointing_past_the_box_clamps_to_the_edge():
    """Sticking at the edge beats the cursor stopping somewhere in the middle."""
    camera = (1280, 720)
    assert pointer.to_screen((0, 0), camera, SIZE) == (0.0, 0.0)
    assert pointer.to_screen((camera[0], camera[1]), camera, SIZE) == (SIZE[0], SIZE[1])


def test_home_buttons_do_not_overlap_and_stay_on_screen():
    buttons = Home().buttons(SIZE)
    assert len(buttons) == 3
    for button in buttons:
        x, y, w, h = button.rect
        assert 0 <= x and x + w <= SIZE[0]
        assert 0 <= y and y + h <= SIZE[1]
    tops = sorted(b.rect[1] for b in buttons)
    bottoms = sorted(b.rect[1] + b.rect[3] for b in buttons)
    assert all(bottoms[i] < tops[i + 1] for i in range(2)), "buttons overlap"


def test_home_draws_without_a_hand():
    """No hand is the normal state before the user raises one."""
    screen = Home().draw(SIZE, None, 0)
    assert screen.shape == (SIZE[1], SIZE[0], 3) and screen.dtype == np.uint8


def test_the_hover_is_visible_and_grows():
    home = Home()
    button = home.buttons(SIZE)[0]
    home.update(button.centre, SIZE, 0)
    plain = Home().draw(SIZE, None, 0)
    early = home.draw(SIZE, button.centre, config.HOME_DWELL_MS // 4)
    late = home.draw(SIZE, button.centre, int(config.HOME_DWELL_MS * 0.9))

    x, y, w, h = button.rect
    changed = lambda img: int((np.abs(img[y:y + h, x:x + w].astype(int)
                                      - plain[y:y + h, x:x + w].astype(int)).sum(2) > 20).sum())
    assert changed(early) > 0, "the hover is invisible"
    assert changed(late) > changed(early), "the fill does not grow with the dwell"


# --- gallery --------------------------------------------------------------

@pytest.fixture
def gallery(tmp_path):
    for i in range(14):                      # two pages at 3x4
        image = np.full((90, 120, 3), 10 * i + 40, np.uint8)
        cv2.imwrite(str(tmp_path / f"shot_{i:02d}.png"), image)
    made = Gallery(capture_dir=tmp_path)
    made.refresh()
    return made


def test_it_pages_through_the_captures(gallery):
    assert len(gallery.paths) == 14
    assert gallery.pages == 2 and gallery.page == 0

    nxt = next(b for b in gallery.buttons(SIZE) if b.key == NEXT)
    press(gallery, nxt, config.GALLERY_DWELL_MS)
    assert gallery.page == 1
    assert not any(b.key == NEXT for b in gallery.buttons(SIZE)), "past the last page"

    prv = next(b for b in gallery.buttons(SIZE) if b.key == PREV)
    press(gallery, prv, config.GALLERY_DWELL_MS)
    assert gallery.page == 0
    assert not any(b.key == PREV for b in gallery.buttons(SIZE)), "before the first page"


def test_a_thumbnail_opens_and_back_closes_it(gallery):
    cell = next(b for b in gallery.buttons(SIZE) if b.key.startswith("open:"))
    press(gallery, cell, config.GALLERY_DWELL_MS)
    assert gallery.opened == gallery.paths[0]
    # Only the back button is live while a photo fills the screen.
    assert [b.key for b in gallery.buttons(SIZE)] == [BACK]

    assert gallery.leave() is False, "closing the photo is not leaving the gallery"
    assert gallery.opened is None
    assert gallery.leave() is True, "a second back leaves the gallery"


def test_pressing_back_on_the_grid_asks_to_go_home(gallery):
    """The button was wired inverted and did nothing at all: leave() is True
    when there is nothing left to back out of, which is when the caller should
    take us home. Pressing it is the path that was never tested - leave() was
    only ever called directly."""
    back = next(b for b in gallery.buttons(SIZE) if b.key == BACK)
    assert press(gallery, back, config.GALLERY_DWELL_MS) == BACK


def test_pressing_back_on_an_open_photo_returns_to_the_grid(gallery):
    """And does not skip past it to home."""
    gallery.opened = gallery.paths[0]
    back = next(b for b in gallery.buttons(SIZE) if b.key == BACK)
    assert press(gallery, back, config.GALLERY_DWELL_MS) is None, "left the gallery"
    assert gallery.opened is None, "the photo is still open"


def test_the_whole_way_out_of_the_gallery(nav):
    """End to end through the loop's own wiring, which is where the inverted
    condition actually bit."""
    machine, tutorial, screens = nav
    gallery = screens.gallery
    machine.state.screen = Screen.GALLERY
    gallery.paths = [Path("one.png"), Path("two.png")]
    gallery.opened = gallery.paths[0]

    back = next(b for b in gallery.buttons(SIZE) if b.key == BACK)
    for ts in range(0, 2 * config.GALLERY_DWELL_MS, 100):
        screens.gallery.update(back.centre, SIZE, ts)
        if screens.gallery.opened is None:
            break
    assert machine.state.screen is Screen.GALLERY, "closing the photo left the gallery"

    gallery._dwell.reset()
    fired = None
    for ts in range(10_000, 10_000 + 2 * config.GALLERY_DWELL_MS, 100):
        fired = fired or gallery.update(back.centre, SIZE, ts)
    assert fired == BACK, "the home button still does nothing"


def test_the_last_page_offers_no_empty_cells(gallery):
    gallery.page = 1
    cells = [b for b in gallery.buttons(SIZE) if b.key.startswith("open:")]
    assert len(cells) == 14 - gallery.per_page


def test_an_empty_gallery_still_draws(tmp_path):
    empty = Gallery(capture_dir=tmp_path)
    empty.refresh()
    assert empty.paths == [] and empty.pages == 1
    screen = empty.draw(SIZE, None, 0)
    assert screen.shape == (SIZE[1], SIZE[0], 3)
    assert [b.key for b in empty.buttons(SIZE)] == [BACK], "nothing to open or page to"


def test_a_missing_capture_directory_is_not_an_error(tmp_path):
    gone = Gallery(capture_dir=tmp_path / "nope")
    gone.refresh()
    assert gone.paths == []


@pytest.mark.parametrize("opened", [False, True])
def test_gallery_draws_in_both_modes(gallery, opened):
    if opened:
        gallery.opened = gallery.paths[0]
    screen = gallery.draw(SIZE, (100, 100), 0)
    assert screen.shape == (SIZE[1], SIZE[0], 3) and screen.dtype == np.uint8


# --- navigation -----------------------------------------------------------

@pytest.fixture
def nav(tmp_path):
    return (StateMachine(), Tutorial(),
            app_loop.Screens(Home(), Gallery(capture_dir=tmp_path)))


def test_the_app_starts_at_home():
    assert StateMachine().state.screen is Screen.HOME


def test_leaving_home_is_leaving_the_app(nav):
    machine, tutorial, screens = nav
    assert screens.leave(machine, tutorial) is True


def test_leaving_anything_else_goes_home(nav):
    machine, tutorial, screens = nav
    for screen in (Screen.DRAWING, Screen.GALLERY):
        machine.state.screen = screen
        assert screens.leave(machine, tutorial) is False
        assert machine.state.screen is Screen.HOME


def test_leaving_an_open_photo_only_closes_the_photo(nav):
    """Two levels deep needs two backs, or the gallery is unusable."""
    machine, tutorial, screens = nav
    machine.state.screen = Screen.GALLERY
    screens.gallery.paths = [Path("whatever.png")]
    screens.gallery.opened = screens.gallery.paths[0]

    assert screens.leave(machine, tutorial) is False
    assert machine.state.screen is Screen.GALLERY, "left the gallery as well"
    assert screens.gallery.opened is None
    assert screens.leave(machine, tutorial) is False
    assert machine.state.screen is Screen.HOME


def test_leaving_the_tutorial_stays_in_the_app(nav):
    machine, tutorial, screens = nav
    machine.state.screen = Screen.DRAWING
    tutorial.open()
    assert screens.leave(machine, tutorial) is False
    assert not tutorial.active
    assert machine.state.screen is Screen.DRAWING, "the drawing screen is still up"
