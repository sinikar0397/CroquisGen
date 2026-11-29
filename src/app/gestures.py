"""Hand gestures -> application events.

MediaPipe's built-in classifier covers both gestures the app needs (Open_Palm =
capture, Pointing_Up = open the menu) with no training, so the work here is
temporal, not classification: when does a label count, how long must it be held,
and what happens while it is held.

Three things here exist because the first version misbehaved in front of a
camera.

**Repeated hand reads are skipped.** The hand runs every HAND_EVERY_N_FRAMES
frames and the result is reused in between. Counting the repeats meant a label
reached GESTURE_STABLE_READS without ever being seen twice, so a single
misclassification fired an event - which is why capture went off during pose
changes. PerceptionResult.hand_is_new marks the real reads.

**Capture is a self-timer.** The palm arms it, and the shot follows
CAPTURE_COUNTDOWN_MS later with the hand out of the way.

**The open menu ignores the hand's label.** A tilted hand stops reading as
Pointing_Up, and the menu used to vanish mid-choice. Once it is open only the
fingertip's position matters, and selection is a dwell rather than a flick -
flicking out of the ring was indistinguishable from leaving the menu.

The finger snap is gone. It was the one gesture with no pre-trained category, it
spans one or two frames at 30 fps, and motion blur wrecks exactly the landmarks
needed to see it. The full-body/hand switch it drove is now a pair of menu
wedges, so there is nothing left to detect: any replacement would have had to be
a held pose anyway, and a held pose is what the menu already is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto

from core import config
from core.landmarks import INDEX_TIP
from core.types import PerceptionResult, Style, Target

# MediaPipe GestureRecognizer category names this app reacts to.
GESTURE_CAPTURE = "Open_Palm"
GESTURE_POINT = "Pointing_Up"
GESTURE_QUIT = "Closed_Fist"

@dataclass(frozen=True)
class Sector:
    """One wedge of the menu. A style of None is the plain camera view, which
    has no renderer and therefore no target - see app/loop.py._compose."""

    labels: tuple[str, str]
    style: Style | None = None
    target: Target | None = None

    @property
    def camera(self) -> bool:
        return self.style is None


# The wedges, clockwise from the upper left. The four drawing views keep
# left = whole body and right = hand, and the camera sits on its own at the
# bottom, away from them:
#
#          GESTURE        GESTURE
#            BODY          HAND
#       ANATOMY                ANATOMY
#         BODY                  HAND
#                 CAMERA
#
# This used to be four 90-degree wedges on the diagonals, which read as a clean
# 2x2 grid of style against target. Putting the camera in the menu costs that:
# five wedges cannot be a 2x2. The column meaning is what survived, because it
# is the half of the grid that is hard to guess.
#
# Adding a view means three edits: Style in core/types.py, the dict in
# render/registry.py, and this table. The drawing and the hit test both read it,
# so they cannot disagree about how many wedges there are or where they start.
MENU_SECTORS: tuple[Sector, ...] = (
    Sector(("GESTURE", "BODY"), Style.GESTURE_CROQUIS, Target.FULL_BODY),
    Sector(("GESTURE", "HAND"), Style.GESTURE_CROQUIS, Target.HAND),
    Sector(("ANATOMY", "HAND"), Style.CONSTRUCTIVE, Target.HAND),
    Sector(("CAMERA", ""), None, None),
    Sector(("ANATOMY", "BODY"), Style.CONSTRUCTIVE, Target.FULL_BODY),
)

# Angles are OpenCV's: degrees from +x, clockwise, because y grows downward.
# The first wedge starts here and each one spans SECTOR_SPAN clockwise, which
# puts the camera's centre straight down at 90.
SECTOR_SPAN = 360 // len(MENU_SECTORS)
SECTOR_START = 198

# How close to a boundary counts as undecided, in degrees. Inside that band the
# wedge the finger already had is kept, so jitter on a boundary cannot keep
# restarting the dwell.
_BOUNDARY_DEG = 10.0


class Event(Enum):
    # The self-timer starting, not the shot. The app ignores it; the tutorial
    # finishes its capture step here, because waiting out a countdown that is
    # not going to take a picture is two seconds of nothing happening.
    CAPTURE_ARMED = auto()
    CAPTURE = auto()
    MENU_OPENED = auto()
    MENU_CANCELLED = auto()
    STYLE_SELECTED = auto()
    QUIT = auto()


@dataclass
class GestureEvent:
    kind: Event
    style: Style | None = None
    target: Target | None = None
    camera: bool = False          # STYLE_SELECTED: show the plain camera instead
    position: tuple[float, float] | None = None


def sector_at(dx: float, dy: float, current: int | None = None) -> int:
    """Index into MENU_SECTORS for an offset from the menu centre, in pixels.

    dy grows downward, as in image coordinates. Near a boundary the answer is
    ambiguous and `current` wins.
    """
    turned = (math.degrees(math.atan2(dy, dx)) - SECTOR_START) % 360
    into = turned % SECTOR_SPAN
    if current is not None and (into < _BOUNDARY_DEG or into > SECTOR_SPAN - _BOUNDARY_DEG):
        return current
    return int(turned // SECTOR_SPAN)


class GestureInterpreter:
    """Turns per-frame recognition results into discrete events."""

    def __init__(self) -> None:
        self._label: str | None = None
        self._reads = 0
        self._label_since_ms: int | None = None
        self._cooldown_until_ms = 0
        # The label run that has already fired. A pose fires once per time it is
        # struck, not once per cooldown: a palm left in view would otherwise
        # re-arm the moment the cooldown lapsed and capture every few seconds,
        # and a finger still raised after a choice would reopen the menu
        # immediately. The run is identified by when it started, so putting the
        # hand down and back up is a new one.
        self._spent_run_ms: int | None = None
        self._armed_at_ms: int | None = None
        self._menu_anchor: tuple[float, float] | None = None
        self._menu_opened_ms: int | None = None
        self._sector: int | None = None
        self._sector_since_ms: int | None = None
        self._hand_lost_since_ms: int | None = None
        # Overridable so the tutorial can ask for a shorter fist than the real
        # one without the two of them disagreeing about anything else.
        self.quit_hold_ms = config.QUIT_HOLD_MS

    @property
    def menu_anchor(self) -> tuple[float, float] | None:
        return self._menu_anchor

    @property
    def menu_open(self) -> bool:
        return self._menu_anchor is not None

    # ------------------------------------------------------------------ input
    def update(self, result: PerceptionResult) -> list[GestureEvent]:
        # Same hand read as last time: counting it again would clear the
        # stability threshold without the label ever being seen twice.
        if not result.hand_is_new:
            return []

        now = result.timestamp_ms
        label = result.gesture
        if label != self._label:
            self._label, self._reads, self._label_since_ms = label, 1, now
        else:
            self._reads += 1
        stable = self._reads >= config.GESTURE_STABLE_READS
        held_ms = now - self._label_since_ms if self._label_since_ms is not None else 0

        if self.menu_open:
            return self._update_menu(result, now)

        # The countdown owns the hand once armed, and runs out on its own so the
        # user can drop the hand and take the pose.
        if self._armed_at_ms is not None:
            if now - self._armed_at_ms < config.CAPTURE_COUNTDOWN_MS:
                return []
            self._armed_at_ms = None
            self._cooldown_until_ms = now + config.GESTURE_COOLDOWN_MS
            return [GestureEvent(Event.CAPTURE)]

        if now < self._cooldown_until_ms or self._label_since_ms == self._spent_run_ms:
            return []

        if stable and label == GESTURE_QUIT and held_ms >= self.quit_hold_ms:
            self._spent_run_ms = self._label_since_ms
            return [GestureEvent(Event.QUIT)]

        if stable and label == GESTURE_CAPTURE and held_ms >= config.CAPTURE_ARM_MS:
            self._armed_at_ms = now
            self._spent_run_ms = self._label_since_ms
            return [GestureEvent(Event.CAPTURE_ARMED)]

        if stable and label == GESTURE_POINT and held_ms >= config.MENU_HOLD_MS:
            tip = self._index_tip_px(result)
            if tip is not None:
                self._spent_run_ms = self._label_since_ms
                self._menu_anchor, self._menu_opened_ms = tip, now
                self._sector = self._sector_since_ms = self._hand_lost_since_ms = None
                return [GestureEvent(Event.MENU_OPENED, position=tip)]

        return []

    def _update_menu(self, result: PerceptionResult, now: int) -> list[GestureEvent]:
        if self._menu_opened_ms is not None and \
                now - self._menu_opened_ms >= config.MENU_TIMEOUT_MS:
            return self._cancel_menu()

        points = result.hand_px()
        if points is None:
            if self._hand_lost_since_ms is None:
                self._hand_lost_since_ms = now
            elif now - self._hand_lost_since_ms >= config.HAND_LOST_GRACE_MS:
                return self._cancel_menu()
            return []
        self._hand_lost_since_ms = None

        assert self._menu_anchor is not None
        dx = float(points[INDEX_TIP][0]) - self._menu_anchor[0]
        dy = float(points[INDEX_TIP][1]) - self._menu_anchor[1]
        reach = math.hypot(dx, dy)

        if reach > config.MENU_OUTER_RADIUS * result.height:
            return self._cancel_menu()  # left the menu
        if reach < config.MENU_INNER_RADIUS * result.height:
            self._sector = self._sector_since_ms = None  # back in the dead zone
            return []

        sector = sector_at(dx, dy, self._sector)
        if sector != self._sector:
            self._sector, self._sector_since_ms = sector, now
            return []
        if now - self._sector_since_ms < config.MENU_DWELL_MS:
            return []

        chosen = MENU_SECTORS[sector]
        self._reset_menu()
        self._cooldown_until_ms = now + config.GESTURE_COOLDOWN_MS
        return [GestureEvent(Event.STYLE_SELECTED, style=chosen.style,
                             target=chosen.target, camera=chosen.camera)]

    def cancel_pending(self) -> None:
        """Drop a running self-timer. The tutorial calls this when it has seen
        what it needed: otherwise the countdown keeps the hand to itself for two
        more seconds and the next step looks dead."""
        self._armed_at_ms = None

    def _reset_menu(self) -> None:
        self._menu_anchor = self._menu_opened_ms = None
        self._sector = self._sector_since_ms = self._hand_lost_since_ms = None

    def _cancel_menu(self) -> list[GestureEvent]:
        self._reset_menu()
        return [GestureEvent(Event.MENU_CANCELLED)]

    # ------------------------------------------------------- what the UI asks
    def hold_progress(self, result: PerceptionResult) -> float:
        """0..1 ring around the fingertip while a pose is being held toward firing.

        Without it a one-second hold feels like the app is ignoring the user.
        """
        if self.menu_open or self._armed_at_ms is not None or self._label_since_ms is None:
            return 0.0
        goals = {GESTURE_POINT: config.MENU_HOLD_MS,
                 GESTURE_CAPTURE: config.CAPTURE_ARM_MS,
                 GESTURE_QUIT: self.quit_hold_ms}
        goal = goals.get(self._label)
        if goal is None:
            return 0.0
        return min(1.0, max(0.0, (result.timestamp_ms - self._label_since_ms) / goal))

    def capture_countdown(self, result: PerceptionResult) -> float | None:
        """Seconds left on the self-timer, or None when it is not running."""
        if self._armed_at_ms is None:
            return None
        left = config.CAPTURE_COUNTDOWN_MS - (result.timestamp_ms - self._armed_at_ms)
        return max(0.0, left / 1000.0)

    def menu_hover(self, result: PerceptionResult) -> tuple[int | None, float]:
        """Wedge the fingertip is over and how far its dwell has run, 0..1."""
        if not self.menu_open or self._sector_since_ms is None:
            return None, 0.0
        elapsed = result.timestamp_ms - self._sector_since_ms
        return self._sector, min(1.0, max(0.0, elapsed / config.MENU_DWELL_MS))

    @staticmethod
    def _index_tip_px(result: PerceptionResult) -> tuple[float, float] | None:
        points = result.hand_px()
        if points is None:
            return None
        return float(points[INDEX_TIP][0]), float(points[INDEX_TIP][1])
