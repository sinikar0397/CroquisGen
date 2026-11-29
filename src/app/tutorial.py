"""Guided first run: do each gesture once, with the pose shown over the camera.

Not a second loop. It is a mode inside the existing one, for two reasons: the
tutorial needs the camera, the perception stage and the gesture layer, all of
which already run, and a copy of them would be a second place to fix every time
a gesture changes. So the loop keeps producing GestureEvents exactly as it does
normally and the tutorial reads them.

**What it intercepts.** Menu events pass straight through to the state machine,
so the radial menu really opens and really changes style while the user is being
taught it - that is the whole point of the step. CAPTURE and QUIT are swallowed:
being shown how to quit should not quit, and being shown how to save should not
litter captures/ with pictures of someone holding their palm up.

**How the pose is shown.** The camera fills the screen, then everything outside
a person-shaped hole is dimmed. Where the user matches the silhouette they see
themselves, where they do not they see the dark - so "stand like this" needs no
words. The silhouettes are black-on-white PNGs rather than cut-outs with an
alpha channel: generated images have unreliable, half-transparent edges, while a
threshold on a flat black shape cannot go wrong.

A silhouette cannot carry the hand shape. At full-body distance a hand is about
70 px, and an open palm, a raised finger and a fist are the same blob at that
size. So the body silhouette is the alignment guide and a separate hand image,
drawn large in the panel, is the actual instruction.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core import config
from core.landmarks import L_ANKLE, NOSE, R_ANKLE
from core.types import PerceptionResult
from render.base import visible

from .gestures import Event, GestureEvent
from .ui.text import Block, draw_blocks, width_of

# Menu events reach the app; the destructive two do not.
_PASSTHROUGH = (Event.MENU_OPENED, Event.MENU_CANCELLED, Event.STYLE_SELECTED)

_PANEL = 0.30          # right-hand strip, as a fraction of frame width
_INK = (238, 238, 238)
_MUTED = (150, 146, 142)
_OK = (90, 200, 110)
_PANEL_BG = (30, 27, 25)


@dataclass(frozen=True)
class Step:
    title: str
    body: tuple[str, ...]
    pose: str | None               # silhouette masked over the camera, or None
    hand: str | None               # hand shape drawn large over the camera
    done_on: Event | None          # None = finishes when the whole body is in frame


# Lines are wrapped by hand because the panel is narrow and the font is not
# monospaced; test_tutorial measures every one of them against the real panel
# width, so a line that no longer fits fails rather than being quietly clipped.
STEPS: tuple[Step, ...] = (
    Step(
        title="화면에 들어서기",
        body=("머리끝부터 발끝까지",
              "화면에 들어오도록",
              "뒤로 물러서세요.",
              "",
              "어두운 사람 모양에",
              "몸을 맞추면 됩니다.",
              "",
              "처음에는 카메라가 그대로",
              "보입니다. 그림은 메뉴에서",
              "고르면 됩니다."),
        pose="pose_stand", hand=None, done_on=None,
    ),
    Step(
        title="사진 찍기",
        body=("손바닥을 카메라 쪽으로",
              "1초간 내미세요.",
              "",
              "실제로는 여기서 2초를",
              "더 센 뒤에 찍힙니다.",
              "세는 동안 손을 내리고",
              "포즈를 잡으면 됩니다.",
              "",
              "연습이라 찍지는 않습니다."),
        pose=None, hand="hand_palm", done_on=Event.CAPTURE_ARMED,
    ),
    Step(
        title="메뉴 열기",
        body=("검지를 세워 1초간",
              "들고 계세요.",
              "",
              "손가락 둘레에 네 칸짜리",
              "메뉴가 열립니다."),
        pose=None, hand="hand_point", done_on=Event.MENU_OPENED,
    ),
    Step(
        title="그림 고르기",
        body=("메뉴가 열린 채로",
              "손가락을 한 칸으로",
              "옮기고 1초간 머무세요.",
              "",
              "왼쪽 = 전신, 오른쪽 = 손,",
              "아래 = 카메라 그대로."),
        pose=None, hand="hand_point", done_on=Event.STYLE_SELECTED,
    ),
    Step(
        title="끝내기",
        body=("주먹을 쥐고 계세요.",
              "",
              "실제로는 10초를 쥐고",
              "있어야 앱이 끝납니다.",
              "여기서는 3초만 하면",
              "됩니다.",
              "",
              "연습이라 꺼지지 않습니다."),
        pose=None, hand="hand_fist", done_on=Event.QUIT,
    ),
)


class Tutorial:
    """Step state plus the screen it draws. One instance, owned by the loop."""

    def __init__(self, active: bool = False) -> None:
        self.active = active
        self.index = 0
        self._done_at_ms: int | None = None       # tick showing, about to advance
        self._body_since_ms: int | None = None    # step 1: whole body in frame
        self._frame = (0, 0)      # canvas the cached masks were built for
        self._masks: dict[tuple, np.ndarray] = {}
        self._gains: dict[tuple, np.ndarray] = {}
        self._panels: dict[tuple[int, int, int], np.ndarray] = {}

    @property
    def step(self) -> Step:
        return STEPS[self.index]

    def open(self) -> None:
        self.active = True
        self.index = 0
        self._done_at_ms = self._body_since_ms = None

    def close(self) -> None:
        self.active = False
        self._done_at_ms = self._body_since_ms = None

    # ------------------------------------------------------------- stepping
    def handle(self, events: list[GestureEvent], result: PerceptionResult,
               interpreter=None) -> list[GestureEvent]:
        """Advance on the step's gesture. Returns what the app should still act on.

        `interpreter`, when given, is told to drop anything it is still counting
        down once a step is satisfied. The capture step finishes the moment the
        self-timer arms, and without this the timer would go on holding the hand
        for its remaining two seconds while the next step looked dead.
        """
        now = result.timestamp_ms

        if self._done_at_ms is not None:
            if now - self._done_at_ms >= config.TUTORIAL_DONE_MS:
                self._advance()
        elif self.step.done_on is None:
            self._check_body(result, now)
        elif any(e.kind is self.step.done_on for e in events):
            self._done_at_ms = now
            if interpreter is not None:
                interpreter.cancel_pending()

        return [e for e in events if e.kind in _PASSTHROUGH]

    def _check_body(self, result: PerceptionResult, now: int) -> None:
        """First step: head and both feet in frame, held long enough to be real."""
        if result.pose is None or not visible(result, NOSE, L_ANKLE, R_ANKLE):
            self._body_since_ms = None
            return
        if self._body_since_ms is None:
            self._body_since_ms = now
        elif now - self._body_since_ms >= config.TUTORIAL_BODY_MS:
            self._done_at_ms = now

    def _advance(self) -> None:
        self._done_at_ms = self._body_since_ms = None
        if self.index + 1 < len(STEPS):
            self.index += 1
        else:
            self.close()

    def key(self, code: int) -> bool:
        """Space skips a step, esc leaves. True when the key was consumed."""
        if not self.active:
            return False
        if code == ord(" "):
            self._advance()
            return True
        if code == 27:
            self.close()
            return True
        return False

    # -------------------------------------------------------------- drawing
    def draw(self, frame: np.ndarray, result: PerceptionResult | None) -> np.ndarray:
        """The camera, dimmed outside the shape to copy, with the panel on top.

        This runs on the main thread on every display pass, so both expensive
        parts are precomputed per step rather than per frame - see _gain and
        _panel. Built the obvious way it cost 63 ms a frame.
        """
        height, width = frame.shape[:2]
        self._frame = (width, height)
        gain = self._gain(*self._guide(width, height))
        canvas = frame.copy() if gain is None else cv2.multiply(frame, gain, dtype=cv2.CV_8U)

        left = int(width * (1 - _PANEL))
        canvas[:, left:] = self._panel(self.index, width - left, height)
        if self._done_at_ms is not None:
            self._draw_tick(canvas, width, height)
        return canvas

    def _guide(self, width: int, height: int):
        """(asset, size, centre) for whatever this step is showing, in pixels.

        Both kinds of guide are cut out of the same scrim - the shape stays lit
        and everything else goes dark. Only the placement differs. The first
        step stands a figure on the floor of the picture, because the task is
        where to stand. The rest float a hand where a raised hand actually is,
        because the task is a hand shape and a whole raised-arm silhouette left
        standing there is an instruction that is no longer true.
        """
        step = self.step
        if step.pose:
            tall = int(height * config.TUTORIAL_POSE_HEIGHT)
            # Feet near the bottom of the picture, like someone standing in it.
            return step.pose, tall, (width // 2, int(height * 0.97) - tall // 2)
        if step.hand:
            tall = int(height * config.TUTORIAL_HAND_HEIGHT)
            # Fractions of the camera column, not of the frame: the right 30% is
            # the text panel, and anything placed under it is simply not there.
            room = int(width * (1 - _PANEL))
            across, down = config.TUTORIAL_HAND_CENTRE
            return step.hand, tall, (int(room * across), int(height * down))
        return None, 0, (0, 0)

    def _panel(self, index: int, wide: int, tall: int) -> np.ndarray:
        """The text column. Nothing in it moves within a step, so it is built
        once and blitted; it is also opaque, because the camera showing through
        behind sentences is just noise to read over."""
        key = (index, wide, tall)
        cached = self._panels.get(key)
        if cached is not None:
            return cached

        step = STEPS[index]
        panel = np.empty((tall, wide, 3), np.uint8)
        panel[:] = _PANEL_BG
        x = int(tall * 0.039)
        small = max(14, int(tall * 0.026))
        body = max(16, int(tall * 0.040))
        # Text only: the hand shape moved out onto the camera, where it is big
        # enough to copy from, which also leaves the column room to breathe.
        y = int(tall * 0.23)

        # The hints sit at the foot of the panel, but a long step pushes them
        # down rather than being written over them.
        text = Block(step.body, (x, y), body, _INK)
        hint_y = max(int(tall * 0.88), y + text.height() + int(tall * 0.035))

        draw_blocks(panel, [
            Block([f"{index + 1} / {len(STEPS)}"], (x, int(tall * 0.075)), small, _MUTED),
            Block([step.title], (x, int(tall * 0.115)), int(tall * 0.044), _INK, bold=True),
            text,
            Block(["스페이스  건너뛰기", "ESC  튜토리얼 끝내기"], (x, hint_y), small, _MUTED),
        ])
        self._panels[key] = panel
        return panel

    def _draw_tick(self, canvas: np.ndarray, width: int, height: int) -> None:
        """Confirmation that the gesture registered, before the next step."""
        size = int(height * 0.09)
        centre = (int(width * 0.35), int(height * 0.5))
        cv2.circle(canvas, centre, size, _OK, 4, cv2.LINE_AA)
        a = (centre[0] - size // 2, centre[1])
        b = (centre[0] - size // 6, centre[1] + size // 3)
        c = (centre[0] + size // 2, centre[1] - size // 3)
        cv2.line(canvas, a, b, _OK, 5, cv2.LINE_AA)
        cv2.line(canvas, b, c, _OK, 5, cv2.LINE_AA)
        # Only while the tick is up, and only over the band the word occupies.
        label, point = "좋아요", size // 2
        band = canvas[centre[1] + size: centre[1] + size + int(point * 1.6)]
        draw_blocks(band, [Block([label],
                                 (centre[0] - width_of(label, point, True) // 2, 0),
                                 point, _OK, bold=True)])

    # --------------------------------------------------------------- assets
    def _gain(self, name, tall: int, centre) -> np.ndarray | None:
        """Per-pixel brightness the frame is multiplied by: 1 on the shape,
        TUTORIAL_SCRIM outside. Cached because building it per frame meant three
        full-size float arrays, which was 11 ms of the 19."""
        if name is None:
            return None
        key = (name, tall, centre, self._frame)
        cached = self._gains.get(key)
        if cached is not None:
            return cached
        mask = self._mask(name, tall, centre)
        if mask is None:
            return None
        keep = mask[:, :, None]
        gain = (keep + (1 - keep) * config.TUTORIAL_SCRIM).astype(np.float32)
        gain = np.repeat(gain, 3, axis=2)
        self._gains[key] = gain
        return gain

    def _mask(self, name: str, tall: int, centre) -> np.ndarray | None:
        """The shape as a 0..1 keep-map on a frame-sized canvas: 1 inside it,
        0 everywhere else. `tall` is its height and `centre` where it sits, both
        in pixels; the art is cropped to its ink first, because the source PNGs
        run edge to edge and would otherwise be placed by their whitespace."""
        width, height = self._frame
        key = (name, tall, centre, self._frame)
        cached = self._masks.get(key)
        if cached is not None:
            return cached

        grey = cv2.imread(str(config.TUTORIAL_DIR / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if grey is None:
            return None  # missing art is not worth taking the window down for
        figure = (255.0 - grey.astype(np.float32)) / 255.0

        rows, cols = np.nonzero(figure > 0.5)
        if len(rows) == 0:
            return None
        figure = figure[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        wide = max(1, int(figure.shape[1] * tall / figure.shape[0]))
        figure = cv2.resize(figure, (wide, tall), interpolation=cv2.INTER_AREA)

        # Clipped rather than clamped: a shape that does not fit is better shown
        # cut off at the edge than silently shoved somewhere it was not asked to go.
        mask = np.zeros((height, width), np.float32)
        x0, y0 = centre[0] - wide // 2, centre[1] - tall // 2
        sx, sy = max(0, -x0), max(0, -y0)
        x0, y0 = max(0, x0), max(0, y0)
        piece = figure[sy:sy + height - y0, sx:sx + width - x0]
        mask[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = piece
        self._masks[key] = mask
        return mask
