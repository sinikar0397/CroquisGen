"""The home screen: logo, three choices, pressed with a hand.

No camera behind it. The hand is still being tracked - that is what moves the
cursor - but showing the room as well would put a moving person behind three
buttons and a logo, which is a lot of picture for a menu. Paper only, and a
cursor that says where the hand is.

Everything that does not move within a frame is baked once and blitted: the
paper, the logo, the resting buttons and every label. Only the hover fill, the
glow and the cursor are drawn per frame, and none of them touch text. Done the
other way round, the Korean labels alone would cost more than the rest of the
app put together - see app/ui/text.py.
"""
from __future__ import annotations

import cv2
import numpy as np

from core import config
from render.base import blank_paper

from .ui import pointer
from .ui.pointer import Button, Dwell
from .ui.text import Block, draw_blocks, width_of

TUTORIAL, DRAW, GALLERY = "tutorial", "draw", "gallery"

# Layout, as fractions of the frame. Free to change: reaching the bottom of the
# screen is no longer the layout's problem, because config.POINTER_REACH maps
# the part of the camera a hand can actually point in onto the whole screen.
# These are kept high anyway because the logo wants the room above them.
_BUTTON_WIDTH, _BUTTON_HEIGHT = 0.34, 0.12
_BUTTON_GAP = 0.028
_BUTTON_TOP = 0.34
_LOGO_MARK_HEIGHT = 0.24
_LOGO_TEXT_HEIGHT = 0.10
_LOGO_CENTRE_Y = 0.17

_CHOICES = (
    (TUTORIAL, "사용법 익히기", "손동작을 하나씩 따라해 봅니다"),
    (DRAW, "그리기 시작", "웹캠을 보고 크로키를 그립니다"),
    (GALLERY, "저장한 그림 보기", "캡처한 그림을 넘겨 봅니다"),
)
_HINT = "손가락 끝을 올리고 3초간 기다리면 선택됩니다"


class Home:
    def __init__(self) -> None:
        self._dwell = Dwell()
        self._background: dict[tuple[int, int], np.ndarray] = {}
        self._art: dict[tuple[str, int], np.ndarray] = {}

    # ------------------------------------------------------------- stepping
    def buttons(self, size: tuple[int, int]) -> list[Button]:
        """Three stacked buttons in the lower half, under the logo."""
        width, height = size
        wide, tall = int(width * _BUTTON_WIDTH), int(height * _BUTTON_HEIGHT)
        gap = int(height * _BUTTON_GAP)
        top = int(height * _BUTTON_TOP)
        x = (width - wide) // 2
        return [Button(key, (x, top + i * (tall + gap), wide, tall), label)
                for i, (key, label, _) in enumerate(_CHOICES)]

    def update(self, point, size: tuple[int, int], now: int) -> str | None:
        """Returns the key of a pressed choice, else None."""
        return self._dwell.update(point, self.buttons(size), now, config.HOME_DWELL_MS)

    def reset(self) -> None:
        self._dwell.reset()

    # -------------------------------------------------------------- drawing
    def draw(self, size: tuple[int, int], point, now: int) -> np.ndarray:
        canvas = self._still(size).copy()
        hovered = self._dwell.target
        if hovered is not None:
            progress = self._dwell.progress(now, config.HOME_DWELL_MS)
            for button in self.buttons(size):
                if button.key == hovered:
                    pointer.draw_press(canvas, button, progress)
        pointer.draw_cursor(canvas, point)
        return canvas

    def _still(self, size: tuple[int, int]) -> np.ndarray:
        cached = self._background.get(size)
        if cached is not None:
            return cached

        width, height = size
        canvas = blank_paper(size)
        blocks: list[Block] = []

        # Mark and wordmark side by side, as one lockup centred above the menu.
        mark = self._logo(config.LOGO_MARK, int(height * _LOGO_MARK_HEIGHT))
        text = self._logo(config.LOGO_TEXT, int(height * _LOGO_TEXT_HEIGHT))
        if mark is not None and text is not None:
            gap = int(width * 0.02)
            total = mark.shape[1] + gap + text.shape[1]
            left = (width - total) // 2
            middle = int(height * _LOGO_CENTRE_Y)
            pointer.blit(canvas, mark, (left + mark.shape[1] // 2, middle))
            pointer.blit(canvas, text,
                         (left + mark.shape[1] + gap + text.shape[1] // 2, middle))
        else:
            # The art is the one part of this that arrives separately.
            size_px = int(height * 0.09)
            blocks.append(Block(["CroquisGen"],
                                ((width - width_of("CroquisGen", size_px, True)) // 2,
                                 int(height * 0.17)), size_px, config.INK_COLOR, bold=True))

        for button, (_, label, note) in zip(self.buttons(size), _CHOICES):
            pointer.draw_button(canvas, button)
            x, y, w, h = button.rect
            big, small = int(height * 0.040), int(height * 0.025)
            blocks.append(Block([label], (x + (w - width_of(label, big, True)) // 2,
                                          y + int(h * 0.22)), big,
                                config.INK_COLOR, bold=True))
            blocks.append(Block([note], (x + (w - width_of(note, small)) // 2,
                                         y + int(h * 0.60)), small, (110, 108, 106)))

        hint = int(height * 0.028)
        blocks.append(Block([_HINT], ((width - width_of(_HINT, hint)) // 2,
                                      int(height * 0.90)), hint, (130, 128, 126)))
        draw_blocks(canvas, blocks)
        self._background[size] = canvas
        return canvas

    def _logo(self, path, tall: int) -> np.ndarray | None:
        key = (str(path), tall)
        cached = self._art.get(key)
        if cached is not None:
            return cached
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            return None
        wide = max(1, int(image.shape[1] * tall / image.shape[0]))
        image = cv2.resize(image, (wide, tall), interpolation=cv2.INTER_AREA)
        self._art[key] = image
        return image
