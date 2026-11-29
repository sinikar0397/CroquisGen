"""Looking back through saved croquis, with a hand.

A page of thumbnails, arrows along the bottom, and a button top left that means
"back" - to the grid if a photo is open, to home if not. One photo at a time
fills the screen when picked.

Two things are cached because this redraws on every display pass: the thumbnails
(decoding twelve PNGs a frame would be absurd) and the whole page background,
which only changes when the page or the file list does.

The dwell here is shorter than home's. Twelve thumbnails at three seconds each
is miserable to browse, and opening the wrong picture costs nothing.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core import config
from render.base import blank_paper

from .ui import pointer
from .ui.pointer import Button, Dwell
from .ui.text import Block, draw_blocks, width_of

BACK, PREV, NEXT = "back", "prev", "next"
_EMPTY = "아직 저장한 그림이 없습니다"


class Gallery:
    def __init__(self, capture_dir: Path = config.CAPTURE_DIR) -> None:
        self._dir = capture_dir
        self._dwell = Dwell()
        self.page = 0
        self.opened: Path | None = None
        self.paths: list[Path] = []
        self._thumbs: dict[tuple[str, int, int], np.ndarray] = {}
        self._pages: dict[tuple, np.ndarray] = {}

    @property
    def per_page(self) -> int:
        return config.GALLERY_COLS * config.GALLERY_ROWS

    @property
    def pages(self) -> int:
        return max(1, -(-len(self.paths) // self.per_page))

    def refresh(self) -> None:
        """Rescan on entry rather than per frame; newest first."""
        if self._dir.exists():
            self.paths = sorted(self._dir.glob("*.png"),
                                key=lambda p: p.stat().st_mtime, reverse=True)
        else:
            self.paths = []
        self.page = min(self.page, self.pages - 1)
        self.opened = None
        self._dwell.reset()
        self._pages.clear()

    # ------------------------------------------------------------- stepping
    def buttons(self, size: tuple[int, int]) -> list[Button]:
        width, height = size
        side = int(height * 0.085)
        found = [Button(BACK, (int(width * 0.025), int(height * 0.035), side, side))]
        if self.opened is not None:
            return found

        for index, rect in enumerate(self._cells(size)):
            if self.page * self.per_page + index < len(self.paths):
                found.append(Button(f"open:{index}", rect))
        arrow_w, arrow_h = int(width * 0.07), int(height * 0.075)
        y = int(height * 0.885)
        if self.page > 0:
            found.append(Button(PREV, (int(width * 0.36) - arrow_w, y, arrow_w, arrow_h)))
        if self.page + 1 < self.pages:
            found.append(Button(NEXT, (int(width * 0.64), y, arrow_w, arrow_h)))
        return found

    def _cells(self, size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
        width, height = size
        cols, rows = config.GALLERY_COLS, config.GALLERY_ROWS
        left, top = int(width * 0.05), int(height * 0.16)
        room_w, room_h = int(width * 0.90), int(height * 0.68)
        gap = int(width * 0.012)
        cell_w = (room_w - gap * (cols - 1)) // cols
        cell_h = (room_h - gap * (rows - 1)) // rows
        return [(left + c * (cell_w + gap), top + r * (cell_h + gap), cell_w, cell_h)
                for r in range(rows) for c in range(cols)]

    def update(self, point, size: tuple[int, int], now: int) -> str | None:
        """Handles its own paging and opening. Returns BACK when it is done."""
        pressed = self._dwell.update(point, self.buttons(size), now,
                                     config.GALLERY_DWELL_MS)
        if pressed is None:
            return None
        if pressed == BACK:
            # leave() is True when there is nothing left to back out of, which
            # is exactly when the caller should take us home.
            return BACK if self.leave() else None
        if pressed == PREV:
            self.page = max(0, self.page - 1)
        elif pressed == NEXT:
            self.page = min(self.pages - 1, self.page + 1)
        elif pressed.startswith("open:"):
            index = self.page * self.per_page + int(pressed.split(":")[1])
            if index < len(self.paths):
                self.opened = self.paths[index]
        return None

    def leave(self) -> bool:
        """Back one level. True when the gallery itself is finished."""
        self._dwell.reset()
        if self.opened is not None:
            self.opened = None
            return False
        return True

    # -------------------------------------------------------------- drawing
    def draw(self, size: tuple[int, int], point, now: int) -> np.ndarray:
        canvas = self._still(size).copy()
        hovered = self._dwell.target
        if hovered is not None:
            progress = self._dwell.progress(now, config.GALLERY_DWELL_MS)
            for button in self.buttons(size):
                if button.key == hovered:
                    pointer.draw_press(canvas, button, progress)
        pointer.draw_cursor(canvas, point)
        return canvas

    def _still(self, size: tuple[int, int]) -> np.ndarray:
        key = (size, self.page, len(self.paths), str(self.opened))
        cached = self._pages.get(key)
        if cached is not None:
            return cached

        width, height = size
        canvas = blank_paper(size)
        blocks: list[Block] = []
        back = self.buttons(size)[0]
        pointer.draw_button(canvas, back)
        self._draw_arrow(canvas, back, "left")

        if self.opened is not None:
            self._draw_opened(canvas, size, blocks)
        else:
            self._draw_grid(canvas, size, blocks)

        draw_blocks(canvas, blocks)
        self._pages[key] = canvas
        return canvas

    def _draw_grid(self, canvas, size, blocks) -> None:
        width, height = size
        title = int(height * 0.040)
        heading = f"저장한 그림  {len(self.paths)}장"
        blocks.append(Block([heading], ((width - width_of(heading, title, True)) // 2,
                                        int(height * 0.055)), title,
                            config.INK_COLOR, bold=True))
        if not self.paths:
            size_px = int(height * 0.035)
            blocks.append(Block([_EMPTY], ((width - width_of(_EMPTY, size_px)) // 2,
                                           int(height * 0.45)), size_px, (130, 128, 126)))
            return

        start = self.page * self.per_page
        for index, rect in enumerate(self._cells(size)):
            if start + index >= len(self.paths):
                break
            x, y, w, h = rect
            cv2.rectangle(canvas, (x, y), (x + w, y + h), pointer.FACE, -1, cv2.LINE_AA)
            thumb = self._thumb(self.paths[start + index], w - 8, h - 8)
            if thumb is not None:
                pointer.blit(canvas, thumb, (x + w // 2, y + h // 2))
            cv2.rectangle(canvas, (x, y), (x + w, y + h), pointer.EDGE, 1, cv2.LINE_AA)

        label = f"{self.page + 1} / {self.pages}"
        count = int(height * 0.034)
        blocks.append(Block([label], ((width - width_of(label, count, True)) // 2,
                                      int(height * 0.90)), count, config.INK_COLOR,
                            bold=True))
        for button in self.buttons(size):
            if button.key in (PREV, NEXT):
                pointer.draw_button(canvas, button)
                self._draw_arrow(canvas, button, "left" if button.key == PREV else "right")

    def _draw_opened(self, canvas, size, blocks) -> None:
        width, height = size
        image = cv2.imread(str(self.opened))
        if image is None:
            return
        shown = pointer.fit(image, (int(width * 0.78), int(height * 0.76)))
        pointer.blit(canvas, shown, (width // 2, int(height * 0.50)))
        x0 = (width - shown.shape[1]) // 2
        y0 = int(height * 0.50) - shown.shape[0] // 2
        cv2.rectangle(canvas, (x0 - 1, y0 - 1),
                      (x0 + shown.shape[1], y0 + shown.shape[0]), pointer.EDGE, 1)
        name = self.opened.stem
        label = int(height * 0.030)
        blocks.append(Block([name], ((width - width_of(name, label)) // 2,
                                     int(height * 0.93)), label, (120, 118, 116)))

    @staticmethod
    def _draw_arrow(canvas, button: Button, facing: str) -> None:
        cx, cy = button.centre
        reach = button.rect[3] // 4
        tip = cx - reach if facing == "left" else cx + reach
        back = cx + reach // 2 if facing == "left" else cx - reach // 2
        points = np.array([[tip, cy], [back, cy - reach], [back, cy + reach]], np.int32)
        cv2.fillPoly(canvas, [points], config.INK_COLOR, cv2.LINE_AA)

    def _thumb(self, path: Path, wide: int, tall: int) -> np.ndarray | None:
        key = (str(path), wide, tall)
        cached = self._thumbs.get(key)
        if cached is not None:
            return cached
        image = cv2.imread(str(path))
        if image is None:
            return None
        thumb = pointer.fit(image, (wide, tall))
        self._thumbs[key] = thumb
        return thumb
