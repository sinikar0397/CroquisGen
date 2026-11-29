"""Korean text, which cv2.putText cannot draw.

OpenCV ships only the Hershey fonts and those are ASCII, which is why the status
bar and the radial menu are in English. The tutorial is mostly sentences, so it
goes through PIL and the font in fonts/ instead.

Cost is the whole reason this file has the shape it does. Handing a frame to PIL
and taking it back means converting it, and at 1280x720 that is not free: four
separate calls on the full frame measured 63 ms, which on the main thread is the
most expensive thing in the app by a wide margin. So

* `draw_blocks` does every piece of text on a surface in ONE round trip,
* callers pass the smallest surface they can (a panel slice, not the frame),
* conversion goes through cv2.cvtColor rather than reversed numpy slicing, which
  is the difference between a SIMD pass and a strided copy,
* and the font objects are cached - loading a 2.7 MB OTF per frame would dwarf
  the drawing.

Together those took the tutorial's text from 63 ms a frame to under 2.

Pillow is not a new dependency - requirements.txt already carries it for reading
EXIF focal lengths.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import config

_fonts: dict[tuple[bool, int], ImageFont.FreeTypeFont] = {}


def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    key = (bold, size)
    font = _fonts.get(key)
    if font is None:
        path = config.FONT_BOLD if bold else config.FONT_REGULAR
        try:
            font = ImageFont.truetype(str(path), size)
        except OSError:
            # A missing font must not take the window down mid-frame. Korean
            # comes out as boxes, which is loud enough to notice and fix.
            font = ImageFont.load_default()
        _fonts[key] = font
    return font


@dataclass(frozen=True)
class Block:
    """One run of lines. colour is BGR, like everything else here."""

    lines: tuple[str, ...] | list[str]
    origin: tuple[int, int]
    size: int
    colour: tuple[int, int, int] = (238, 238, 238)
    bold: bool = False
    spacing: float = 1.45

    def height(self) -> int:
        return len(self.lines) * int(self.size * self.spacing)


def draw_blocks(image: np.ndarray, blocks: list[Block]) -> None:
    """Draw every block onto `image`, in place, in one conversion.

    Pass the smallest surface that holds the text - a slice of the frame is a
    view, so writing back to it writes through to the frame. An empty string
    leaves a blank line, which is how the step texts space their paragraphs.
    """
    if not blocks:
        return
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for block in blocks:
        font = _font(block.size, block.bold)
        step = int(block.size * block.spacing)
        x, y = block.origin
        for row, line in enumerate(block.lines):
            if line:
                draw.text((x, y + row * step), line, font=font, fill=block.colour[::-1])
    image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def width_of(text: str, size: int, bold: bool = False) -> int:
    """Pixel width of one line, for centring."""
    return int(_font(size, bold).getlength(text))
