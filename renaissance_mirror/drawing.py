"""Small drawing helpers shared by the live overlay and the collage."""
from __future__ import annotations

import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    font_scale: float = 0.7,
    color: tuple[int, int, int] = (255, 255, 255),
    background_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 2,
    padding: int = 6,
) -> None:
    """Draws text with a filled background rectangle so it stays legible over any image."""
    (text_width, text_height), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
    x, y = origin
    top_left = (x - padding, y - text_height - padding)
    bottom_right = (x + text_width + padding, y + baseline + padding)
    cv2.rectangle(image, top_left, bottom_right, background_color, cv2.FILLED)
    cv2.putText(image, text, (x, y), _FONT, font_scale, color, thickness, cv2.LINE_AA)
