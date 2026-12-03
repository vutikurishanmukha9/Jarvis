"""Keep Pillow's public image-opening API available when YOLO is loaded."""

from typing import Any

from PIL import Image


def get_yolo_class() -> Any:
    """Import the optional YOLO backend and preserve Pillow's `fp` keyword."""
    try:
        from ultralytics import YOLO
    finally:
        image_open = Image.open
        if getattr(image_open, "__module__", "") == "ultralytics.utils.patches":

            def open_image(fp, mode="r", formats=None):
                return image_open(fp, mode=mode, formats=formats)

            Image.open = open_image
    return YOLO
