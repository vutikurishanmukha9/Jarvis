"""
Tests for Vision Bridge: image registration, dimension extraction, memory cache, and tool retrieval.
"""

import io
import sys
from types import SimpleNamespace

from PIL import Image

from src.modules.vision import clear_active_images, get_vision_tools, register_uploaded_image
from src.modules.vision.yolo_compat import get_yolo_class
from src.tool_state import ToolState, get_tool_state, tool_state_scope
from tests.conftest import MockUploadedFile


def test_yolo_preserves_pillow_open_keyword(monkeypatch):
    original_open = Image.open
    model_class = object()
    stream = io.BytesIO()
    Image.new("RGB", (2, 3)).save(stream, format="PNG")
    stream.seek(0)

    def ultralytics_open(filename, *args, **kwargs):
        return original_open(filename, *args, **kwargs)

    ultralytics_open.__module__ = "ultralytics.utils.patches"
    monkeypatch.setattr(Image, "open", ultralytics_open)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=model_class))

    assert get_yolo_class() is model_class
    with Image.open(fp=stream, formats=("PNG",)) as image:
        assert image.size == (2, 3)


def test_vision_image_registration_jpg(sample_image_file):
    """Verify registering a JPEG image updates active images and returns dimensions."""
    clear_active_images()
    assert not get_tool_state().active_images

    res = register_uploaded_image(sample_image_file)
    assert res["status"] == "success"
    assert res["filename"] == "test_frame.jpg"
    assert res["dimensions"] == (320, 240)
    assert "test_frame.jpg" in get_tool_state().active_images


def test_vision_image_registration_png():
    """Verify registering a PNG image with alpha transparency."""
    img = Image.new("RGBA", (200, 150), color=(255, 0, 0, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_file = MockUploadedFile("overlay.png", buf.getvalue())

    res = register_uploaded_image(png_file)
    assert res["status"] == "success"
    assert res["dimensions"] == (200, 150)
    assert "overlay.png" in get_tool_state().active_images


def test_vision_clear_active_images():
    """Verify clear_active_images empties the image cache."""
    assert get_tool_state().active_images
    clear_active_images()
    assert not get_tool_state().active_images


def test_uploaded_images_are_scoped_to_the_tool_session(sample_image_file):
    first = ToolState()
    second = ToolState()
    register_uploaded_image(sample_image_file, first)
    with tool_state_scope(second):
        assert not get_tool_state().active_images
        clear_active_images()
    with tool_state_scope(first):
        assert sample_image_file.name in get_tool_state().active_images


def test_vision_tools_suite_registration():
    """Verify vision tools are registered in module suite."""
    tools = get_vision_tools()
    assert len(tools) == 2
    tool_names = [t.name for t in tools]
    assert "analyze_uploaded_images" in tool_names
    assert "extract_scene_text_ocr" in tool_names
