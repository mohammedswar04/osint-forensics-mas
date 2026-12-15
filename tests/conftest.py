"""Shared pytest setup: offline by default, project root importable, small fixture images."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: test hits real network services (skipped by default)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("-m") and "live" in config.getoption("-m"):
        return
    skip_live = pytest.mark.skip(reason="live test; run with -m live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture
def sample_jpeg(tmp_path: Path) -> Path:
    """A small gradient JPEG standing in for a downloaded post image."""
    image = Image.new("RGB", (320, 240))
    pixels = image.load()
    for x in range(320):
        for y in range(240):
            pixels[x, y] = (x % 256, y % 256, (x + y) % 256)
    path = tmp_path / "sample.jpg"
    image.save(path, format="JPEG", quality=92)
    return path
