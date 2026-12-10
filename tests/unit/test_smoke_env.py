"""Minimal package import check for M1 Step 1."""

from traffic_vn import __version__


def test_package_version() -> None:
    assert __version__ == "0.1.0"
