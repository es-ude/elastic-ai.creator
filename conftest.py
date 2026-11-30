import os
from functools import cache

import pytest
from hypothesis import settings

pytest_plugins = [
    "elasticai.creator.testing",
    "elasticai.creator.testing.codesign_first",
]

settings.register_profile("fast", max_examples=25, deadline=None)
settings.register_profile("ci", max_examples=100)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "ci"))


@cache
def _env5_found() -> bool:
    from elasticai.experiment_framework.remote_control import probe_for_devices

    return len(probe_for_devices()) > 0


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Hides the deprecation warning of the FxP VHDL designs in simulation tests."""
    ignore_vhdl_deprecation = pytest.mark.filterwarnings(
        "ignore:Building VHDL for :FutureWarning"
    )
    for item in items:
        if item.get_closest_marker("simulation") or item.get_closest_marker("ghdl"):
            item.add_marker(ignore_vhdl_deprecation)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skips each hardware test if no enV5 is connected."""
    if item.get_closest_marker("hardware") is not None and not _env5_found():
        pytest.skip("no enV5 found by probe_for_devices()")


def pytest_sessionstart(session):
    from shutil import rmtree

    from elasticai.creator.file_generation import find_project_root

    folders = ["build_test", "build_sim"]

    for folder in folders:
        path2temp = find_project_root() / folder
        if path2temp.exists():
            rmtree(path2temp, ignore_errors=True)
        path2temp.mkdir(parents=True, exist_ok=True)


def pytest_sessionfinish(session, exitstatus):
    from pathlib import Path

    from elasticai.creator.file_generation import find_project_root

    def remove_empty_dirs(path: Path) -> None:
        if not path.exists():
            return
        for dirpath in path.iterdir():
            try:
                dirpath.rmdir()
            except:
                pass

    path2check = find_project_root() / "build_test"
    remove_empty_dirs(path2check)
