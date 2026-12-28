import os
from functools import cache

import pytest
from hypothesis import settings

pytest_plugins = [
    "elasticai.creator.testing",
    "elasticai.creator.testing.codesign_first",
    # Fixture hardware_test_fixture for the tests on the elasticAI.env6-mini
    "elasticai.fpga_testing.on_device.hardware_pytest",
]

settings.register_profile("fast", max_examples=25, deadline=None)
settings.register_profile("ci", max_examples=100)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "ci"))


@cache
def _env5_found() -> bool:
    from elasticai.experiment_framework.remote_control import probe_for_devices

    return len(probe_for_devices()) > 0


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skips each hardware test if no enV5 is connected. The tests with
    hardware_test_fixture use the env6-mini and check the connection themselves."""
    if "hardware_test_fixture" in getattr(item, "fixturenames", ()):
        return
    if item.get_closest_marker("hardware") is not None and not _env5_found():
        pytest.skip("no enV5 found by probe_for_devices()")


def pytest_sessionstart(session):
    from shutil import rmtree

    from elasticai.creator.file_generation import find_project_root

    # Only once and not in each worker of pytest-xdist (-n), which would delete the files
    # of the others
    if hasattr(session.config, "workerinput"):
        return
    for folder in find_project_root().glob("build_*"):
        if folder.is_dir() and folder.name != "build_hw":
            rmtree(folder, ignore_errors=True)
    for name in ("build_test", "build_sim"):
        (find_project_root() / name).mkdir(parents=True, exist_ok=True)


def pytest_collection_finish(session):
    """The results of the hardware tests are kept until hardware tests are started again"""
    from shutil import rmtree

    from elasticai.creator.file_generation import find_project_root

    if session.config.option.collectonly or hasattr(session.config, "workerinput"):
        return
    if any(item.get_closest_marker("hardware") for item in session.items):
        rmtree(find_project_root() / "build_hw", ignore_errors=True)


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
