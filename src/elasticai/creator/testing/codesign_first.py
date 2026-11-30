"""Pytest plugin which uses the other simulation tests of a file only for diagnosis.

Enabled with --codesign-first. The tests of a file run in this order:
test_codesign, test_build, all other tests and at last test_template or
test_<file name>. In every test file with a test_codesign, test_build,
test_template and test_<file name> are skipped if all selected codesign tests
passed, otherwise they run. No other test is skipped. With pytest-xdist use
--dist loadgroup, which keeps the codesign tests and the skippable tests of a file
on one worker. A worker which has not seen all codesign tests of a file pass runs
the other tests.
"""

from collections.abc import Generator
from pathlib import Path

import pytest

OPTION = "--codesign-first"
_CODESIGN = "test_codesign"
_BUILD = "test_build"
_TEMPLATE = "test_template"


def _function_name(item: pytest.Item) -> str:
    return getattr(item, "originalname", item.name)


def _is_codesign(item: pytest.Item) -> bool:
    return _function_name(item) == _CODESIGN


def _is_template(item: pytest.Item) -> bool:
    named_after_file = f"test_{item.path.stem.removesuffix('_test')}"
    return _function_name(item) in (_TEMPLATE, named_after_file)


def _is_diagnosis(item: pytest.Item) -> bool:
    return _function_name(item) == _BUILD or _is_template(item)


def _rank(item: pytest.Item) -> int:
    if _is_codesign(item):
        return 0
    if _function_name(item) == _BUILD:
        return 1
    return 3 if _is_template(item) else 2


class CodesignFirst:
    def __init__(self) -> None:
        self._not_passed: dict[Path, set[str]] = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Runs before pytest-xdist reads the group names."""
        files = {item.path for item in items if _is_codesign(item)}
        order = {path: i for i, path in enumerate(dict.fromkeys(i.path for i in items))}
        items.sort(key=lambda item: (order[item.path], _rank(item)))
        for item in items:
            if item.path in files and (_is_codesign(item) or _is_diagnosis(item)):
                item.add_marker(pytest.mark.xdist_group(item.path.stem))

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Called after deselection, so only selected codesign tests are expected."""
        self._not_passed = {}
        for item in session.items:
            if _is_codesign(item):
                self._not_passed.setdefault(item.path, set()).add(item.name)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        if _is_diagnosis(item) and self._not_passed.get(item.path) == set():
            pytest.skip(f"{OPTION}: all {_CODESIGN} of this file passed")

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        self, item: pytest.Item
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        if report.when == "call" and report.passed and item.path in self._not_passed:
            self._not_passed[item.path].discard(item.name)
        return report


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        OPTION,
        action="store_true",
        help=(
            "Run test_codesign first, then test_build and test_template at last."
            " Both only run if a codesign test of the file did not pass."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption(OPTION):
        config.pluginmanager.register(CodesignFirst(), "codesign_first")
