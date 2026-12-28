from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("elasticai.fpga_testing")

from elasticai.creator_plugins.skeleton.device_cases import (  # noqa: E402
    NetworkCase,
    RomCase,
    SettingsNetwork,
    SettingsRom,
)


class FakeDevice:
    """Device with a function as DUT, which gets the written values"""

    def __init__(self, function, num_outputs: int, bitwidth: int = 8) -> None:
        self._function = function
        self.header = SimpleNamespace(
            num_outputs=num_outputs, bitwidth_input=bitwidth, bitwidth_output=bitwidth
        )
        self.written: list[int] = []

    def write_data(self, values: list[int], bitwidth: int) -> None:
        self.written = values

    def start(self) -> None:
        pass

    def wait_until_ready(self, timeout: float) -> None:
        pass

    def read_data(
        self, num_values: int, bitwidth: int, is_signed: bool = False
    ) -> list[int]:
        values = self._function(self.written)
        assert len(values) == num_values
        return values


def make_case(monkeypatch, case_class, device: FakeDevice, settings, **data):
    """Case without the header of a real device"""

    def init(self, device, slot, _settings) -> None:
        self.device, self.slot = device, slot
        self.header, self.settings = device.header, settings

    monkeypatch.setattr("elasticai.fpga_testing.ExperimentCase.__init__", init)
    return case_class(device, 2, **data)


@pytest.mark.parametrize("error, passed", [(0, True), (1, False)])
def test_network(monkeypatch, tmp_path: Path, error: int, passed: bool) -> None:
    device = FakeDevice(lambda x: [sum(x) - 256 + error, x[0]], num_outputs=2)
    case = make_case(
        monkeypatch,
        NetworkCase,
        device,
        SettingsNetwork(timeout=1.0),
        samples=[[3, -1], [2, -5]],
        reference=[[2, 3], [-3, 2]],
    )
    result = case.measure()
    assert device.written == [2, 251]  # -5 as two's complement
    assert case.check(result) is passed
    case.plot(result, tmp_path, block_plot=False)
    assert list(tmp_path.glob("network*"))


def test_network_without_reference(monkeypatch) -> None:
    device = FakeDevice(lambda x: x, num_outputs=1)
    case = make_case(
        monkeypatch, NetworkCase, device, SettingsNetwork(timeout=1.0), samples=[[1]]
    )
    assert case.check(case.measure()) is None


@pytest.mark.parametrize("samples", [[1, 2], [[0.5, 1.0]]])
def test_network_needs_one_row_of_integers_for_each_run(monkeypatch, samples) -> None:
    device = FakeDevice(lambda x: x, num_outputs=2)
    with pytest.raises(ValueError):
        make_case(
            monkeypatch,
            NetworkCase,
            device,
            SettingsNetwork(timeout=1.0),
            samples=samples,
        )


@pytest.mark.parametrize(
    "reference, passed",
    [([1, -1, 7], True), ([1, -2, 7], False), ([1, -1], False), (None, True)],
)
def test_rom(monkeypatch, reference: list[int] | None, passed: bool) -> None:
    device = FakeDevice(lambda _: [1, 255, 7], num_outputs=3)
    case = make_case(
        monkeypatch,
        RomCase,
        device,
        SettingsRom(num_repetitions=2),
        reference=reference,
    )
    result = case.measure()
    assert result["data_out"].tolist() == [[1, 255, 7], [1, 255, 7]]
    assert case.check(result) is passed
