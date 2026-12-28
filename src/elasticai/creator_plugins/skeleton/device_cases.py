"""Test cases for the skeletons of this plugin on a real device (or in a simulation of it).

They are handed over to `run_embedded_test` of elasticAI.hw_measurements (needed only for this module):

```python
run_embedded_test(
    device=DeviceEnv5,
    cases={
        ConfigurationID.NeuralNetworks: partial(NetworkCase, samples=x, reference=y),
        ConfigurationID.ROM_LUT: partial(RomCase, reference=content),
    },
)
```
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from elasticai.fpga_testing import ExperimentCase  # tach-ignore
from elasticai.hw_measurements.plots import get_plot_color, save_figure  # tach-ignore
from matplotlib import pyplot as plt  # tach-ignore


@dataclass
class SettingsNetwork:
    timeout: float  # Longest time of one inference in seconds


class NetworkCase(ExperimentCase[SettingsNetwork]):
    """Running a network (SKELETON_NETWORK) with given input values"""

    name = "network"

    def __init__(
        self,
        device,
        slot: int,
        samples: Sequence[Sequence[int]] | np.ndarray,
        reference: Sequence[Sequence[int]] | np.ndarray | None = None,
        out_signed: bool = True,
        settings: SettingsNetwork | None = None,
    ) -> None:
        """:param device: Device with InterfaceRunner interface
        :param slot: Slot of the network in the test environment
        :param samples: Integer input values of each inference (num_samples, size_input)
        :param reference: Expected integer output values (num_samples, size_output)
        :param out_signed: False for unsigned output values, see write_network_skeleton()
        :param settings: Settings of the case (default: default_settings())
        """
        super().__init__(device, slot, settings)
        self._samples = _to_rows(samples)
        self._reference = None if reference is None else _to_rows(reference)
        self._out_signed = out_signed

    def default_settings(self) -> SettingsNetwork:
        return SettingsNetwork(timeout=1.0)

    def measure(self) -> dict:
        data_out = []
        for sample in self._samples:
            # Negative codes are sent as two's complement, so signed and unsigned inputs are possible
            codes = [int(value) % 2**self.header.bitwidth_input for value in sample]
            self.device.write_data(codes, bitwidth=self.header.bitwidth_input)
            self.device.start()
            self.device.wait_until_ready(self.settings.timeout)
            data_out.append(
                self.device.read_data(
                    self.header.num_outputs,
                    bitwidth=self.header.bitwidth_output,
                    is_signed=self._out_signed,
                )
            )
        result = {"data_in": self._samples, "data_out": np.array(data_out)}
        if self._reference is not None:
            result["data_ref"] = self._reference
        return result

    def check(self, result: dict) -> bool | None:
        if self._reference is None:
            return None
        return np.array_equal(result["data_out"], result["data_ref"])

    def plot(self, result: dict, path: Path, block_plot: bool) -> None:
        _plot_values(result, "network", path, block_plot)


@dataclass
class SettingsRom:
    num_repetitions: int  # The ROM is read several times


class RomCase(ExperimentCase[SettingsRom]):
    """Reading all values of a ROM (SKELETON_ROM)"""

    name = "rom"

    def __init__(
        self,
        device,
        slot: int,
        reference: Sequence[int] | np.ndarray | None = None,
        settings: SettingsRom | None = None,
    ) -> None:
        """:param device: Device with InterfaceRunner interface
        :param slot: Slot of the ROM in the test environment
        :param reference: Content of the ROM. Without it, only the repetitions are compared
        :param settings: Settings of the case (default: default_settings())
        """
        super().__init__(device, slot, settings)
        self._reference = reference

    def default_settings(self) -> SettingsRom:
        return SettingsRom(num_repetitions=2)

    def measure(self) -> dict:
        data_out = [
            self.device.read_data(
                self.header.num_outputs, bitwidth=self.header.bitwidth_output
            )
            for _ in range(self.settings.num_repetitions)
        ]
        result = {"data_out": np.array(data_out)}
        if self._reference is None:
            return result
        # The ROM is read as unsigned values. The header contains at most 4095 values
        codes = np.asarray(self._reference) % 2**self.header.bitwidth_output
        return result | {"data_ref": codes[None, : self.header.num_outputs]}

    def check(self, result: dict) -> bool:
        expected = result.get("data_ref", result["data_out"][:1])
        return expected.shape[1] == result["data_out"].shape[1] and bool(
            np.all(result["data_out"] == expected)
        )

    def plot(self, result: dict, path: Path, block_plot: bool) -> None:
        _plot_values(result, "rom", path, block_plot)


def _to_rows(values: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    rows = np.asarray(values)
    if rows.ndim < 2:
        raise ValueError("One row of values for each run is needed")
    if not np.array_equal(rows, rows.astype(np.int64)):
        raise ValueError("The integer values (codes) of the design are needed")
    return rows.reshape(len(rows), -1).astype(np.int64)


def _plot_values(result: dict, name: str, path: Path, block_plot: bool) -> None:
    plt.figure()
    if "data_ref" in result:
        plt.plot(
            result["data_ref"].flatten(),
            marker="o",
            linestyle="None",
            color=get_plot_color(0),
            label="Reference",
        )
    plt.plot(
        result["data_out"].flatten(),
        marker=".",
        linestyle="None",
        color=get_plot_color(1),
        label="Device",
    )
    plt.xlabel("Number of the value")
    plt.ylabel("Value")
    plt.grid()
    plt.legend()
    plt.tight_layout(pad=0.5)
    save_figure(plt, path.as_posix(), name)
    if block_plot:
        plt.show(block=True)
