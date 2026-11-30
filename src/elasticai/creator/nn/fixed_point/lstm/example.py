from elasticai.creator.file_generation import find_project_root
from elasticai.creator.file_generation.on_disk_path import OnDiskPath
from elasticai.creator.nn.fixed_point import Linear
from elasticai.creator.nn.fixed_point.lstm.layer import (
    FixedPointLSTMWithHardActivations,
    LSTMNetwork,
)
from elasticai.creator.vhdl.system_integrations.firmware_env5 import LSTMFirmwareENv5

if __name__ == "__main__":
    hidden_size = 20
    total_bits = 8
    frac_bits = 4
    model = LSTMNetwork(
        [
            FixedPointLSTMWithHardActivations(
                total_bits=total_bits,
                frac_bits=frac_bits,
                input_size=1,
                hidden_size=hidden_size,
                bias=True,
            ),
            Linear(
                total_bits=total_bits,
                frac_bits=frac_bits,
                in_features=hidden_size,
                out_features=1,
                bias=True,
            ),
        ]
    )
    destination = OnDiskPath("build", parent=find_project_root().as_posix())
    design = model.create_design("lstm_network")
    design.save_to(destination.create_subpath("lstm_network"))

    testbench = model.create_testbench("lstm_network_tb", design)
    testbench.save_to(destination)

    firmware = LSTMFirmwareENv5(design)
    firmware.save_to(destination)
