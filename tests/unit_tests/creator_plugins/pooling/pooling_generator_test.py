import pytest

from elasticai.creator_plugins.pooling.utils import load_and_plugin

PARAMS = {
    "maxpooling1d": {
        "BITWIDTH_IN": 8,
        "BITWIDTH_OUT": 8,
        "NUM_INPUTS": 4,
        "NUM_CHANNELS": 1,
        "KERNEL_SIZE": 2,
    },
    "avgpooling1d": {
        "BITWIDTH_IN": 8,
        "BITWIDTH_OUT": 8,
        "NUM_INPUTS": 4,
        "NUM_CHANNELS": 1,
        "Z_X": 0,
        "Z_Y": 0,
        "M_Q": 1,
        "M_Q_SHIFT": 2,
    },
    "flatten1d": {
        "BITWIDTH_IN": 8,
        "BITWIDTH_OUT": 8,
        "NUM_INPUTS": 4,
        "NUM_CHANNELS": 2,
    },
    "argmax": {"BITWIDTH_IN": 8, "BITWIDTH_OUT": 4, "NUM_INPUTS": 10},
}


@pytest.mark.parametrize(
    "type, name, value, match",
    [
        ("maxpooling1d", "BITWIDTH_OUT", 9, "must not be larger"),
        ("maxpooling1d", "KERNEL_SIZE", 0, "KERNEL_SIZE"),
        ("maxpooling1d", "KERNEL_SIZE", 5, "KERNEL_SIZE"),
        ("avgpooling1d", "Z_X", 128, "Z_X"),
        ("avgpooling1d", "Z_Y", -129, "Z_Y"),
        ("avgpooling1d", "M_Q", -1, "M_Q"),
        ("avgpooling1d", "M_Q_SHIFT", -1, "M_Q_SHIFT"),
        ("avgpooling1d", "NUM_INPUTS", 0, "NUM_INPUTS"),
        ("flatten1d", "BITWIDTH_OUT", 9, "must not be larger"),
        ("argmax", "BITWIDTH_OUT", 3, "at least 4"),
    ],
)
def test_generator_rejects_invalid_parameters(
    tmp_path, type: str, name: str, value: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_and_plugin(
            type=type,
            id="invalid",
            params=PARAMS[type] | {name: value},
            packages=["pooling"],
            path2save=tmp_path,
        )
