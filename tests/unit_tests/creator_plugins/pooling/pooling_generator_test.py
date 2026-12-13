import pytest

from elasticai.creator_plugins.pooling.utils import load_and_plugin

PARAMS = {
    "flatten1d": {
        "BITWIDTH_IN": 8,
        "BITWIDTH_OUT": 8,
        "NUM_INPUTS": 4,
        "NUM_CHANNELS": 2,
    },
    "argmax": {"BITWIDTH": 8, "BITWIDTH_OUT": 4, "SIZE_INPUT": 10},
    "maxpooling1d": {
        "BITWIDTH": 8,
        "NUM_INPUTS": 10,
        "NUM_CHANNELS": 2,
        "KERNEL_SIZE": 3,
        "STRIDE": 2,
    },
    "avgpooling1d": {
        "BITWIDTH": 8,
        "NUM_INPUTS": 10,
        "NUM_CHANNELS": 2,
        "KERNEL_SIZE": 4,
        "STRIDE": 3,
    },
}


@pytest.mark.parametrize(
    "type, name, value, match",
    [
        ("flatten1d", "BITWIDTH_OUT", 9, "must not be larger"),
        ("argmax", "BITWIDTH_OUT", 3, "at least 4"),
        ("maxpooling1d", "KERNEL_SIZE", 11, "between 1 and NUM_INPUTS"),
        ("maxpooling1d", "KERNEL_SIZE", 0, "between 1 and NUM_INPUTS"),
        ("maxpooling1d", "STRIDE", 0, "at least 1"),
        ("avgpooling1d", "KERNEL_SIZE", 3, "power of two"),
        ("avgpooling1d", "STRIDE", 0, "at least 1"),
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


@pytest.mark.parametrize("type", ["maxpooling1d", "avgpooling1d"])
def test_generator_writes_a_module_with_the_given_sizes(tmp_path, type: str) -> None:
    load_and_plugin(
        type=type,
        id="1",
        params=PARAMS[type],
        packages=["pooling"],
        path2save=tmp_path,
    )

    code = (tmp_path / f"{type}_1.v").read_text()
    assert f"module {type.upper()}_1" in code
    assert f"parameter integer KERNEL_SIZE = {PARAMS[type]['KERNEL_SIZE']}" in code
    assert f"parameter integer STRIDE = {PARAMS[type]['STRIDE']}" in code
