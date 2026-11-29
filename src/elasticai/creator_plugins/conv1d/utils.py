from pathlib import Path
from typing import Any

from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator_plugins.mac.utils import load_and_plugin as load_and_plugin_mac


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
    path2shared: str | Path | None = None,
) -> None:
    """Writes the convolution layer together with its MAC core and multiplier.

    Loading the mac package adds the static file mac_core.v.

    :param path2shared: Folder for the MAC core and the multiplier, which are the
        same for all layers (default: path2save)
    """
    load_and_plugin_mac(
        type=type,
        id=id,
        params={"STRIDE": 1} | params,
        packages=packages,
        path2save=path2save,
    )
    load_and_plugin_mac(
        type="mult_dsp_signed",
        id="",
        params={"BITWIDTH": params["BITWIDTH"]},
        packages=["multipliers", "mac"],
        path2save=path2save if path2shared is None else path2shared,
    )
