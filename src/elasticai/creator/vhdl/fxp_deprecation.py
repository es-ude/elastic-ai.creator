import warnings


def warn_fxp_vhdl_deprecated(design_name: str) -> None:
    """Warns that the VHDL design of a fixed-point layer is deprecated."""
    warnings.warn(
        f"Building VHDL for '{design_name}': the VHDL fixed-point layers are "
        "deprecated and will be replaced by their Verilog variants in the future. "
        "The Verilog variants are still experimental.",
        FutureWarning,
        stacklevel=3,
    )
