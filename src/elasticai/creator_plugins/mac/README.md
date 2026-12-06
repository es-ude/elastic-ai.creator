# Verilog MAC

This plugin provides different math operations implemented in Verilog:

- Computing Core for Multiply and Accumulate Operator (MAC_CORE, type mac_core)
- Computing Core with sequential multipliers (MAC_CORE_SEQ, type mac_core_seq, needs the Booth multiplier `mult_booth_signed`, ceil(BITWIDTH / 2) clock cycles per step with handshake `RDY`)
- Unsigned to Signed Integer Converter (UINT_TO_INT)