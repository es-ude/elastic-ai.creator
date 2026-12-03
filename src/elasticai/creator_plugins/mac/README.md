# Verilog MAC

This plugin provides different math operations implemented in Verilog:

- Computing Core for Multiply and Accumulate Operator (MAC_CORE)
- Computing Core with sequential multipliers (MAC_CORE_SEQ, needs the Booth multiplier `mult_booth_signed`, ceil(BITWIDTH / 2) clock cycles per step with handshake `RDY`)
- MAC Operator for BRAM applications (MAC_BRAM)
- MAC Operator for callable array applications (MAC_ARRAY)
- Unsigned to Signed Integer Converter (UINT_TO_INT)