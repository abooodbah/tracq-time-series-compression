# Stored formats

`tracq/lattice.py` writes and reads the container (`_pack`, `_unpack`). N is the
number of variables and W the number of time steps.

## TRACQ container

One Zstandard frame (RFC 8878). The decompressed payload is little-endian.

| Offset (bytes) | Size (bytes) | Type | Field |
|---|---|---|---|
| 0 | 4 | uint32 | H, length of the JSON header |
| 4 | 8 | uint64 | G, number of grid cells, N × (W − 1) |
| 12 | 8 | uint64 | E, number of escapes |
| 20 | H | UTF-8 JSON | Header |
| 20 + H | G | uint8 | Grid, row-major, rows in stored order |
| 20 + H + G | 4E | uint32 | Escape positions (flat index into the grid) |
| 20 + H + G + 4E | 8E | int64 | Escape values (exact residuals) |

Header fields:

| Field | Content |
|---|---|
| `codec`, `version` | `"tracq2-lattice"`, 1 |
| `n_vars`, `n_time` | N and W |
| `mode` | `"abs"` (linear) or `"rel"` (arcsinh) |
| `eps` | User tolerance ε |
| `tau` | Dead-zone parameter; 0 in every reported result |
| `q` | Lattice step per row, float64, in stored row order |
| `s` | Arcsinh scale per row (arcsinh mode only), in stored row order |
| `m0` | First lattice index of each row |
| `pred` | Predictor per row: 0 = P1, 1 = P2, 2 = PS (seasonal lag), 3 = PL (previous row) |
| `lags` | Seasonal lag per row (1 unless `pred` = 2) |
| `order` | Row permutation applied before encoding |
| `var_names` | Optional channel names |

Pixel codes 2 to 254 hold residuals −126 to +126 (residual + 128). Code 255 marks
an escape, whose exact residual is in the escape dictionary at the same flat
position. Codes 0 and 1 are unused.

## PNG view

The same uint8 grid as an 8-bit grayscale PNG (rows are variables, columns are
time steps), DEFLATE level 6, with the JSON header in a tEXt chunk. Escaped cells
show code 255, so exact reconstruction reads the container.
