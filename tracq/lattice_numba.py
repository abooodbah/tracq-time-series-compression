"""
Compiled (Numba) fast path for the TRACQ-2 lattice codec, P1 predictor only.

encode_fast(data, ...) returns the same (blob, grid, header) as
    lattice.encode(data, eps, mode, predictors="p1", tau=0.0, rel_scale, zstd_level, var_names)
and decode_fast(blob) returns the same (x, header) as lattice.decode(blob),
byte for byte and bit for bit (tests/test_lattice_numba.py).

Only the two integer loops are compiled:
  encode kernel  m = rint(y / q), m0 = m[:, 0], k = diff(m) along time,
                 grid = k + 128 where |k| <= RMAX else ESCAPE, plus the escape
                 positions (flat row-major index into the n_vars x (n_time-1)
                 grid, ascending, as np.flatnonzero gives them) and values.
  decode kernel  residual = grid - 128 with escapes patched in, running sum
                 from m0, y = float64(m) * q.
Both kernels are single-threaded, with fastmath and parallel off, and use
NumPy's floating-point error model (x / 0 gives inf instead of raising, as
in lattice.encode when eps = 0). Everything
else (forward fill, rel-mode scale, step derivation, the arcsinh/sinh
transforms, the JSON header, the container layout and Zstandard) is the
NumPy code of tracq/lattice.py, imported where it is a function and copied
line for line where it is inline in lattice.encode.
"""

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from numba import njit

from . import lattice
from .lattice import ESCAPE, PRED_P1, RMAX


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------

@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _p1_encode_kernel(y, q):
    """y: (n_vars, n_time) float64, n_time >= 1; q: (n_vars,) float64.

    Returns m0 (int64), grid (uint8, n_vars x (n_time-1)), escape positions
    (uint32, ascending flat index into grid) and escape values (int64).
    np.rint rounds half to even, as np.round does in lattice.encode.
    """
    n_vars, n_time = y.shape
    nt1 = n_time - 1
    m0 = np.empty(n_vars, np.int64)
    grid = np.empty((n_vars, nt1), np.uint8)
    n_esc = 0
    for i in range(n_vars):
        qi = q[i]
        prev = np.int64(np.rint(y[i, 0] / qi))
        m0[i] = prev
        for t in range(1, n_time):
            cur = np.int64(np.rint(y[i, t] / qi))
            k = cur - prev
            prev = cur
            if k >= -RMAX and k <= RMAX:
                grid[i, t - 1] = k + 128
            else:
                grid[i, t - 1] = ESCAPE
                n_esc += 1
    esc_pos = np.empty(n_esc, np.uint32)
    esc_val = np.empty(n_esc, np.int64)
    if n_esc > 0:
        # inline pixels are at most RMAX + 128 = 254, so 255 marks exactly the escapes
        j = 0
        for i in range(n_vars):
            qi = q[i]
            base = i * nt1
            for t in range(1, n_time):
                if grid[i, t - 1] == ESCAPE:
                    esc_pos[j] = base + (t - 1)
                    esc_val[j] = np.int64(np.rint(y[i, t] / qi)) - np.int64(np.rint(y[i, t - 1] / qi))
                    j += 1
    return m0, grid, esc_pos, esc_val


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _p1_decode_kernel(grid, m0, q, esc_pos, esc_val, n_time):
    """Inverse of _p1_encode_kernel. esc_pos must be strictly ascending and
    inside the grid (decode_fast checks this). An escape position overrides
    the grid value whatever it is, as residual.ravel()[esc_pos] = esc_val
    does in lattice.decode. Returns y = float64(m) * q, (n_vars, n_time)."""
    n_vars = m0.shape[0]
    nt1 = n_time - 1
    y = np.empty((n_vars, n_time), np.float64)
    n_esc = esc_pos.shape[0]
    j = 0
    nxt = np.int64(-1)
    if n_esc > 0:
        nxt = np.int64(esc_pos[0])
    for i in range(n_vars):
        qi = q[i]
        m = m0[i]
        y[i, 0] = np.float64(m) * qi
        base = i * nt1
        for t in range(nt1):
            if base + t == nxt:
                r = esc_val[j]
                j += 1
                if j < n_esc:
                    nxt = np.int64(esc_pos[j])
                else:
                    nxt = np.int64(-1)
            else:
                r = np.int64(grid[i, t]) - 128
            m += r
            y[i, t + 1] = np.float64(m) * qi
    return y


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------

def encode_fast(
    data: Any,
    eps: float = 1e-3,
    mode: str = "abs",
    zstd_level: int = 1,
    rel_scale: Optional[np.ndarray] = None,
    var_names: Optional[Sequence[str]] = None,
) -> Tuple[bytes, np.ndarray, Dict[str, Any]]:
    """Same output as lattice.encode(data, eps, mode, predictors='p1', tau=0.0,
    rel_scale, zstd_level, var_names)."""
    if not lattice.HAS_ZSTD:
        raise RuntimeError("zstandard is required for the TRACQ-2 lattice codec")
    x = np.asarray(data, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    n_vars, n_time = x.shape
    if n_time < 1:
        # degenerate input: let the reference produce its result or its error
        return lattice.encode(data, eps=eps, mode=mode, predictors="p1", tau=0.0,
                              rel_scale=rel_scale, zstd_level=zstd_level, var_names=var_names)

    # Non-finite values: forward-fill (copied from lattice.encode)
    if not np.isfinite(x).all():
        x = x.copy()
        for i in range(n_vars):
            row = x[i]
            bad = ~np.isfinite(row)
            if bad.all():
                x[i] = 0.0
                continue
            if bad[0]:
                row[0] = row[~bad][0]
                bad = ~np.isfinite(row)
            idx = np.where(~bad, np.arange(n_time), 0)
            np.maximum.accumulate(idx, out=idx)
            x[i] = row[idx]

    # rel-mode scale (copied from lattice.encode)
    if mode == "rel":
        if rel_scale is None:
            med = np.median(np.abs(x), axis=1)
            s = np.maximum(0.01 * med, 1e-12)
            s = np.where(med <= 0, np.maximum(np.std(x, axis=1) * 0.01, 1e-12), s)
        else:
            s = np.asarray(rel_scale, dtype=np.float64)
    else:
        s = np.ones(n_vars)

    q = lattice._derive_steps(x, mode, eps, s)
    y = lattice._forward_transform(x, mode, s)

    m0, grid, esc_pos, esc_val = _p1_encode_kernel(
        np.ascontiguousarray(y, dtype=np.float64), np.ascontiguousarray(q, dtype=np.float64))

    pred = np.zeros(n_vars, dtype=np.int64)
    lags = np.ones(n_vars, dtype=np.int64)
    order = np.arange(n_vars)
    header = {
        "codec": "tracq2-lattice",
        "version": 1,
        "n_vars": int(n_vars),
        "n_time": int(n_time),
        "mode": mode,
        "eps": float(eps),
        "tau": float(0.0),
        "q": q.tolist(),
        "s": s[order].tolist() if mode == "rel" else None,
        "m0": m0.tolist(),
        "pred": pred.tolist(),
        "lags": lags.tolist(),
        "order": order.tolist(),
        "var_names": list(var_names) if var_names is not None else None,
    }
    header["q"] = q[order].tolist()

    blob = lattice._pack(header, grid, esc_pos, esc_val, level=zstd_level)
    return blob, grid, header


def decode_fast(blob: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Same output as lattice.decode(blob). Containers that are not all-P1, or
    whose escape list is not strictly ascending inside the grid, go to
    lattice.decode."""
    header, grid, esc_pos, esc_val = lattice._unpack(blob)
    n_vars = int(header["n_vars"])
    n_time = int(header["n_time"])
    pred = np.asarray(header["pred"], dtype=np.int64)
    if (n_time < 1 or pred.shape != (n_vars,) or np.any(pred != PRED_P1)
            or grid.shape != (n_vars, n_time - 1)):
        return lattice.decode(blob)
    if esc_pos.size:
        p = esc_pos.astype(np.int64)
        if int(p[-1]) >= grid.size or (p.size > 1 and np.any(p[1:] <= p[:-1])):
            return lattice.decode(blob)

    mode = header["mode"]
    q = np.asarray(header["q"], dtype=np.float64)
    m0 = np.asarray(header["m0"], dtype=np.int64)
    order = np.asarray(header["order"], dtype=np.int64)

    y = _p1_decode_kernel(grid, m0, q, esc_pos, esc_val, n_time)
    if mode == "rel":
        s = np.asarray(header["s"], dtype=np.float64)
        x = lattice._inverse_transform(y, "rel", s)
    else:
        x = y

    # undo correlation ordering, as lattice.decode does
    inv = np.argsort(order)
    return x[inv], header
