"""Parquet (pyarrow 15) rows for Table V.

Lossless. One float64 column per variable (names v0..vN-1), written with
pyarrow.parquet.write_table to an in-memory buffer; bytes = the whole file
(header, schema, column chunks, footer). Writer settings are pyarrow defaults
except `compression` (and `compression_level` for zstd 19):
  none, snappy, zstd (pyarrow default level), zstd level 19.
Round trip: the file is read back from the same bytes and compared bit for bit.

Reconciliation only: the stored realworld_benchmark.py Parquet row used
pandas DataFrame.to_parquet (pyarrow engine, snappy, pandas metadata, integer
column names); that call is repeated here on an in-memory buffer.

Metro Traffic is also run on the zero-offset input that realworld_benchmark.py
used for the stored Gzip, Delta+Zstd and ZFP rows.

Writes paper_results/lattice/revision/v14/D_PARQUET_PLA/parquet_table5.json.
Usage: python scripts/v14_d_parquet.py [--tiny]
"""

import io
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v14_d_table5_common as C  # noqa: E402

SETTINGS = [
    ("none", dict(compression="none")),
    ("snappy", dict(compression="snappy")),
    ("zstd_default", dict(compression="zstd")),
    ("zstd_19", dict(compression="zstd", compression_level=19)),
]


def write_pyarrow(x, kw):
    table = pa.table({"v%d" % i: pa.array(x[i], type=pa.float64()) for i in range(x.shape[0])})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, **kw)
    return sink.getvalue().to_pybytes()


def read_pyarrow(blob, n_vars):
    t = pq.read_table(pa.BufferReader(blob))
    assert t.num_columns == n_vars
    for i in range(n_vars):
        assert t.schema.field(i).type == pa.float64()
    return np.vstack([t.column("v%d" % i).to_numpy() for i in range(n_vars)])


def write_pandas_default(x):
    buf = io.BytesIO()
    pd.DataFrame(x.T).to_parquet(buf, index=False)
    return buf.getvalue()


def run_one(x):
    res = {}
    for name, kw in SETTINGS:
        blob = write_pyarrow(x, kw)
        recon = read_pyarrow(blob, x.shape[0])
        bit_exact = recon.dtype == np.float64 and recon.tobytes() == x.tobytes()
        m = C.metrics(x, recon)
        res[name] = {"writer_kwargs": kw, "bytes": len(blob), "factor": x.nbytes / len(blob),
                     "bit_exact_round_trip": bool(bit_exact), **m}
    blob = write_pandas_default(x)
    back = pd.read_parquet(io.BytesIO(blob)).values.T.astype(np.float64)
    res["pandas_default_reconciliation"] = {
        "call": "pd.DataFrame(x.T).to_parquet(BytesIO, index=False)",
        "bytes": len(blob), "factor": x.nbytes / len(blob),
        "bit_exact_round_trip": bool(back.tobytes() == x.tobytes())}
    return res


def main():
    tiny = "--tiny" in sys.argv
    out = {
        "versions": {"pyarrow": pa.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "pyarrow_zstd_default_level": pa.Codec.default_compression_level("zstd"),
        "pyarrow_zstd_max_level": pa.Codec.maximum_compression_level("zstd"),
        "writer_defaults_note": "pq.write_table defaults otherwise (use_dictionary=True, "
                                "write_statistics=True, format version as pyarrow 15 default)",
        "column_layout": "one float64 column per variable, names v0..vN-1, no index",
        "bytes_counted": "whole Parquet file in an in-memory buffer",
        "datasets": {},
    }
    for d in C.DATASETS:
        x = C.load_raw(d)
        if tiny:
            x = np.ascontiguousarray(x[:, :200])
        entry = {"shape": list(x.shape), "nbytes": int(x.nbytes), "raw_input": run_one(x)}
        stored = C.load_json(os.path.join(C.RES, "realworld", d + "_results.json"))["results"]["parquet"]
        entry["stored_realworld_parquet_bytes"] = stored["bytes"]
        entry["stored_source"] = "paper_results/realworld/%s_results.json results.parquet.bytes" % d
        if d == "uci_metro_traffic":
            xo, offs = C.load_offset(d)
            if tiny:
                xo = np.ascontiguousarray(xo[:, :200])
            entry["offset_input"] = run_one(xo)
            entry["offset_input"]["offsets"] = offs.tolist()
            entry["all_zero_channels_raw_0based"] = [i for i in range(x.shape[0]) if np.all(x[i] == 0)]
        out["datasets"][d] = entry
        r = entry["raw_input"]
        print(d, {k: (v["bytes"], round(v["factor"], 3)) for k, v in r.items()},
              "stored pandas:", stored["bytes"])
        assert all(v["bit_exact_round_trip"] for v in r.values())
        assert r["zstd_19"]["bytes"] <= r["zstd_default"]["bytes"]
    name = "parquet_table5_tiny.json" if tiny else "parquet_table5.json"
    print("saved", C.save_json(name, out))


if __name__ == "__main__":
    main()
