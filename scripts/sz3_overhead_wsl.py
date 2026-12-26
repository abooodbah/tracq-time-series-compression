#!/usr/bin/env python3
"""Size of the SZ3 payload versus the whole HDF5 file it sits in (revision,
R1 3.2). The paper's SZ3 sizes are whole-file sizes; this records, for the
same dense tolerance grid and datasets, the dataset storage size reported by
HDF5 (the compressed SZ3 chunk) next to the file size.
Output: paper_results/lattice/revision/sz3_overhead.json
"""
import json, os, sys, tempfile
import numpy as np, h5py, hdf5plugin
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sz3_dense_sweep import TOLS, load_uci, load_metropt, PROJECT_ROOT
ds = {"air_quality": load_uci("uci_air_quality.csv"), "appliances": load_uci("uci_appliances_energy.csv"),
      "metro_traffic": load_uci("uci_metro_traffic.csv"), "metropt3": load_metropt()}
el = os.path.join(PROJECT_ROOT, "data", "processed", "electricity.npy")
if os.path.exists(el):
    ds["electricity"] = np.load(el)
out = {}
with tempfile.TemporaryDirectory() as tmp:
    p = os.path.join(tmp, "a.h5")
    for name, d in ds.items():
        d = np.ascontiguousarray(d); rows = []
        for tol in TOLS:
            with h5py.File(p, "w") as f:
                dset = f.create_dataset("d", data=d, chunks=d.shape, **hdf5plugin.SZ3(absolute=float(tol)))
                f.flush(); storage = dset.id.get_storage_size()
            fsize = os.path.getsize(p)
            rows.append({"tol": float(tol), "file_bytes": fsize, "payload_bytes": int(storage),
                         "overhead_bytes": fsize - int(storage), "nbytes": d.nbytes})
        out[name] = rows
        print(name, "overhead bytes", sorted({r["overhead_bytes"] for r in rows}), "smallest file", min(r["file_bytes"] for r in rows), flush=True)
json.dump(out, open(os.path.join(PROJECT_ROOT, "paper_results", "lattice", "revision", "sz3_overhead.json"), "w"), indent=1)
