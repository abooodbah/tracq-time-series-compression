"""The Numba fast path (tracq/lattice_numba.py) must give the same bytes and the
same floats as the NumPy reference (tracq/lattice.py, predictors='p1').

Every case compares, against lattice.encode(..., predictors='p1', tau=0.0):
  blob == blob, grid (values, dtype, shape) and header (values, key order);
and, against lattice.decode(blob): the decoded array byte for byte
(x.tobytes(), so -0.0 vs 0.0 or a different NaN payload would also fail),
its shape and dtype, and the returned header.
"""

import os

import numpy as np
import pytest

pytest.importorskip("numba")

from tracq import lattice  # noqa: E402
from tracq.lattice_numba import decode_fast, encode_fast  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data", "processed")
# Files and step limit as in scripts/realworld_benchmark.py DATASETS (max_steps 5000)
UCI_FILES = ["uci_air_quality.csv", "uci_appliances_energy.csv", "uci_metro_traffic.csv"]
MAX_STEPS = 5000
EPS = [1e-2, 1e-3, 1e-4]
MODES = ["abs", "rel"]


def _outcome(fn):
    try:
        return "ok", fn()
    except Exception as e:  # noqa: BLE001 - error parity is the point
        return "err", (type(e), str(e))


def _assert_bit_identical(a, b):
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert np.array_equal(a, b)
    assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def check_same(data, eps=1e-3, mode="abs", zstd_level=1, rel_scale=None, var_names=None):
    """Assert identical encode output and decode output; return the n of escapes."""
    ref = _outcome(lambda: lattice.encode(data, eps=eps, mode=mode, predictors="p1", tau=0.0,
                                          rel_scale=rel_scale, zstd_level=zstd_level,
                                          var_names=var_names))
    fast = _outcome(lambda: encode_fast(data, eps=eps, mode=mode, zstd_level=zstd_level,
                                        rel_scale=rel_scale, var_names=var_names))
    assert ref[0] == fast[0], (ref, fast)
    if ref[0] == "err":
        assert ref[1] == fast[1]
        return None
    b0, g0, h0 = ref[1]
    b1, g1, h1 = fast[1]
    assert b0 == b1
    _assert_bit_identical(g0, g1)
    assert h0 == h1
    assert list(h0) == list(h1)

    x0, hd0 = lattice.decode(b0)
    x1, hd1 = decode_fast(b1)
    _assert_bit_identical(x0, x1)
    assert hd0 == hd1
    return int(lattice._unpack(b0)[2].size)


def _mixed(n_vars=6, n_time=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_time)
    return np.array([
        1000 + np.cumsum(rng.normal(0, 1.0, n_time)),
        50 * np.sin(2 * np.pi * t / 200) + rng.normal(0, 0.5, n_time),
        np.full(n_time, 42.0),
        rng.laplace(0, 2.0, n_time),
        1e-3 * np.cumsum(rng.normal(0, 1, n_time)),
        1e4 + 1e3 * np.sin(2 * np.pi * t / 500) + rng.normal(0, 20, n_time),
    ])[:n_vars]


def _uci(fname):
    pd = pytest.importorskip("pandas")
    path = os.path.join(DATA, fname)
    if not os.path.exists(path):
        pytest.skip(f"{fname} not present")
    # read exactly as scripts/repeat_bench.py does
    data = pd.read_csv(path, header=None).values.T.astype(np.float64)
    data = np.where(np.isfinite(data), data, 0.0)[:, :MAX_STEPS]
    return np.ascontiguousarray(data)


# ---------------------------------------------------------------- modes x eps

@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("eps", EPS)
def test_mixed_modes_eps(mode, eps):
    check_same(_mixed(), eps=eps, mode=mode)


@pytest.mark.parametrize("zstd_level", [1, 19])
@pytest.mark.parametrize("mode", MODES)
def test_zstd_levels(zstd_level, mode):
    check_same(_mixed(), eps=1e-3, mode=mode, zstd_level=zstd_level)


# ---------------------------------------------------------------- real data

@pytest.mark.parametrize("fname", UCI_FILES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("eps", EPS)
def test_uci(fname, mode, eps):
    check_same(_uci(fname), eps=eps, mode=mode)


@pytest.mark.parametrize("fname", UCI_FILES)
def test_uci_zstd19(fname):
    check_same(_uci(fname), eps=1e-3, mode="abs", zstd_level=19)


@pytest.fixture(scope="module")
def electricity():
    path = os.path.join(DATA, "electricity.npy")
    if not os.path.exists(path):
        pytest.skip("electricity.npy not present")
    e = np.load(path)
    # stored as (370 clients, 10000 steps): rows are the variables already
    assert e.shape == (370, 10000)
    return np.ascontiguousarray(e.astype(np.float64))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("eps", EPS)
def test_electricity(electricity, mode, eps):
    check_same(electricity, eps=eps, mode=mode)


# ---------------------------------------------------------------- escapes

def test_heavy_tail_many_escapes():
    h = np.cumsum(np.random.default_rng(1).standard_t(1.2, (8, 20000)), axis=1)
    n_esc = {}
    for mode in MODES:
        for eps in EPS:
            n_esc[(mode, eps)] = check_same(h, eps=eps, mode=mode)
    assert n_esc[("rel", 1e-4)] > 1000
    assert n_esc[("abs", 1e-4)] > 100


def test_spikes_escape_values():
    rng = np.random.default_rng(2)
    data = np.cumsum(rng.normal(0, 1, (2, 2000)), axis=1)
    data[0, 500] += 1e6
    data[0, 1500] -= 5e5
    data[1, 1] += 3e5          # escape at the very start of a row
    data[1, -1] -= 3e5         # escape at the very end of the grid
    for mode in MODES:
        assert check_same(data, eps=1e-4, mode=mode) >= 4


def test_round_half_to_even_ties():
    # range 4 and eps 1/8 give q = 1 exactly, so y/q hits .5 ties, at t = 0
    # (m0) and inside the time loop; half-up rounding would give m0 = 1
    x = np.array([[0.5, -2.0, -1.5, -0.5, 0.5, 1.5, 2.0, 1.5, 0.5, -0.5, -1.5, 2.0]])
    assert lattice._derive_steps(x, "abs", 0.125, np.ones(1))[0] == 1.0
    check_same(x, eps=0.125, mode="abs")
    _, grid, h = encode_fast(x, eps=0.125, mode="abs")
    assert h["m0"] == [0]
    # m = [0, -2, -2, 0, 0, 2, 2, 2, 0, 0, -2, 2] -> diffs + 128
    assert grid.tolist() == [[126, 128, 130, 128, 130, 128, 128, 126, 128, 126, 132]]


# ---------------------------------------------------------------- non-finite / degenerate channels

def test_nan_inf_input():
    data = _mixed(n_vars=5, n_time=500)
    data[0, 10:20] = np.nan
    data[1, 100] = np.inf
    data[2, :3] = np.nan       # leading NaNs (back-filled from first finite value)
    data[3, :] = np.nan        # all-NaN row becomes zeros
    data[4, -5:] = -np.inf
    for mode in MODES:
        check_same(data, eps=1e-3, mode=mode)


@pytest.mark.parametrize("mode", MODES)
def test_constant_and_all_zero_channels(mode):
    rng = np.random.default_rng(3)
    data = np.array([
        rng.normal(0, 1, 1000),
        np.zeros(1000),
        np.full(1000, -7.5),
        np.full(1000, 1e6),
    ])
    for eps in EPS:
        check_same(data, eps=eps, mode=mode)
    check_same(np.zeros((1, 1000)), eps=1e-3, mode=mode)


@pytest.mark.parametrize("mode", MODES)
def test_one_dimensional_input(mode):
    x = np.cumsum(np.random.default_rng(4).normal(0, 1, 777))
    check_same(x, eps=1e-3, mode=mode)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n_time", [0, 1, 2])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_short_series(mode, n_time):
    # n_time 1 and 2 encode in the reference; n_time 0 raises (ValueError in
    # abs mode, IndexError in rel mode) and the fast path must raise the same
    data = np.array([[5.0, 9.0], [7.0, -3.0], [0.0, 0.0]])[:, :n_time]
    check_same(data, eps=1e-3, mode=mode)
    check_same(data[0], eps=1e-3, mode=mode)


@pytest.mark.parametrize("mode", MODES)
def test_no_variables(mode):
    check_same(np.zeros((0, 5)), eps=1e-3, mode=mode)


def test_bad_shapes_raise_like_reference():
    check_same(np.float64(3.0))
    check_same(np.zeros((2, 2, 2)))
    check_same(np.zeros(0))


# ---------------------------------------------------------------- options and layouts

def test_rel_scale_var_names_and_layouts():
    data = _mixed(n_vars=4, n_time=1500)
    check_same(data, eps=1e-3, mode="rel", rel_scale=np.array([1.0, 0.5, 2.0, 1e-3]))
    check_same(data, eps=1e-3, mode="abs", var_names=["a", "b", "c", "d"])
    check_same(np.asfortranarray(data), eps=1e-3, mode="abs")
    check_same(data[:, ::3], eps=1e-3, mode="rel")
    check_same(data.astype(np.float32), eps=1e-3, mode="abs")
    check_same(data.tolist(), eps=1e-3, mode="abs")


def test_eps_zero_matches_reference():
    # q = 0: both paths divide by zero the NumPy way (no exception)
    with np.errstate(all="ignore"):
        check_same(np.cumsum(np.ones((2, 20)), axis=1), eps=0.0, mode="abs")


# ---------------------------------------------------------------- decode_fast on other containers

def _assert_decode_same(blob):
    x0, h0 = lattice.decode(blob)
    x1, h1 = decode_fast(blob)
    _assert_bit_identical(x0, x1)
    assert h0 == h1


def test_decode_fast_falls_back_on_bank_containers():
    t = np.arange(4000)
    row = 100 + 10 * np.sin(2 * np.pi * t / 167)
    data = np.vstack([row, np.random.default_rng(4).normal(0, 1, 4000), _mixed(n_vars=4, n_time=4000)])
    for mode in MODES:
        blob, _, header = lattice.encode(data, eps=1e-3, mode=mode, predictors="bank")
        assert any(p != lattice.PRED_P1 for p in header["pred"])
        _assert_decode_same(blob)


def test_decode_fast_all_p1_with_row_order():
    # an all-P1 container whose rows are stored in a non-identity order
    data = _mixed(n_vars=5, n_time=800)
    blob, grid, header = lattice.encode(data, eps=1e-3, mode="rel", predictors="p1")
    _, _, esc_pos, esc_val = lattice._unpack(blob)
    h = dict(header)
    h["order"] = [3, 0, 4, 1, 2]
    _assert_decode_same(lattice._pack(h, grid, esc_pos, esc_val, level=1))


def test_decode_fast_deadzone_p1_container():
    rng = np.random.default_rng(5)
    data = (100 + np.cumsum(rng.normal(0, 0.01, (3, 5000)), axis=1))
    blob, _, header = lattice.encode(data, eps=1e-3, mode="abs", predictors="p1", tau=1.5)
    assert header["tau"] == 1.5
    _assert_decode_same(blob)


def test_decode_fast_unsorted_escapes_fall_back():
    data = np.cumsum(np.random.default_rng(6).normal(0, 1, (2, 300)), axis=1)
    data[0, 50] += 1e6
    data[1, 200] -= 1e6
    blob, grid, header = lattice.encode(data, eps=1e-4, mode="abs", predictors="p1")
    _, _, esc_pos, esc_val = lattice._unpack(blob)
    assert esc_pos.size >= 4
    rev = lattice._pack(header, grid, esc_pos[::-1].copy(), esc_val[::-1].copy(), level=1)
    _assert_decode_same(rev)
