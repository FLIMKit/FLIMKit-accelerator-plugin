import ctypes

import numpy as np
import pytest
from scipy.optimize import nnls

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fit_tools import chi2_terms, coates_pileup_correction, estimate_bg
from flimkit.GPU._base import pick_nnls, subset_solvers

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

N_BINS = 128

def basis(taus_bins, n_bins=N_BINS):
    t = np.arange(n_bins, dtype=float)
    cols = []
    for tau in taus_bins:
        col = np.exp(-np.maximum(t - 20.0, 0.0) / tau) * (t >= 20.0)
        cols.append(col / col.sum())
    return np.ascontiguousarray(np.stack(cols, axis=1))

def tvb_profile(n_bins=N_BINS):
    t = np.arange(n_bins, dtype=float)
    p = 1.0 + 0.5 * np.sin(t / 9.0)
    return p / p.sum()

def make_stack(A, amps, bg=3.0, seed=1, tvb=None, tvb_amp=0.0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    mu = np.asarray(amps, dtype=float) @ A.T + bg
    if tvb is not None:
        mu = mu + tvb_amp * tvb[None, :] * A.shape[0]
    return np.ascontiguousarray(rng.poisson(mu).astype(dtype))

def solversFor(A, idx, tvb):
    cols = [A[idx]]
    if tvb is not None:
        cols += [tvb[idx][:, None], np.ones((idx.size, 1))]
    M = np.ascontiguousarray(np.hstack(cols), dtype=np.float64)
    solvers, gram = subset_solvers(M)
    return M, np.ascontiguousarray(solvers), np.ascontiguousarray(gram)

def runNnls(stack, A, pix=None, idx=None, tvb=None, n_sync=0.0, n_sub=None, cuda=None, budget=1 << 28):
    n_rows, n_bins = stack.shape
    pix = np.arange(n_rows, dtype=np.int64) if pix is None else np.asarray(pix, dtype=np.int64)
    idx = np.arange(n_bins, dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    a = np.ascontiguousarray(A[idx], dtype=np.float64)
    M, solvers, gram = solversFor(A, idx, tvb)
    n_cols = M.shape[1]
    if n_sub is None:
        n_sub = solvers.shape[0] // n_cols
    t = np.ascontiguousarray(tvb[idx], dtype=np.float64) if tvb is not None else np.zeros(1)
    n = pix.size
    coeffs = np.zeros((n, n_cols))
    bg = np.zeros(n)
    numerator = np.zeros(n)
    expected = np.zeros(n)
    valid = np.zeros(n, dtype=np.uint8)
    args = [stack.ctypes.data, plugin.DTYPES[stack.dtype], n_bins, pix, n, idx, idx.size,
            a, A.shape[1], t, 1 if tvb is not None else 0, solvers, n_sub, gram, float(n_sync),
            coeffs, bg, numerator, expected, valid]
    if cuda is None:
        rc = lib.flimkit_c_fixed_tau_nnls(*args)
    else:
        rc = cuda.flimkit_cu_fixed_tau_nnls(*(args + [budget]))
    return rc, coeffs, bg, numerator, expected, valid

def cpuFit(row, A, idx, tvb=None, n_sync=0.0):
    # fitters.py:1255-1277, one pixel
    row = row.astype(float)
    if tvb is not None:
        d = coates_pileup_correction(row, n_sync) if n_sync > 0 else row
        M = np.column_stack([A, tvb, np.ones(A.shape[0])])
        c, _ = nnls(M[idx], d[idx])
        return c, float(c[-1]), M[idx] @ c
    b = estimate_bg(row, int(np.argmax(row)))
    d = np.maximum(row - b, 0.0)
    if n_sync > 0:
        d = coates_pileup_correction(d, n_sync)
    c, _ = nnls(A[idx], d[idx])
    return c, b, A[idx] @ c + b

def checkAgainstCpu(stack, A, idx=None, tvb=None, n_sync=0.0, rtol=1e-9, atol=1e-9):
    idx_arr = np.arange(stack.shape[1]) if idx is None else np.asarray(idx)
    rc, coeffs, bg, num, exp_, valid = runNnls(stack, A, idx=idx, tvb=tvb, n_sync=n_sync)
    assert rc == 0
    for p in range(stack.shape[0]):
        c, b, model = cpuFit(stack[p], A, idx_arr, tvb, n_sync)
        assert np.allclose(coeffs[p], c, rtol=rtol, atol=atol), (p, coeffs[p], c)
        assert np.isclose(bg[p], b, rtol=rtol, atol=atol)
        rn, re, rv = chi2_terms(stack[p][idx_arr], model)
        assert np.isclose(num[p], rn, rtol=1e-8, atol=1e-8)
        assert np.isclose(exp_[p], re, rtol=1e-8, atol=1e-8)
        assert bool(valid[p]) == bool(rv)

def test_matches_scipy_nnls_two_components():
    A = basis([4.0, 20.0])
    amps = np.array([[3000.0, 1200.0]] * 25 + [[0.0, 1500.0]] * 25)
    checkAgainstCpu(make_stack(A, amps), A)

def test_matches_scipy_nnls_three_components():
    A = basis([3.0, 15.0, 40.0])
    amps = np.array([[2000.0, 1000.0, 500.0]] * 25 + [[1500.0, 0.0, 800.0]] * 25)
    checkAgainstCpu(make_stack(A, amps, seed=2), A)

def test_matches_pick_nnls():
    A = basis([3.0, 15.0, 40.0])
    stack = make_stack(A, np.array([[2000.0, 300.0, 600.0]] * 40), seed=3)
    rc, coeffs, bg, _, _, _ = runNnls(stack, A)
    assert rc == 0
    fit = np.maximum(stack - bg[:, None], 0.0)
    solvers, gram = subset_solvers(A)
    assert np.allclose(coeffs, pick_nnls(fit @ solvers.T, gram), rtol=1e-12, atol=1e-12)

def test_background_matches_estimate_bg():
    A = basis([4.0, 20.0])
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 30), bg=7.0, seed=4)
    rc, _, bg, _, _, _ = runNnls(stack, A)
    assert rc == 0
    assert np.array_equal(bg, [estimate_bg(r.astype(float), int(np.argmax(r))) for r in stack])

def test_background_uses_full_row_with_window():
    A = basis([4.0, 20.0])
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 30), bg=7.0, seed=5)
    idx = np.arange(40, N_BINS)
    rc, _, bg, _, _, _ = runNnls(stack, A, idx=idx)
    assert rc == 0
    assert np.array_equal(bg, [estimate_bg(r.astype(float), int(np.argmax(r))) for r in stack])
    checkAgainstCpu(stack, A, idx=idx)

def test_coates_matches_flimkit():
    A = basis([4.0, 20.0])
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 20), seed=6)
    n_sync = 50.0 * float(stack.sum(axis=1).max())
    checkAgainstCpu(stack, A, n_sync=n_sync)
    checkAgainstCpu(stack, A, idx=np.arange(25, 110), n_sync=n_sync)

def test_one_component_matches_clamped_projection():
    A = basis([10.0])
    stack = make_stack(A, np.array([[2000.0]] * 20), seed=7)
    rc, coeffs, bg, _, _, _ = runNnls(stack, A)
    assert rc == 0
    fit = np.maximum(stack - bg[:, None], 0.0)
    assert np.allclose(coeffs[:, 0], np.maximum(fit @ np.linalg.pinv(A)[0], 0.0), rtol=1e-12)

def test_near_collinear_basis_matches_scipy():
    A = basis([10.0, 10.5, 40.0])
    stack = make_stack(A, np.array([[1000.0, 1000.0, 400.0]] * 30), seed=8)
    rc, coeffs, _, _, _, _ = runNnls(stack, A)
    assert rc == 0
    assert (coeffs >= 0).all()
    checkAgainstCpu(stack, A, rtol=1e-6, atol=1e-6)

def test_tvb_five_columns_matches_scipy():
    A = basis([3.0, 15.0, 40.0])
    tvb = tvb_profile()
    stack = make_stack(A, np.array([[2000.0, 1000.0, 500.0]] * 30), seed=9, tvb=tvb, tvb_amp=4.0)
    checkAgainstCpu(stack, A, tvb=tvb)
    rc, coeffs, bg, _, _, _ = runNnls(stack, A, tvb=tvb)
    assert np.array_equal(bg, coeffs[:, -1])

def test_tvb_and_pileup_match_scipy():
    A = basis([4.0, 20.0])
    tvb = tvb_profile()
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 20), seed=10, tvb=tvb, tvb_amp=3.0)
    n_sync = 40.0 * float(stack.sum(axis=1).max())
    checkAgainstCpu(stack, A, idx=np.arange(25, 110), tvb=tvb, n_sync=n_sync)

def test_zero_pixel_gives_zero_coeffs():
    A = basis([4.0, 20.0])
    stack = np.zeros((3, N_BINS), dtype=np.float32)
    rc, coeffs, _, _, _, _ = runNnls(stack, A)
    assert rc == 0
    assert (coeffs == 0).all()

def test_too_many_columns_is_refused():
    A = basis([2.0, 4.0, 8.0, 16.0])
    rc = runNnls(np.ones((1, N_BINS), dtype=np.float32), A, tvb=tvb_profile())[0]
    assert rc == -1

def test_wrong_subset_count_is_refused():
    A = basis([4.0, 20.0])
    rc = runNnls(np.ones((1, N_BINS), dtype=np.float32), A, n_sub=2)[0]
    assert rc == -1

def test_pileup_sync_too_small_returns_minus_3():
    A = basis([4.0, 20.0])
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 3), seed=11)
    rc = runNnls(stack, A, n_sync=10.0)[0]
    assert rc == -3

@pytest.mark.parametrize('dtype', ['float32', 'float64', 'uint16', 'uint32'])
def test_every_dtype_gives_identical_results(dtype):
    A = basis([3.0, 15.0, 40.0])
    ref = make_stack(A, np.array([[2000.0, 1000.0, 500.0]] * 20), seed=12)
    out_ref = runNnls(ref, A)
    out = runNnls(np.ascontiguousarray(ref.astype(dtype)), A)
    for x, y in zip(out_ref[1:], out[1:]):
        assert np.array_equal(x, y)

@pytest.mark.parametrize('dtype', ['float32', 'float64', 'uint16', 'uint32'])
def test_row_sums_match_numpy(dtype):
    A = basis([4.0, 20.0])
    stack = np.ascontiguousarray(make_stack(A, np.array([[3000.0, 1200.0]] * 1000), seed=13).astype(dtype))
    sums = np.empty(stack.shape[0])
    rc = lib.flimkit_c_row_sums(stack.ctypes.data, plugin.DTYPES[stack.dtype],
                                stack.shape[0], stack.shape[1], sums)
    assert rc == 0
    assert np.array_equal(sums, stack.sum(axis=1, dtype=np.float64))

def test_fits_only_the_listed_rows():
    A = basis([4.0, 20.0])
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 12), seed=14)
    stack[[0, 1, 3, 4]] = np.nan
    pix = [5, 2, 9]
    rc, coeffs, bg, num, _, valid = runNnls(stack, A, pix=pix)
    assert rc == 0
    assert np.isfinite(coeffs).all() and np.isfinite(num).all() and valid.all()
    full = runNnls(np.ascontiguousarray(stack[pix]), A)
    assert np.array_equal(coeffs, full[1])

def test_old_abi_is_refused(monkeypatch):
    class Old:
        def flimkit_c_abi_version(self):
            return 6
    monkeypatch.setattr(plugin.ctypes, 'CDLL', lambda path: Old())
    with pytest.raises(OSError, match='run build.py again'):
        plugin.load_library(plugin.__file__)

EXTREME_CASES = [
    ('photon_rich', 13, [0.02, 0.18, 1.3, 10.0, 80.0],
     [[5.0e4, 3.0e3, 2.5e2, 1.5e2, 9.0e1], [4.8e4, 2.6e3, 1.9e2, 1.2e2, 8.0e1]], [0.2, 1.8],
     [1, 3, 5, 7, 9, 11, 12]),
    ('photon_starved', 9, [0.08, 0.7, 2.4, 9.0],
     [[8.0, 4.0, 1.2, 0.5], [7.5, 3.6, 1.0, 0.4]], [2.0, 6.0], [1, 3, 5, 7, 8]),
    ('extreme_sparse_short', 17, [0.003, 0.12, 0.9, 7.0, 38.0],
     [[1.5e5, 9.0e3, 2.0e2, 8.5e1, 2.1e1], [1.1e5, 6.5e3, 1.6e2, 7.2e1, 1.8e1]], [0.8, 5.5],
     [0, 2, 5, 8, 11, 14, 16]),
    ('high_dynamic_range', 21, [0.004, 0.06, 0.35, 4.0, 24.0],
     [[6.0e5, 8.0e4, 3.4e3, 9.5e2, 1.1e2], [5.5e5, 7.0e4, 2.8e3, 8.0e2, 9.0e1]], [2.5, 11.0],
     [1, 4, 7, 9, 12, 15, 17, 20]),
]

@pytest.mark.parametrize('case', EXTREME_CASES, ids=[c[0] for c in EXTREME_CASES])
def test_extreme_lifetimes_and_sparse_windows_match_scipy(case):
    # from the 0.3.1 fit_idx test, up to five columns (MAX_COLS)
    name, n_bins, taus, amps, bgs, idx = case
    t = np.arange(n_bins, dtype=float)
    A = np.ascontiguousarray(np.stack([np.exp(-t / tau) for tau in taus], axis=1))
    rng = np.random.default_rng(0)
    stack = np.ascontiguousarray(
        [rng.poisson(np.maximum(0.0, np.dot(A, a)) + b) for a, b in zip(amps, bgs)], dtype=np.float32)
    rc, coeffs, bg, num, _, _ = runNnls(stack, A, idx=idx)
    assert rc == 0
    for p in range(stack.shape[0]):
        c, b, model = cpuFit(stack[p], A, np.asarray(idx))
        assert bg[p] == b
        # same residual as scipy: both are the exact NNLS optimum
        y = np.maximum(stack[p].astype(float) - b, 0.0)[idx]
        r_c = np.sum((A[idx] @ coeffs[p] - y) ** 2)
        r_s = np.sum((A[idx] @ c - y) ** 2)
        assert r_c <= r_s * (1.0 + 1e-9) + 1e-9
        assert (coeffs[p] >= 0).all()
