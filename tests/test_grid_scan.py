import ctypes

import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fit_tools import chi2_terms, coates_pileup_correction, estimate_bg

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

N_BINS = 128
N_GRID = 400

def basisGrid(n_bins=N_BINS, n_grid=N_GRID):
    t = np.arange(n_bins, dtype=float)
    taus = np.logspace(np.log10(0.5), np.log10(200.0), n_grid)
    rows = np.exp(-np.maximum(t[None, :] - 20.0, 0.0) / taus[:, None]) * (t[None, :] >= 20.0)
    rows = rows + 0.02 * np.exp(-0.5 * ((t[None, :] - 20.0) / 1.5) ** 2)
    return np.ascontiguousarray(rows / rows.sum(axis=1, keepdims=True)), taus

def tvbProfile(n_bins=N_BINS):
    t = np.arange(n_bins, dtype=float)
    p = 1.0 + 0.6 * np.exp(-0.5 * ((t - 70.0) / 12.0) ** 2)
    return p / p.sum()

def makeStack(n=60, seed=0, tvb_counts=0.0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    B, _ = basisGrid()
    g = rng.integers(40, N_GRID - 40, size=n)
    amps = rng.uniform(200.0, 5000.0, size=n)
    mu = amps[:, None] * B[g] + 3.0 + tvb_counts * tvbProfile()[None, :] * N_BINS
    return np.ascontiguousarray(rng.poisson(mu).astype(dtype))

def cpuScan(row, basis_fit, idx, tvb_f=None, n_sync=0.0):
    # fitters.py:1159-1245 for one pixel, direct dot products
    row = row.astype(float)
    bb = np.maximum((basis_fit ** 2).sum(axis=1), 1e-20)
    if tvb_f is not None:
        d = coates_pileup_correction(row, n_sync) if n_sync > 0 else row
        y = d[idx]
        U = np.column_stack([tvb_f, np.ones(idx.size)])
        Up = np.linalg.pinv(U)
        bp = basis_fit - (basis_fit @ Up.T) @ U.T
        bbp = np.maximum((bp ** 2).sum(axis=1), 1e-20)
        yp = y - (y @ Up.T) @ U.T
        bd = bp @ yp
        costs = (yp ** 2).sum() - np.maximum(bd, 0.0) ** 2 / bbp
        g = int(np.argmin(costs))
        amp = max(bd[g] / bbp[g], 0.0)
        v = (y - amp * basis_fit[g]) @ Up.T
        tvb, bg = max(v[0], 0.0), v[1]
        model = amp * basis_fit[g] + tvb * tvb_f + bg
        return g, amp, tvb, bg, y, model, costs, float((yp ** 2).sum())
    bg = estimate_bg(row, int(np.argmax(row)))
    d = np.maximum(row - bg, 0.0)
    if n_sync > 0:
        d = coates_pileup_correction(d, n_sync)
    y = d[idx]
    bd = basis_fit @ y
    costs = (y ** 2).sum() - np.maximum(bd, 0.0) ** 2 / bb
    g = int(np.argmin(costs))
    amp = max(bd[g] / bb[g], 0.0)
    model = amp * basis_fit[g] + bg
    return g, amp, 0.0, bg, row[idx], model, costs, float((y ** 2).sum())

def runScan(stack, idx=None, tvb=None, n_sync=0.0, cuda=None, budget=1 << 28):
    B, _ = basisGrid(stack.shape[1])
    n_rows, n_bins = stack.shape
    idx = np.arange(n_bins, dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    t = plugin.grid_tables(B[:, idx], None if tvb is None else tvb[idx])
    pix = np.arange(n_rows, dtype=np.int64)
    n = pix.size
    out = dict(best=np.zeros(n, dtype=np.int32), amp=np.zeros(n), tvb=np.zeros(n),
               bg=np.zeros(n), num=np.zeros(n), exp=np.zeros(n), valid=np.zeros(n, dtype=np.uint8))
    args = [stack.ctypes.data, plugin.DTYPES[stack.dtype], n_bins, pix, n, idx, idx.size,
            t['vt'], t['vt'].shape[0], t['w'], t['w'].shape[0], t['bb'], t['basis'], t['tvb'],
            t['up'], t['has_tvb'], float(n_sync), out['best'], out['amp'], out['tvb'], out['bg'],
            out['num'], out['exp'], out['valid']]
    if cuda is None:
        rc = lib.flimkit_c_grid_scan_1exp(*args)
    else:
        rc = cuda.flimkit_cu_grid_scan_1exp(*(args + [budget]))
    return rc, out, B[:, idx], idx

def checkAgainstCpu(stack, idx=None, tvb=None, n_sync=0.0):
    rc, out, basis_fit, idx = runScan(stack, idx=idx, tvb=tvb, n_sync=n_sync)
    assert rc == 0
    flips = 0
    for p in range(stack.shape[0]):
        g, amp, tv, bg, data, model, costs, dsq = cpuScan(stack[p], basis_fit, idx,
                                                    None if tvb is None else tvb[idx], n_sync)
        if out['best'][p] != g:
            # only a genuine tie may differ
            # rounding in the cost scales with |y|^2, the term both costs share
            gap = abs(costs[out['best'][p]] - costs[g]) / max(dsq, 1e-300)
            assert gap < 1e-12, (p, out['best'][p], g, gap)
            flips += 1
            continue
        assert np.isclose(out['amp'][p], amp, rtol=1e-9, atol=1e-12)
        assert np.isclose(out['bg'][p], bg, rtol=1e-9, atol=1e-9)
        assert np.isclose(out['tvb'][p], tv, rtol=1e-9, atol=1e-9)
        rn, re, rv = chi2_terms(data, model)
        assert np.isclose(out['num'][p], rn, rtol=1e-8, atol=1e-9)
        assert np.isclose(out['exp'][p], re, rtol=1e-8, atol=1e-9)
        assert bool(out['valid'][p]) == bool(rv)
    return flips

def test_matches_cpu_scan():
    assert checkAgainstCpu(makeStack(seed=1)) == 0

def test_index_differences_are_only_near_ties():
    # many pixels, any differing index is checked to be a tie inside checkAgainstCpu
    checkAgainstCpu(makeStack(n=400, seed=2))

def test_window_matches_cpu():
    checkAgainstCpu(makeStack(seed=3), idx=np.arange(22, 120))

def test_pileup_matches_cpu():
    stack = makeStack(seed=4)
    checkAgainstCpu(stack, idx=np.arange(15, 125), n_sync=50.0 * float(stack.sum(axis=1).max()))

def test_tvb_matches_cpu():
    checkAgainstCpu(makeStack(seed=5, tvb_counts=4.0), tvb=tvbProfile())

def test_tvb_and_pileup_match_cpu():
    stack = makeStack(seed=6, tvb_counts=4.0)
    checkAgainstCpu(stack, tvb=tvbProfile(), n_sync=40.0 * float(stack.sum(axis=1).max()))

def test_tvb_with_window_matches_reference():
    checkAgainstCpu(makeStack(seed=7, tvb_counts=4.0), idx=np.arange(18, 124), tvb=tvbProfile())

@pytest.mark.parametrize('dtype', ['float64', 'uint16', 'uint32'])
def test_every_dtype_gives_identical_results(dtype):
    ref = makeStack(seed=8)
    a = runScan(ref)[1]
    b = runScan(np.ascontiguousarray(ref.astype(dtype)))[1]
    for key in a:
        assert np.array_equal(a[key], b[key]), key

def test_zero_pixel_has_zero_amplitude():
    rc, out, _, _ = runScan(np.zeros((3, N_BINS), dtype=np.float32))
    assert rc == 0
    assert (out['amp'] == 0).all()

def test_pileup_sync_too_small_returns_minus_3():
    assert runScan(makeStack(n=3, seed=9), n_sync=10.0)[0] == -3

def test_bad_sizes_are_refused():
    stack = makeStack(n=2, seed=10)
    B, _ = basisGrid()
    t = plugin.grid_tables(B, None)
    pix = np.arange(2, dtype=np.int64)
    idx = np.arange(N_BINS + 1, dtype=np.int64)
    z = np.zeros(2)
    rc = lib.flimkit_c_grid_scan_1exp(
        stack.ctypes.data, 0, N_BINS, pix, 2, idx, idx.size, t['vt'], t['vt'].shape[0],
        t['w'], t['w'].shape[0], t['bb'], t['basis'], t['tvb'], t['up'], 0, 0.0,
        np.zeros(2, dtype=np.int32), z, z.copy(), z.copy(), z.copy(), z.copy(),
        np.zeros(2, dtype=np.uint8))
    assert rc == -1

def test_rank_keeps_the_basis_to_rounding():
    B, _ = basisGrid()
    t = plugin.grid_tables(B, None)
    assert t['vt'].shape[0] < 60
    assert np.allclose(t['w'] @ t['vt'], B, rtol=0, atol=1e-13 * np.abs(B).max())

def test_old_abi_is_refused(monkeypatch):
    class Old:
        def flimkit_c_abi_version(self):
            return 7
    monkeypatch.setattr(plugin.ctypes, 'CDLL', lambda path: Old())
    with pytest.raises(OSError, match='run build.py again'):
        plugin.load_library(plugin.__file__)

def test_a_large_basis_is_kept_to_rounding_by_the_fast_svd(monkeypatch):
    t = np.arange(2000, dtype=float)
    cen = np.logspace(np.log10(0.1), np.log10(10), 50)
    wid = np.logspace(np.log10(0.02), np.log10(2), 30)
    B = np.array([np.exp(-t * 0.025 / c) + 1e-3 * w * np.exp(-t * 0.025 / (c + w))
                  for c in cen for w in wid])
    full_svd = []
    real_svd = np.linalg.svd

    def counting_svd(a, *args, **kwargs):
        full_svd.append(a.shape)
        return real_svd(a, *args, **kwargs)
    monkeypatch.setattr(plugin.np.linalg, 'svd', counting_svd)
    tab = plugin.grid_tables(B)
    assert max(min(shape) for shape in full_svd) <= 64   # only the 64-row sketch was decomposed
    u, s, vt = real_svd(B, full_matrices=False)
    r = int((s > s[0] * max(B.shape) * np.finfo(float).eps).sum())
    full_err = np.abs((u[:, :r] * s[:r]) @ vt[:r] - B).max()
    assert tab['vt'].shape[0] == r
    assert np.abs(tab['w'] @ tab['vt'] - B).max() <= 2.0 * full_err

def test_direct_mode_matches_cpu_scan(monkeypatch):
    # a basis whose rank is not small is scanned directly (r = 0)
    monkeypatch.setattr(plugin, 'reduced_basis', lambda scan: None)
    for kw in (dict(), dict(idx=np.arange(22, 120)), dict(tvb=tvbProfile())):
        stack = makeStack(n=120, seed=11, tvb_counts=4.0 if 'tvb' in kw else 0.0)
        assert checkAgainstCpu(stack, **kw) == 0
    rc, out, _, _ = runScan(makeStack(n=5, seed=12))
    assert rc == 0

def test_direct_and_reduced_choose_the_same_grid_points(monkeypatch):
    stack = makeStack(n=300, seed=13)
    reduced = runScan(stack)[1]
    monkeypatch.setattr(plugin, 'reduced_basis', lambda scan: None)
    direct = runScan(stack)[1]
    assert np.array_equal(reduced['best'], direct['best'])
    for key in ('amp', 'bg', 'num', 'exp'):
        assert np.allclose(reduced[key], direct[key], rtol=1e-11, atol=1e-11), key

def test_a_float32_basis_is_scanned_directly():
    B, _ = basisGrid(n_bins=400, n_grid=300)
    noisy = B.astype(np.float32).astype(np.float64)
    assert plugin.reduced_basis(noisy) is None
    assert plugin.grid_tables(noisy)['vt'].shape[0] == 0

def test_a_pixel_refused_for_pileup_writes_nothing():
    # pixels past n_sync are refused; their outputs stay as given, not filled from
    # another pixel's leftover buffer
    stack = makeStack(n=400, seed=14)
    refused = np.arange(400) % 3 == 0
    stack[refused] *= 200.0
    rc, out, _, _ = runScan(stack, n_sync=2.0 * float(stack[~refused].sum(axis=1).max()))
    assert rc == -3
    assert (out['amp'][refused] == 0).all()
    assert (out['valid'][refused] == 0).all()

def test_long_decays_tile_fewer_pixels_with_the_same_results():
    # 8192 bins gives tiles of 5 pixels instead of 32
    rng = np.random.default_rng(15)
    B, _ = basisGrid(n_bins=8192, n_grid=100)
    stack = np.ascontiguousarray(rng.poisson(3000.0 * B[rng.integers(10, 90, 40)] + 1.0).astype(np.float32))
    whole = runScan(stack)[1]
    for p in range(0, 40, 7):
        alone = runScan(np.ascontiguousarray(stack[p:p + 1]))[1]
        for key in whole:
            assert whole[key][p] == alone[key][0], key

def plateauBasis(tail0, seed=1):
    # 50 strong directions, then a slowly falling tail across the rounding cutoff
    rng = np.random.default_rng(seed)
    s = np.concatenate([np.ones(50), tail0 * 0.97 ** np.arange(400)])
    U, _ = np.linalg.qr(rng.standard_normal((1500, s.size)))
    V, _ = np.linalg.qr(rng.standard_normal((2000, s.size)))
    return (U * s) @ V.T

def fullRank(B):
    s = np.linalg.svd(B, compute_uv=False)
    return int((s > s[0] * max(B.shape) * np.finfo(float).eps).sum())

def test_the_sketch_keeps_components_at_the_cutoff():
    B = plateauBasis(6e-13)
    assert plugin.reduced_basis(B).shape[0] == fullRank(B)

def test_a_rank_above_the_first_sketch_is_still_reduced():
    B = plateauBasis(1e-12)
    r = fullRank(B)
    assert r > plugin.SKETCH
    assert plugin.reduced_basis(B).shape[0] == r
