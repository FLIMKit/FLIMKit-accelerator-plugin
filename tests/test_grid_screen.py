import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from test_grid_scan import basisGrid, makeStack, tvbProfile

lib = plugin.load_library()
cuda = plugin.load_cuda_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

MAX = plugin.SCREEN_MAX_CAND

def outputs(n):
    return dict(best=np.zeros(n, dtype=np.int32), amp=np.zeros(n), tvb=np.zeros(n), bg=np.zeros(n),
                num=np.zeros(n), exp=np.zeros(n), valid=np.zeros(n, dtype=np.uint8))

def setUp(direct, tvb, seed=0):
    stack = makeStack(n=200, seed=seed, tvb_counts=400.0 if tvb == True else 0.0, dtype=np.float64)
    B, _ = basisGrid()
    idx = np.arange(6, stack.shape[1], dtype=np.int64)
    t = plugin.grid_tables(B[:, idx], tvbProfile()[idx] if tvb == True else None, direct=direct)
    return stack, idx, t

def head(stack, idx):
    pix = np.arange(stack.shape[0], dtype=np.int64)
    return [stack.ctypes.data, plugin.DTYPES[stack.dtype], stack.shape[1], pix, pix.size, idx, idx.size]

def tables(t, n_sync):
    return [t['vt'], t['vt'].shape[0], t['w'], t['bb'].size, t['bb'], t['basis'], t['tvb'], t['up'],
            t['has_tvb'], float(n_sync)]

def full(stack, idx, t, n_sync=0.0):
    o = outputs(stack.shape[0])
    rc = lib.flimkit_c_grid_scan_1exp(*(head(stack, idx) + tables(t, n_sync) + list(o.values())))
    assert rc == 0
    return o

def rescore(stack, idx, t, count, cand, n_sync=0.0):
    o = outputs(stack.shape[0])
    rc = lib.flimkit_c_grid_rescore(*(head(stack, idx) + tables(t, n_sync) + list(o.values())
                                      + [np.ascontiguousarray(count, dtype=np.int32),
                                         np.ascontiguousarray(cand, dtype=np.int32), MAX]))
    assert rc == 0
    return o

def prep32(stack, idx, t, n_sync=0.0):
    n = stack.shape[0]
    work32 = np.zeros((n, idx.size), dtype=np.float32)
    dsq = np.zeros(n)
    rc = lib.flimkit_c_grid_prep32(*(head(stack, idx) + [t['tvb'], t['up'], t['has_tvb'], float(n_sync),
                                                         work32, dsq]))
    return rc, work32, dsq

def screen(work32, w32, wnorm, bb, dsq, eps, max_cand):
    # the CUDA screen's arithmetic: 32-term slices in float32, slices added in double
    S = np.zeros((work32.shape[0], w32.shape[0]))
    for k0 in range(0, work32.shape[1], plugin.SCREEN_TK):
        S += (work32[:, k0:k0 + plugin.SCREEN_TK] @ w32[:, k0:k0 + plugin.SCREEN_TK].T).astype(np.float64)
    S = S.astype(np.float32).astype(np.float64)
    e = eps * wnorm[None, :] * np.sqrt(np.maximum(dsq, 0.0))[:, None]
    lo = np.maximum(S - e, 0.0) ** 2 / bb
    hi = np.maximum(S + e, 0.0) ** 2 / bb
    best_lo = lo.max(axis=1, keepdims=True)
    keep = (hi >= best_lo - (1e-12 * best_lo + 1e-15 * dsq[:, None])) & (dsq[:, None] >= 0)
    count = keep.sum(axis=1)
    cand = np.zeros((S.shape[0], max_cand), dtype=np.int32)
    for p in range(S.shape[0]):
        g = np.flatnonzero(keep[p])[:max_cand]
        cand[p, :g.size] = g
    return count, cand

def screenOnCpu(work32, t, dsq):
    sc = plugin.screen_tables(t)
    return screen(work32, sc['w32'], sc['wnorm'], t['bb'], dsq, plugin.SCREEN_EPS, MAX)

class FakeScreen:
    # stands in for the CUDA library: the screen in numpy, calls counted
    def __init__(self, devices=1):
        self.calls = 0
        self.devices = devices
        self.used = set()

    def flimkit_cu_device_count(self):
        return self.devices

    def flimkit_cu_grid_screen(self, work32, n, n_idx, w32, n_grid, wnorm, bb, dsq, eps, max_cand,
                               count, cand, device):
        self.calls += 1
        self.used.add(device)
        c, k = screen(work32, w32, wnorm, bb, dsq, eps, max_cand)
        count[:] = c
        cand[:] = k
        return 0

def assertSame(a, b):
    for key in a:
        assert np.array_equal(a[key], b[key]), key

CASES = [(True, False), (False, False), (True, True), (False, True)]

@pytest.mark.parametrize('direct,tvb', CASES)
def test_every_row_rescored_is_the_full_scan(direct, tvb):
    stack, idx, t = setUp(direct, tvb)
    n = stack.shape[0]
    assertSame(rescore(stack, idx, t, np.full(n, MAX + 1), np.zeros((n, MAX))), full(stack, idx, t))

@pytest.mark.parametrize('direct,tvb', CASES)
def test_the_full_scans_choice_alone_gives_its_result(direct, tvb):
    stack, idx, t = setUp(direct, tvb)
    ref = full(stack, idx, t)
    cand = np.zeros((stack.shape[0], MAX))
    cand[:, 0] = ref['best']
    assertSame(rescore(stack, idx, t, np.ones(stack.shape[0]), cand), ref)

@pytest.mark.parametrize('direct,tvb', CASES)
def test_the_float32_screen_keeps_the_full_scans_choice(direct, tvb):
    stack, idx, t = setUp(direct, tvb, seed=3)
    ref = full(stack, idx, t)
    rc, work32, dsq = prep32(stack, idx, t)
    assert rc == 0
    count, cand = screenOnCpu(work32, t, dsq)
    assert np.median(count) < 10 and (count <= MAX).mean() > 0.95
    for p in np.flatnonzero(count <= MAX):
        assert ref['best'][p] in cand[p, :count[p]]
    assertSame(rescore(stack, idx, t, count, cand), ref)

def test_pileup_is_prepared_as_the_full_scan_prepares_it():
    stack, idx, t = setUp(True, False)
    ref = full(stack, idx, t, n_sync=1e6)
    rc, work32, dsq = prep32(stack, idx, t, n_sync=1e6)
    assert rc == 0
    count, cand = screenOnCpu(work32, t, dsq)
    assertSame(rescore(stack, idx, t, count, cand, n_sync=1e6), ref)

def test_a_pixel_past_the_pulse_count_is_refused():
    stack, idx, t = setUp(True, False)
    rc, work32, dsq = prep32(stack, idx, t, n_sync=10.0)
    assert rc == -3 and (dsq < 0).any()

def test_a_candidate_outside_the_grid_is_refused():
    stack, idx, t = setUp(True, False)
    cand = np.zeros((stack.shape[0], MAX))
    cand[5, 0] = t['bb'].size
    o = outputs(stack.shape[0])
    rc = lib.flimkit_c_grid_rescore(*(head(stack, idx) + tables(t, 0.0) + list(o.values())
                                      + [np.ones(stack.shape[0], dtype=np.int32),
                                         np.ascontiguousarray(cand, dtype=np.int32), MAX]))
    assert rc == -1

@pytest.mark.skipif(cuda is None, reason='no CUDA library')
@pytest.mark.parametrize('direct,tvb', CASES)
def test_the_cuda_screen_keeps_the_full_scans_choice(direct, tvb):
    stack, idx, t = setUp(direct, tvb, seed=5)
    ref = full(stack, idx, t)
    rc, work32, dsq = prep32(stack, idx, t)
    n = stack.shape[0]
    count = np.zeros(n, dtype=np.int32)
    cand = np.zeros((n, MAX), dtype=np.int32)
    sc = plugin.screen_tables(t)
    rc = cuda.flimkit_cu_grid_screen(work32, n, idx.size, sc['w32'], t['bb'].size, sc['wnorm'], t['bb'],
                                     dsq, plugin.SCREEN_EPS, MAX, count, cand, 0)
    assert rc == 0
    for p in np.flatnonzero(count <= MAX):
        assert ref['best'][p] in cand[p, :count[p]]
    assertSame(rescore(stack, idx, t, count, cand), ref)
