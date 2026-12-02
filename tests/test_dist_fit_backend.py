import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fit_tools import estimate_bg
from flimkit.FLIM.fitters import fit_per_pixel_dist
from flimkit.FLIM.models import dist_reconvolution_model
from dist_fit_data import N_BINS, RES, globalPopt, makeStack, prompt

from flimkit.GPU import PluginBackend

lib = plugin.load_library()
pytestmark = [pytest.mark.skipif(lib is None, reason='run build.py first'),
              pytest.mark.skipif(hasattr(PluginBackend, 'batch_dist_fit') == False,
                                 reason='this FLIMKit has no batch_dist_fit')]

class Spy(plugin.CKernels):
    def __init__(self, lib, cuda=None):
        plugin.CKernels.__init__(self, lib, cuda)
        self.results = []

    def batch_dist_fit(self, *args, **kwargs):
        maps = plugin.CKernels.batch_dist_fit(self, *args, **kwargs)
        self.results.append(maps)
        return maps

def fitBoth(stack, n_comp=2, dist_type='gaussian', fit_idx=None, period=None):
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=prompt(),
              global_popt=globalPopt(n_comp), n_components=n_comp, dist_type=dist_type,
              fit_bg=False, min_photons=50, fit_idx=fit_idx,
              rep_period_ns=None if period is None else period * 1e9)
    backend = Spy(lib)
    cpu = fit_per_pixel_dist(**kw, use_gpu=False)
    addon = fit_per_pixel_dist(**kw, gpu_backend=backend)
    assert len(backend.results) == 1 and backend.results[0] is not None, 'add-on declined'
    return cpu, addon

def deviance(stack, maps, n_comp, dist_type, fit_idx, period, y, x):
    # FLIMKit's per-pixel objective at the parameters in maps
    row = stack[y, x].astype(np.float32).astype(np.float64)
    c = np.array([maps['tau_center_' + str(i + 1)][y, x] for i in range(n_comp)]) * 1e-9
    w = np.array([maps['width_' + str(i + 1)][y, x] for i in range(n_comp)]) * 1e-9
    a = np.array([maps['alpha_' + str(i + 1)][y, x] for i in range(n_comp)])
    bg = estimate_bg(row, int(np.argmax(row)))
    m = dist_reconvolution_model(np.concatenate([c, w, a, [1.0]]), RES, N_BINS, prompt(), n_comp,
                                 dist_type, bg, False, False, rep_period_s=period)
    idx = np.arange(N_BINS) if fit_idx is None else fit_idx
    d = row[idx]
    m = np.maximum(m[idx], 1e-10)
    dev = m - d
    pos = d > 0
    dev[pos] += d[pos] * np.log(d[pos] / m[pos])
    return float(np.maximum(dev, 0.0).sum())

def assertAsGood(stack, cpu, addon, n_comp=2, dist_type='gaussian', fit_idx=None, period=None,
                 separated=True):
    assert sorted(cpu) == sorted(addon)
    assert np.array_equal(cpu['intensity'], addon['intensity'])
    for key in cpu:
        assert np.array_equal(np.isnan(cpu[key]), np.isnan(addon[key])), key
    ny, nx = stack.shape[:2]
    for y in range(ny):
        for x in range(nx):
            if np.isnan(cpu['tau_mean_amp'][y, x]):
                continue
            a = deviance(stack, addon, n_comp, dist_type, fit_idx, period, y, x)
            b = deviance(stack, cpu, n_comp, dist_type, fit_idx, period, y, x)
            # the add-on reaches SciPy's minimum or a lower one. Both are local fits from
            # the same start; where the cost is flat (a component absent, three
            # components) they can stop at slightly different points. 0.1 in deviance is
            # a tenth of one standard error in one parameter (a change of 1).
            assert a <= b + 0.1, (y, x, a, b)
    if n_comp == 2 and separated == True:
        # one minimum on these well-separated decays, so the same mean lifetimes; with
        # three components SciPy often stops above the minimum and the add-on goes on
        for key in ('tau_mean_amp', 'tau_mean_int'):
            assert np.allclose(addon[key], cpu[key], rtol=1e-4, atol=0, equal_nan=True), key

@pytest.mark.parametrize('dist_type', ['gaussian', 'lorentzian'])
def test_two_components_reach_the_cpu_deviance(dist_type):
    stack = makeStack(2, dist_type, seed=1)
    cpu, addon = fitBoth(stack, 2, dist_type)
    assertAsGood(stack, cpu, addon, 2, dist_type)

def test_three_components_reach_the_cpu_deviance():
    stack = makeStack(3, seed=2)
    cpu, addon = fitBoth(stack, 3)
    assertAsGood(stack, cpu, addon, 3)

def test_a_fit_window_reaches_the_cpu_deviance():
    stack = makeStack(2, seed=3)
    idx = np.arange(8, 120)
    cpu, addon = fitBoth(stack, fit_idx=idx)
    assertAsGood(stack, cpu, addon, fit_idx=idx)

def test_the_pulse_period_reaches_the_cpu_deviance():
    stack = makeStack(2, seed=4, period=15e-9)
    cpu, addon = fitBoth(stack, period=15e-9)
    assertAsGood(stack, cpu, addon, period=15e-9)

@pytest.mark.parametrize('dtype', [np.uint16, np.float64])
def test_other_dtypes_reach_the_cpu_deviance(dtype):
    stack = makeStack(2, seed=5, dtype=dtype)
    cpu, addon = fitBoth(stack)
    assertAsGood(stack, cpu, addon)

def test_dim_pixels_are_left_out_as_on_the_cpu():
    stack = makeStack(2, seed=6)
    stack[0, :2] = 0.0
    cpu, addon = fitBoth(stack)
    assert np.isnan(addon['tau_mean_amp'][0, :2]).all()
    assertAsGood(stack, cpu, addon)

def test_more_than_three_components_are_declined():
    backend = plugin.CKernels(lib)
    stack = makeStack(2, seed=7)
    p = np.ones(12)
    assert backend.batch_dist_fit(stack, prompt(), RES, N_BINS, 4, 'gaussian', p, p * 0, p * 2,
                                  p, 50) is None

def test_an_absent_component_reaches_the_cpu_deviance():
    # one Gaussian fitted with two: an amplitude goes to its bound at 0 or the two merge
    stack = makeStack(2, seed=8, params=(np.array([1.5e-9, 1.6e-9]), np.array([0.2e-9, 0.2e-9]),
                                         np.array([1.0, 0.0])))
    cpu, addon = fitBoth(stack)
    # two equal components can trade places and amplitude: many equal minima
    assertAsGood(stack, cpu, addon, separated=False)

def test_a_broad_distribution_reaches_the_cpu_deviance():
    # centre - 4 widths is below zero, so the quadrature's lower lifetime is clamped
    stack = makeStack(2, 'lorentzian', seed=9, params=(np.array([0.6e-9, 3.0e-9]),
                                                       np.array([0.5e-9, 1.2e-9]),
                                                       np.array([0.5, 0.5])))
    cpu, addon = fitBoth(stack, dist_type='lorentzian')
    # the narrow width ends on its lower bound, where the cost is flat
    assertAsGood(stack, cpu, addon, dist_type='lorentzian', separated=False)

def test_negative_bins_reach_the_cpu_deviance():
    # a background-subtracted float stack: FLIMKit's deviance is m - d for d <= 0
    stack = makeStack(2, seed=10, peak=200.0, bg=0.0) - 3.0
    cpu, addon = fitBoth(stack)
    assertAsGood(stack, cpu, addon, separated=False)

@pytest.mark.parametrize('bad', ['equal', 'crossed'])
def test_bounds_scipy_refuses_are_declined(bad):
    backend = plugin.CKernels(lib)
    stack = makeStack(2, seed=11)
    p = np.array([0.8, 3.0, 0.15, 0.4, 500.0, 500.0])
    lo = p * 0.2
    hi = p * 5.0
    lo[5] = 0.0
    hi[5] = 0.0 if bad == 'equal' else -1.0
    unit = np.array([1e-9] * 4 + [1.0] * 2)
    assert backend.batch_dist_fit(stack, prompt(), RES, N_BINS, 2, 'gaussian', p, lo, hi, unit,
                                  50) is None

def test_progress_is_reported_during_the_fit():
    stack = makeStack(2, ny=40, nx=55, seed=12)
    p = np.array([0.88, 3.3, 0.135, 0.36, 1000.0, 1000.0])
    unit = np.array([1e-9] * 4 + [1.0] * 2)
    ticks = []
    maps = plugin.CKernels(lib).batch_dist_fit(stack, prompt(), RES, N_BINS, 2, 'gaussian', p,
                                               p * 0.2, p * 5.0, unit, 50,
                                               lambda k, n: ticks.append((k, n)))
    assert maps is not None
    assert len(ticks) > 1 and ticks[-1] == (2200, 2200) and ticks[0][0] < 2200
