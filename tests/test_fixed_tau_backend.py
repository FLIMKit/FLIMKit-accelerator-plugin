import tracemalloc

import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fitters import fit_per_pixel

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

N_BINS = 128
RES = 12.5e-9 / N_BINS
NY, NX = 6, 8
KEYS_FROM = ('alpha_', 'frac_', 'tau_', 'tau_mean_amp', 'tau_mean_int', 'chi2_r',
             'calibrated_chi2_r', 'tvb_scale')

class Spy(plugin.CKernels):
    def __init__(self, lib, cuda=None):
        plugin.CKernels.__init__(self, lib, cuda)
        self.results = []

    def batch_fixed_tau(self, *args, **kwargs):
        maps = plugin.CKernels.batch_fixed_tau(self, *args, **kwargs)
        self.results.append(maps)
        return maps

def irf():
    t = np.arange(N_BINS, dtype=float)
    g = np.exp(-0.5 * ((t - 15.0) / 1.5) ** 2)
    return g / g.sum()

def tvbProfile():
    t = np.arange(N_BINS, dtype=float)
    p = 1.0 + 0.6 * np.exp(-0.5 * ((t - 70.0) / 12.0) ** 2)
    return p / p.sum()

def makeStack(taus_ns, amps, bg=4.0, seed=0, tvb_counts=0.0, peak=3000.0, dtype=np.float32):
    t = np.arange(N_BINS, dtype=float) * RES
    kernel = sum(a * np.exp(-t / (tau * 1e-9)) for a, tau in zip(amps, taus_ns))
    model = np.real(np.fft.ifft(np.fft.fft(kernel) * np.fft.fft(irf())))
    model = model / model.max() * peak + bg + tvb_counts * tvbProfile() * N_BINS
    rng = np.random.default_rng(seed)
    return rng.poisson(np.maximum(model, 0.0), size=(NY, NX, N_BINS)).astype(dtype)

def fitBoth(stack, taus_ns, backend, fit_idx=None, tvb=False, pileup=False):
    n_exp = len(taus_ns)
    popt = np.concatenate([np.asarray(taus_ns) * 1e-9, np.ones(n_exp) / n_exp, [0.0]])
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=irf(), has_tail=False,
              fit_bg=False, fit_sigma=False, global_popt=popt, n_exp=n_exp, min_photons=50,
              estimator='nnls', fit_idx=fit_idx)
    if tvb == True:
        kw.update(tvb_profile=tvbProfile(), fit_tvb=True)
    if pileup == True:
        kw.update(correct_pileup=True,
                  n_sync=50.0 * float(stack.sum(axis=2).max()) * NY * NX)
    cpu = fit_per_pixel(**kw, use_gpu=False)
    addon = fit_per_pixel(**kw, gpu_backend=backend)
    assert len(backend.results) == 1 and backend.results[0] is not None, 'add-on declined'
    return cpu, addon

def assertSameMaps(cpu, addon):
    assert np.array_equal(cpu['intensity'], addon['intensity'])
    assert cpu['intensity'].dtype == addon['intensity'].dtype
    for key in cpu:
        if key.startswith(KEYS_FROM) == False:
            continue
        a = np.asarray(cpu[key], dtype=float)
        b = np.asarray(addon[key], dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        assert np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True), key

# batch_fixed_tau fits nnls on the C kernel; the CUDA kernel is tested directly
BACKENDS = ['c']

def backendFor(name):
    return Spy(lib)

@pytest.mark.parametrize('name', BACKENDS)
@pytest.mark.parametrize('taus_ns,amps', [([0.5, 3.0], [0.6, 0.4]),
                                          ([0.3, 1.5, 4.0], [0.5, 0.3, 0.2])])
def test_two_and_three_components_match_cpu(name, taus_ns, amps):
    stack = makeStack(taus_ns, amps)
    assertSameMaps(*fitBoth(stack, taus_ns, backendFor(name)))

@pytest.mark.parametrize('name', BACKENDS)
def test_tvb_matches_cpu(name):
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=1, tvb_counts=3.0)
    assertSameMaps(*fitBoth(stack, [0.5, 3.0], backendFor(name), tvb=True))

@pytest.mark.parametrize('name', BACKENDS)
def test_pileup_matches_cpu(name):
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=2)
    assertSameMaps(*fitBoth(stack, [0.5, 3.0], backendFor(name), pileup=True))

@pytest.mark.parametrize('name', BACKENDS)
def test_tvb_and_pileup_match_cpu(name):
    stack = makeStack([0.3, 1.5, 4.0], [0.5, 0.3, 0.2], seed=3, tvb_counts=3.0)
    assertSameMaps(*fitBoth(stack, [0.3, 1.5, 4.0], backendFor(name), tvb=True, pileup=True))

@pytest.mark.parametrize('name', BACKENDS)
def test_pileup_with_window_matches_cpu_order(name):
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=4)
    assertSameMaps(*fitBoth(stack, [0.5, 3.0], backendFor(name),
                            fit_idx=np.arange(20, 120), pileup=True))

@pytest.mark.parametrize('dtype', [np.uint16, np.uint32, np.float64])
def test_other_dtypes_match_cpu(dtype):
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=5, dtype=dtype)
    assertSameMaps(*fitBoth(stack, [0.5, 3.0], backendFor('c'), fit_idx=np.arange(10, 128)))

def test_pileup_sync_too_small_raises():
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=6)
    A = np.ascontiguousarray(np.random.default_rng(0).random((N_BINS, 2)))
    with pytest.raises(ValueError, match='N_sync'):
        plugin.CKernels(lib).batch_fixed_tau(stack, A, np.array([0.5e-9, 3e-9]), 50, True, 10)

def test_four_components_still_declines():
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=7)
    A = np.ones((N_BINS, 4))
    assert plugin.CKernels(lib).batch_fixed_tau(stack, A, np.ones(4) * 1e-9, 50, False, 0) is None

def test_uint16_stack_is_not_copied():
    rng = np.random.default_rng(8)
    stack = rng.poisson(20.0, size=(256, 256, 256)).astype(np.uint16)
    t = np.arange(256, dtype=float)
    A = np.ascontiguousarray(np.stack([np.exp(-t / 8.0), np.exp(-t / 40.0)], axis=1))
    backend = plugin.CKernels(lib)
    tracemalloc.start()
    maps = backend.batch_fixed_tau(stack, A, np.array([1e-9, 4e-9]), 50, False, 0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert maps is not None
    # maps and per-pixel outputs only; a float32 copy alone would be 2x the stack
    assert peak < 0.5 * stack.nbytes, peak

@pytest.mark.parametrize('bad', [np.arange(-20, 100), np.array([5, 5, 6]), np.array([0.5, 1.5])])
def test_bad_fit_window_is_refused(bad):
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=9)
    A = np.ascontiguousarray(np.random.default_rng(1).random((N_BINS, 2)))
    with pytest.raises(ValueError, match='fit_idx'):
        plugin.CKernels(lib).batch_fixed_tau(stack, A, np.array([0.5e-9, 3e-9]), 50, False, 0,
                                             fit_idx=bad)

def test_bad_fit_window_is_refused_free_tau():
    stack = makeStack([0.5, 3.0], [0.6, 0.4], seed=10)
    with pytest.raises(ValueError, match='fit_idx'):
        plugin.CKernels(lib).batch_free_tau_fit(stack, irf(), RES, np.array([0.5e-9, 3e-9]),
                                                0.05e-9, 10e-9, 2, 50, False, 0,
                                                fit_idx=np.arange(-20, 100))
