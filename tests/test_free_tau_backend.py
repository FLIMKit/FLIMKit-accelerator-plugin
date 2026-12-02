import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fitters import fit_per_pixel
from test_fixed_tau_backend import N_BINS, NX, NY, RES, irf, makeStack

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')
pytest.importorskip('numba')

class Spy(plugin.CKernels):
    # FLIMKit sends free-tau fits to an installed add-on, which registration tags
    plugin_id = 'accelerator'

    def __init__(self, lib):
        plugin.CKernels.__init__(self, lib, None)
        self.results = []

    def batch_free_tau_fit(self, *args, **kwargs):
        maps = plugin.CKernels.batch_free_tau_fit(self, *args, **kwargs)
        self.results.append(maps)
        return maps

def fitBoth(stack, monkeypatch, fit_idx=None, pileup=False):
    # FLIMKit's numba fit on the CPU is the reference the add-on replaces
    monkeypatch.setenv('FLIMKIT_NUMBA_FREETAU', '1')
    monkeypatch.setenv('FLIMKIT_NUMBA_CUDA', '0')
    popt = np.array([0.6e-9, 2.8e-9, 0.5, 0.5, 0.0])
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=irf(), has_tail=False,
              fit_bg=False, fit_sigma=False, global_popt=popt, n_exp=2, min_photons=50,
              free_tau=True, fit_idx=fit_idx)
    if pileup == True:
        kw.update(correct_pileup=True, n_sync=30.0 * float(stack.sum(axis=2).max()) * NY * NX)
    backend = Spy(lib)
    cpu = fit_per_pixel(**kw, use_gpu=False)
    addon = fit_per_pixel(**kw, gpu_backend=backend)
    assert len(backend.results) == 1 and backend.results[0] is not None, 'add-on declined'
    return cpu, addon

def assertSame(cpu, addon):
    for key in cpu:
        if key.startswith(('tau', 'alpha', 'frac', 'chi2', 'calibrated')) == False:
            continue
        a = np.asarray(cpu[key], dtype=float)
        b = np.asarray(addon[key], dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        assert np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True), key

def test_matches_flimkits_numba_fit(monkeypatch):
    assertSame(*fitBoth(makeStack([0.5, 3.0], [0.5, 0.5], seed=1), monkeypatch))

def test_a_window_matches(monkeypatch):
    assertSame(*fitBoth(makeStack([0.5, 3.0], [0.5, 0.5], seed=2), monkeypatch,
                        fit_idx=np.arange(10, 120)))

def test_pileup_correction_matches(monkeypatch):
    # the corrected decays are not whole numbers, so the background is a median of them
    assertSame(*fitBoth(makeStack([0.5, 3.0], [0.5, 0.5], seed=3), monkeypatch, pileup=True))

def test_the_start_comes_from_the_whole_image(monkeypatch):
    # the brightest bin is in a pixel below min_photons; FLIMKit starts the amplitudes
    # from the image's maximum all the same
    stack = makeStack([0.5, 3.0], [0.5, 0.5], seed=4, peak=10.0, bg=1.0)
    stack[0, 0] = 0.0
    stack[0, 0, 60] = 45.0
    assert stack[1:].max() < 45.0 and stack.reshape(-1, N_BINS).sum(axis=1)[1:].min() >= 50
    assertSame(*fitBoth(stack, monkeypatch))
