import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fitters import fit_per_pixel
from test_fixed_tau_backend import N_BINS, NX, NY, RES, assertSameMaps, irf, makeStack, tvbProfile

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

class Spy(plugin.CKernels):
    def __init__(self, lib, cuda=None):
        plugin.CKernels.__init__(self, lib, cuda)
        self.results = []

    def batch_grid_scan_1exp(self, *args, **kwargs):
        maps = plugin.CKernels.batch_grid_scan_1exp(self, *args, **kwargs)
        self.results.append(maps)
        return maps

def fitBoth(stack, fit_idx=None, tvb=False, pileup=False, backend=None):
    popt = np.array([2.0e-9, 1.0, 0.0])
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=irf(), has_tail=False,
              fit_bg=False, fit_sigma=False, global_popt=popt, n_exp=1, min_photons=50,
              fit_idx=fit_idx)
    if tvb == True:
        kw.update(tvb_profile=tvbProfile(), fit_tvb=True)
    if pileup == True:
        kw.update(correct_pileup=True,
                  n_sync=50.0 * float(stack.sum(axis=2).max()) * NY * NX)
    backend = backend or Spy(lib)
    cpu = fit_per_pixel(**kw, use_gpu=False)
    addon = fit_per_pixel(**kw, gpu_backend=backend)
    assert len(backend.results) == 1 and backend.results[0] is not None, 'add-on declined'
    return cpu, addon

def test_one_component_matches_cpu():
    assertSameMaps(*fitBoth(makeStack([2.0], [1.0])))

def test_window_matches_cpu():
    assertSameMaps(*fitBoth(makeStack([1.2], [1.0], seed=1), fit_idx=np.arange(12, 120)))

def test_pileup_matches_cpu():
    assertSameMaps(*fitBoth(makeStack([3.0], [1.0], seed=2), pileup=True))

def test_tvb_matches_cpu():
    assertSameMaps(*fitBoth(makeStack([2.0], [1.0], seed=3, tvb_counts=3.0), tvb=True))

def test_tvb_and_pileup_match_cpu():
    assertSameMaps(*fitBoth(makeStack([2.5], [1.0], seed=4, tvb_counts=3.0), tvb=True,
                            pileup=True))

@pytest.mark.parametrize('dtype', [np.uint16, np.uint32, np.float64])
def test_other_dtypes_match_cpu(dtype):
    assertSameMaps(*fitBoth(makeStack([2.0], [1.0], seed=5, dtype=dtype)))

def test_bad_fit_window_is_refused():
    stack = makeStack([2.0], [1.0], seed=6)
    t = np.arange(N_BINS, dtype=float)
    grid = np.logspace(-10, -8, 50)
    basis = np.ascontiguousarray(np.exp(-t[None, :] * RES / grid[:, None]))
    with pytest.raises(ValueError, match='fit_idx'):
        plugin.CKernels(lib).batch_grid_scan_1exp(stack, basis, (basis ** 2).sum(1), grid, 50,
                                                  False, 0, None, fit_idx=np.arange(-5, 60))

def test_maps_have_the_cpu_keys():
    cpu, addon = fitBoth(makeStack([2.0], [1.0], seed=7))
    assert sorted(cpu) == sorted(addon)

def test_mismatched_grid_lengths_are_declined():
    stack = makeStack([2.0], [1.0], seed=9)
    taus = np.logspace(np.log10(0.2e-9), np.log10(10e-9), 50)
    t = np.arange(N_BINS) * RES
    basis = np.exp(-t[None, :] / taus[:, None])
    bb = (basis ** 2).sum(axis=1)
    backend = plugin.CKernels(lib)
    assert backend.batch_grid_scan_1exp(stack, basis, bb, taus, 50, False, 0) is not None
    assert backend.batch_grid_scan_1exp(stack, basis, bb, taus[:-1], 50, False, 0) is None
    assert backend.batch_grid_scan_1exp(stack, basis[:, :-1], bb, taus, 50, False, 0) is None

@pytest.mark.parametrize('tvb,pileup', [(False, False), (True, False), (False, True)])
def test_in_gpu_mode_the_scan_is_screened_and_matches_cpu(monkeypatch, tvb, pileup):
    from test_grid_screen import FakeScreen
    monkeypatch.setenv('FLIMKIT_ACCEL_DEVICE', 'gpu')
    cu = FakeScreen()
    assertSameMaps(*fitBoth(makeStack([2.0], [1.0], seed=4), tvb=tvb, pileup=pileup,
                            backend=Spy(lib, cu)))
    assert cu.calls == 1

def test_a_screened_scan_in_many_blocks_matches_cpu(monkeypatch):
    # the GPU path prepares, screens and rescores a block of pixels at a time
    from test_grid_screen import FakeScreen
    monkeypatch.setenv('FLIMKIT_ACCEL_DEVICE', 'gpu')
    cu = FakeScreen()
    backend = Spy(lib, cu)
    backend.block_bytes = lambda: 1
    stack = np.tile(makeStack([2.0], [1.0], seed=7), (6, 6, 1))
    assertSameMaps(*fitBoth(stack, backend=backend))
    assert cu.calls == 2

def test_the_blocks_are_spread_over_every_card(monkeypatch):
    from test_grid_screen import FakeScreen
    monkeypatch.setenv('FLIMKIT_ACCEL_DEVICE', 'gpu')
    cu = FakeScreen(devices=3)
    stack = np.tile(makeStack([2.0], [1.0], seed=8), (8, 8, 1))
    assertSameMaps(*fitBoth(stack, backend=Spy(lib, cu)))
    assert cu.used == {0, 1, 2}
