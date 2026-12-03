import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fitters import fit_per_pixel_dist
from test_fixed_tau_backend import N_BINS, NX, NY, RES, irf, makeStack, tvbProfile
from test_device_setting import Recorder

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

class Spy(plugin.CKernels):
    def __init__(self, lib, cuda=None):
        plugin.CKernels.__init__(self, lib, cuda)
        self.results = []

    def batch_dist_scan_unimodal(self, *args, **kwargs):
        maps = plugin.CKernels.batch_dist_scan_unimodal(self, *args, **kwargs)
        self.results.append(maps)
        return maps

def fitBoth(stack, dist_type='gaussian', fit_idx=None, tvb=False, backend=None):
    popt = np.array([2.0e-9, 0.5e-9, 1.0, 0.0])
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=irf(), global_popt=popt,
              n_components=1, dist_type=dist_type, fit_bg=False, min_photons=50,
              fit_idx=fit_idx, n_tau_grid=40, n_width_grid=20)
    if tvb == True:
        kw.update(tvb_profile=tvbProfile(), fit_tvb=True)
    backend = backend or Spy(lib)
    cpu = fit_per_pixel_dist(**kw, use_gpu=False)
    addon = fit_per_pixel_dist(**kw, gpu_backend=backend)
    assert len(backend.results) == 1 and backend.results[0] is not None, 'add-on declined'
    return cpu, addon

def assertSame(cpu, addon):
    assert sorted(cpu) == sorted(addon)
    # summed in order in C, pairwise by numpy: equal for counts, an ulp apart otherwise
    assert np.allclose(cpu['intensity'], addon['intensity'], rtol=1e-14, atol=0)
    for key in cpu:
        if key == 'intensity':
            continue
        a = np.asarray(cpu[key], dtype=float)
        b = np.asarray(addon[key], dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        if key in ('tau_center_1', 'width_1', 'tau_mean_amp', 'tau_mean_int', 'frac_1'):
            # grid values: must be the same grid point, so exactly equal
            assert np.array_equal(a, b, equal_nan=True), key
        else:
            # counts: 1e-9 of a photon is rounding (a flat pixel's TVB scale is 0 +- 5e-12)
            assert np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True), key

@pytest.mark.parametrize('dist_type', ['gaussian', 'lorentzian'])
def test_matches_cpu(dist_type):
    assertSame(*fitBoth(makeStack([2.0], [1.0]), dist_type))

def test_window_matches_cpu():
    assertSame(*fitBoth(makeStack([1.5], [1.0], seed=1), fit_idx=np.arange(12, 120)))

@pytest.mark.parametrize('dist_type', ['gaussian', 'lorentzian'])
def test_tvb_matches_cpu(dist_type):
    assertSame(*fitBoth(makeStack([2.0], [1.0], seed=2, tvb_counts=3.0), dist_type, tvb=True))

@pytest.mark.parametrize('dtype', [np.uint16, np.float64])
def test_other_dtypes_match_cpu(dtype):
    assertSame(*fitBoth(makeStack([2.0], [1.0], seed=3, dtype=dtype)))

def test_zero_amplitude_pixels_follow_the_cpu():
    # flat pixels: amplitude 0, written by the CPU without TVB
    stack = makeStack([2.0], [1.0], seed=4)
    stack[:2] = 60.0
    cpu, addon = fitBoth(stack)
    assert np.isfinite(cpu['alpha_1'][0]).all() and (cpu['alpha_1'][0] == 0).any()
    assertSame(cpu, addon)

def test_flat_pixels_with_tvb_are_rounding_noise_on_both():
    # [tvb, 1] removes a flat decay entirely, so what is left is rounding: whether
    # the amplitude comes out 0 (skipped) or 1e-12 (written), and at which grid
    # point, differs between BLAS builds. Both must give a negligible amplitude,
    # and every other pixel must match.
    stack = makeStack([2.0], [1.0], seed=4)
    stack[:2] = 60.0
    cpu, addon = fitBoth(stack, tvb=True)
    for maps in (cpu, addon):
        a = maps['alpha_1'][:2]
        assert (a[np.isfinite(a)] < 1e-9).all()
    assertSame({k: v[2:] for k, v in cpu.items()}, {k: v[2:] for k, v in addon.items()})

@pytest.mark.parametrize('dist_type', ['gaussian', 'lorentzian'])
def test_window_and_tvb_match_cpu(dist_type):
    stack = makeStack([1.5], [1.0], seed=6, tvb_counts=3.0)
    assertSame(*fitBoth(stack, dist_type, fit_idx=np.arange(12, 120), tvb=True))

def test_the_backend_handles_big_images():
    assert plugin.CKernels.dist_scan_blocked == True

def test_in_gpu_mode_the_scan_is_screened_and_matches_cpu(monkeypatch):
    # the float32 screen keeps every row the C scan could pick, and C scores those
    from test_grid_screen import FakeScreen
    monkeypatch.setenv('FLIMKIT_ACCEL_DEVICE', 'gpu')
    cu = FakeScreen()
    assertSame(*fitBoth(makeStack([2.0], [1.0], seed=5), backend=Spy(lib, cu)))
    assertSame(*fitBoth(makeStack([2.0], [1.0], seed=6), tvb=True, backend=Spy(lib, cu)))
    assert cu.calls == 2

def test_a_fractional_float64_stack_matches_cpu():
    # the CPU distribution scan reads the stack as float32
    stack = makeStack([2.0], [1.0], seed=8, dtype=np.float64) / 3.0 + 0.1
    assertSame(*fitBoth(stack))
    assertSame(*fitBoth(stack, tvb=True))

def test_mismatched_grid_lengths_are_declined():
    stack = makeStack([2.0], [1.0], seed=9)
    rng = np.random.default_rng(9)
    basis = rng.uniform(size=(30, N_BINS)).astype(np.float32)
    bb = (basis.astype(float) ** 2).sum(axis=1)
    pairs = np.column_stack([np.linspace(1e-9, 3e-9, 30), np.full(30, 0.2e-9)]).astype(np.float32)
    backend = plugin.CKernels(lib)
    args = (None, RES, N_BINS, 'gaussian', 50)
    assert backend.batch_dist_scan_unimodal(stack, basis, bb, pairs, *args) is not None
    assert backend.batch_dist_scan_unimodal(stack, basis, bb[:-1], pairs, *args) is None
    assert backend.batch_dist_scan_unimodal(stack, basis, bb, pairs[:-1], *args) is None

def test_the_distribution_basis_is_scanned_directly_without_an_svd(monkeypatch):
    # FLIMKit's float32 distribution basis is full rank in float64, so the SVD search
    # can only end in the direct scan; it is skipped
    def refuse(scan):
        raise AssertionError('reduced_basis called for the distribution scan')
    monkeypatch.setattr(plugin, 'reduced_basis', refuse)
    assertSame(*fitBoth(makeStack([2.0], [1.0])))
    assertSame(*fitBoth(makeStack([2.0], [1.0]), tvb=True))
