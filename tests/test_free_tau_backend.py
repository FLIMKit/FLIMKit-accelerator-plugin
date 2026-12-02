import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.fitters import fit_per_pixel
from flimkit.FLIM.fit_tools import estimate_bg
from flimkit.FLIM.models import reconvolution_model
from test_fixed_tau_backend import N_BINS, NX, NY, RES, irf, makeStack, tvbProfile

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

def fitBoth(stack, monkeypatch, fit_idx=None, pileup=False, taus_ns=(0.6, 2.8), tvb=False,
            pileup_model=False):
    # FLIMKit's numba fit on the CPU is the reference the add-on replaces
    monkeypatch.setenv('FLIMKIT_NUMBA_FREETAU', '1')
    monkeypatch.setenv('FLIMKIT_NUMBA_CUDA', '0')
    n_exp = len(taus_ns)
    popt = np.concatenate([np.array(taus_ns) * 1e-9, np.full(n_exp, 1.0 / n_exp), [0.0]])
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=irf(), has_tail=False,
              fit_bg=False, fit_sigma=False, global_popt=popt, n_exp=n_exp, min_photons=50,
              free_tau=True, fit_idx=fit_idx)
    if tvb == True:
        kw.update(tvb_profile=tvbProfile(), fit_tvb=True)
    if pileup_model == True:
        kw.update(pileup_in_model=True, n_sync=PULSES * NY * NX)
    if pileup == True:
        kw.update(correct_pileup=True, n_sync=30.0 * float(stack.sum(axis=2).max()) * NY * NX)
    backend = Spy(lib)
    cpu = fit_per_pixel(**kw, use_gpu=False)
    addon = fit_per_pixel(**kw, gpu_backend=backend)
    assert len(backend.results) == 1 and backend.results[0] is not None, 'add-on declined'
    return cpu, addon

PULSES = 20000.0

def deviance(stack, maps, y, x, n_exp, tvb, pileup_model):
    # FLIMKit's per-pixel objective at the parameters in maps
    row = stack[y, x].astype(float)
    taus = np.array([maps['tau_' + str(i + 1)][y, x] for i in range(n_exp)]) * 1e-9
    amps = np.array([maps['alpha_' + str(i + 1)][y, x] for i in range(n_exp)])
    full = np.concatenate([taus, amps, [0.0]] + ([[maps['tvb_scale'][y, x]]] if tvb else []))
    m = reconvolution_model(full, RES, N_BINS, irf(), n_exp, 0.0 if tvb else estimate_bg(row, int(np.argmax(row))),
                            False, False, False, tvb_profile=tvbProfile() if tvb else None,
                            fit_tvb=tvb, n_sync=PULSES if pileup_model else None)
    m = np.maximum(m, 1e-10)
    dev = m - row
    pos = row > 0
    dev[pos] += row[pos] * np.log(row[pos] / m[pos])
    return float(np.maximum(dev, 0.0).sum())

def assertAsGood(stack, cpu, addon, n_exp=2, tvb=False, pileup_model=False):
    # the CPU path for these is SciPy per pixel: the same objective, so the add-on must
    # reach its deviance (0.1 is a tenth of one standard error) and leave the same pixels
    for key in cpu:
        if key.startswith(('tau', 'alpha', 'frac', 'chi2', 'calibrated')):
            assert np.array_equal(np.isnan(cpu[key]), np.isnan(addon[key])), key
    for y in range(NY):
        for x in range(NX):
            if np.isnan(cpu['tau_mean_amp'][y, x]):
                continue
            a = deviance(stack, addon, y, x, n_exp, tvb, pileup_model)
            b = deviance(stack, cpu, y, x, n_exp, tvb, pileup_model)
            assert a <= b + 0.1, (y, x, a, b)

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

def test_a_time_varying_background_reaches_the_cpu_deviance(monkeypatch):
    stack = makeStack([0.5, 3.0], [0.5, 0.5], seed=5, bg=0.0, tvb_counts=4.0)
    cpu, addon = fitBoth(stack, monkeypatch, tvb=True)
    assert np.isfinite(addon['tvb_scale']).any()
    assertAsGood(stack, cpu, addon, tvb=True)

def test_pileup_in_the_model_reaches_the_cpu_deviance(monkeypatch):
    stack = makeStack([0.5, 3.0], [0.5, 0.5], seed=6, peak=300.0)
    cpu, addon = fitBoth(stack, monkeypatch, pileup_model=True)
    assertAsGood(stack, cpu, addon, pileup_model=True)

def test_four_exponentials_reach_the_cpu_deviance(monkeypatch):
    stack = makeStack([0.3, 0.9, 2.5, 6.0], [0.25, 0.25, 0.25, 0.25], seed=7)
    cpu, addon = fitBoth(stack, monkeypatch, taus_ns=(0.35, 1.0, 2.2, 5.0))
    assertAsGood(stack, cpu, addon, n_exp=4)
