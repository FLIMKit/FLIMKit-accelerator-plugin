import ctypes

import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.irf_tools import build_full_irf
from flimkit.FLIM.models import dist_reconvolution_model, period_grid_bins

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

N_BINS = 128
RES = 0.1e-9
UNIT = np.array([1e-9, 1e-9, 1e-9, 1e-9, 1.0, 1.0])

def prompt():
    t = np.arange(N_BINS, dtype=float)
    p = np.exp(-0.5 * ((t - 12.0) / 1.5) ** 2) + 1e-4
    return p / p.sum()

def cModel(p, dist_type, bg=0.0, period=None, shift=1.3, n_comp=2, unit=UNIT):
    n_grid = period_grid_bins(period, RES, N_BINS)
    irf = np.ascontiguousarray(np.pad(build_full_irf(prompt(), shift, 0.0, 0.0, 1.0, N_BINS),
                                      (0, n_grid - N_BINS)))
    out = np.zeros(N_BINS)
    rc = lib.flimkit_c_dist_model(np.ascontiguousarray(p, dtype=float), np.ascontiguousarray(unit),
                                  n_comp, 1 if dist_type == 'lorentzian' else 0, irf, n_grid, RES,
                                  0.0 if period is None else period, bg, N_BINS, out)
    assert rc == 0
    return out

def cpuModel(p, dist_type, bg=0.0, period=None, shift=1.3, n_comp=2, unit=UNIT):
    full = np.concatenate([np.asarray(p) * unit, [shift]])
    return dist_reconvolution_model(full, RES, N_BINS, prompt(), n_comp, dist_type, bg, False, False,
                                    rep_period_s=period)

CASES = [([0.8, 3.0, 0.2, 0.5, 500.0, 300.0], dict()),
         ([0.8, 3.0, 0.2, 0.5, 500.0, 300.0], dict(bg=4.0)),
         ([0.8, 3.0, 0.2, 0.5, 500.0, 300.0], dict(period=25e-9)),
         ([0.5, 2.0, 0.4, 1.5, 200.0, 900.0], dict(bg=1.0)),       # lower quadrature lifetime clamped
         ([1.0, 4.0, 1e-6, 0.3, 100.0, 0.0], dict())]              # a narrow one and an absent one

@pytest.mark.parametrize('dist_type', ['gaussian', 'lorentzian'])
@pytest.mark.parametrize('p,kw', CASES)
def test_the_model_matches_flimkit(dist_type, p, kw):
    a = cModel(p, dist_type, **kw)
    b = cpuModel(p, dist_type, **kw)
    assert np.allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())

def test_three_components_match_flimkit():
    unit = np.array([1e-9] * 6 + [1.0] * 3)
    p = [0.4, 1.5, 4.0, 0.1, 0.3, 0.6, 300.0, 200.0, 100.0]
    a = cModel(p, 'gaussian', n_comp=3, unit=unit)
    b = cpuModel(p, 'gaussian', n_comp=3, unit=unit)
    assert np.allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())
