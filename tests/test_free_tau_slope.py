import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

N, DT = 256, 0.05
LO = np.array([0.05, 0.05, 0.0, 0.0])
HI = np.array([20.0, 20.0, 1e6, 1e6])

def irf():
    t = np.arange(N)
    g = np.exp(-0.5 * ((t - 20) / 1.5) ** 2)
    return g / g.sum()

def conv(tau):
    t = np.arange(N)
    return np.real(np.fft.ifft(np.fft.fft(np.exp(-t * DT / tau)) * np.fft.fft(irf())))

def data(photons, shift, n=30):
    m0 = conv(0.5) + conv(3.0)
    m0 = m0 / m0.sum() * photons
    return np.random.default_rng(0).poisson(m0, size=(n, N)).astype(float) + shift

def cFit(d, p0):
    n = d.shape[0]
    out = dict(p=np.zeros((n, 4)), cost=np.zeros(n), it=np.zeros(n, dtype=np.int32),
               num=np.zeros(n), exp=np.zeros(n), valid=np.zeros(n, dtype=np.uint8))
    d = np.ascontiguousarray(d)
    rc = lib.flimkit_c_free_tau(d, np.ascontiguousarray(np.maximum(d, 0.0)), np.zeros(n), n, N, 2,
                                irf(), np.arange(N, dtype=np.int64), N, DT, 0.0, np.zeros(1), 0, 0.0, p0, LO, HI, 200,
                                1e-8, out['p'], out['cost'], out['it'], out['num'], out['exp'],
                                out['valid'])
    assert rc == 0
    return out['p']

def deviance(p, d):
    m = np.maximum(p[2] * conv(p[0]) + p[3] * conv(p[1]), 1e-12)
    return 2.0 * np.sum(np.where(d > 0, m - d + d * np.log(np.where(d > 0, d, 1.0) / m), m))

@pytest.mark.parametrize('photons,shift', [(100, 0.0), (1000, 0.0), (2000, -1.0)])
def test_the_c_fit_reaches_the_deviance_minimum(photons, shift):
    from scipy.optimize import minimize
    d = data(photons, shift)
    p = cFit(d, np.array([0.6, 2.5, photons / 40.0, photons / 40.0]))
    for b in range(d.shape[0]):
        r = minimize(deviance, p[b], args=(d[b],), method='L-BFGS-B', bounds=list(zip(LO, HI)),
                     options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
        assert deviance(p[b], d[b]) - r.fun < 0.01, b

def test_the_c_fit_matches_flimkits_numba_fit():
    nb = pytest.importorskip('flimkit.FLIM.nb_freetau')
    d = data(300, 0.0)
    p0 = np.array([0.6, 2.5, 7.5, 7.5])
    ref, _, _ = nb.fitFreeTau(d, np.maximum(d, 0.0), np.zeros(d.shape[0]), irf(), np.arange(N), DT,
                              p0, LO, HI, 200, 1e-8)
    assert np.allclose(cFit(d, p0), ref, rtol=1e-9, atol=1e-12)
