import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from flimkit.FLIM.models import _DECostLogTau, _DECostPoissonLogTau, reconvolution_model

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

RES = 0.097e-9
N_BINS = 520
FIT_IDX = np.r_[3:200, 230:465]

def prompt():
    x = np.arange(N_BINS)
    g = np.exp(-0.5 * ((x - 11) / 1.5) ** 2) + 0.002 * np.exp(-0.5 * ((x - 60) / 20.0) ** 2)
    return g / g.sum()

def tvbProfile():
    x = np.arange(N_BINS)
    t = 1.0 + 0.3 * np.sin(x / 40.0)
    return t / t.sum()

def population(n_exp, extra, S, seed):
    rng = np.random.default_rng(seed)
    taus = rng.uniform(np.log10(0.1e-9), np.log10(15e-9), size=(n_exp, S))
    amps = rng.uniform(0.0, 4e5, size=(n_exp, S))
    rows = [taus, amps]
    for lo, hi in extra:
        rows.append(rng.uniform(lo, hi, size=(1, S)))
    return np.vstack(rows)

CASES = {
    'plain': dict(n_exp=3, fit_bg=True, extra=[(-2.0, 2.0), (0.0, 80.0)]),
    'fixed bg': dict(n_exp=2, fit_bg=False, extra=[(-2.0, 2.0)]),
    'sigma': dict(n_exp=3, fit_bg=True, fit_sigma=True, extra=[(-2.0, 2.0), (0.0, 3.0), (0.0, 80.0)]),
    'tail': dict(n_exp=2, fit_bg=True, has_tail=True, extra=[(-2.0, 2.0), (0.0, 80.0), (0.0, 0.2), (0.5, 30.0)]),
    'tvb': dict(n_exp=2, fit_bg=False, fit_tvb=True, extra=[(-2.0, 2.0), (0.0, 5e4)]),
    'tvb profile, scale fixed': dict(n_exp=2, fit_bg=True, tvb=True, extra=[(-2.0, 2.0), (0.0, 80.0)]),
    'pile-up': dict(n_exp=3, fit_bg=True, n_sync=3e6, extra=[(-2.0, 2.0), (0.0, 80.0)]),
    'period': dict(n_exp=2, fit_bg=True, rep_period_s=80e-9, extra=[(-2.0, 2.0), (0.0, 80.0)]),
    'one exponential': dict(n_exp=1, fit_bg=True, extra=[(-2.0, 2.0), (0.0, 80.0)]),
    'six exponentials': dict(n_exp=6, fit_bg=True, extra=[(-2.0, 2.0), (0.0, 80.0)]),
    'everything': dict(n_exp=3, fit_bg=True, fit_sigma=True, has_tail=True, fit_tvb=True, n_sync=3e6,
                       rep_period_s=80e-9,
                       extra=[(-2.0, 2.0), (0.0, 3.0), (0.0, 80.0), (0.0, 5e4), (0.0, 0.2), (0.5, 30.0)]),
}

def setUp(case, cost_function):
    c = dict(CASES[case])
    n_exp = c.pop('n_exp')
    extra = c.pop('extra')
    kw = dict(has_tail=c.get('has_tail', False), fit_bg=c.get('fit_bg', False),
              fit_sigma=c.get('fit_sigma', False), fit_tvb=c.get('fit_tvb', False),
              tvb_profile=tvbProfile() if (c.get('fit_tvb', False) == True or c.get('tvb', False) == True) else None,
              n_sync=c.get('n_sync'), rep_period_s=c.get('rep_period_s'))
    p_true = population(n_exp, extra, 1, 99)[:, 0]
    p_true[:n_exp] = 10.0 ** p_true[:n_exp]
    m = reconvolution_model(p_true, RES, N_BINS, prompt(), n_exp, 30.0, kw['has_tail'], kw['fit_bg'],
                            kw['fit_sigma'], tvb_profile=kw['tvb_profile'], fit_tvb=kw['fit_tvb'],
                            n_sync=kw['n_sync'], rep_period_s=kw['rep_period_s'])
    decay = np.random.default_rng(7).poisson(np.maximum(m, 0.0)).astype(float)
    weights = np.sqrt(np.maximum(decay[FIT_IDX], 1.0))
    args = (RES, N_BINS, prompt(), n_exp, 30.0, kw['has_tail'], kw['fit_bg'], kw['fit_sigma'], FIT_IDX, decay)
    extra_kw = dict(tvb_profile=kw['tvb_profile'], fit_tvb=kw['fit_tvb'], n_sync=kw['n_sync'],
                    rep_period_s=kw['rep_period_s'])
    if cost_function == 'poisson':
        ref = _DECostPoissonLogTau(*args, **extra_kw)
    else:
        ref = _DECostLogTau(*(args + (weights,)), **extra_kw)
    ours = plugin.CKernels(lib).summed_de_cost(
        decay, prompt(), FIT_IDX, RES, N_BINS, n_exp, 30.0, kw['has_tail'], kw['fit_bg'],
        kw['fit_sigma'], cost_function=cost_function, weights=weights, **extra_kw)
    return ref, ours, population(n_exp, extra, 64, 3)

@pytest.mark.parametrize('cost_function', ['poisson', 'chi2'])
@pytest.mark.parametrize('case', list(CASES))
def test_the_population_costs_match_flimkits(case, cost_function):
    ref, ours, X = setUp(case, cost_function)
    assert ours is not None
    want = np.array([ref(X[:, i]) for i in range(X.shape[1])])
    got = ours(X)
    assert got.shape == (X.shape[1],)
    np.testing.assert_allclose(got, want, rtol=1e-10)

def test_one_candidate_gives_one_cost():
    # SciPy's own polish hands a vectorised function a single vector
    ref, ours, X = setUp('plain', 'poisson')
    got = ours(X[:, 0])
    assert np.ndim(got) == 0
    np.testing.assert_allclose(got, ref(X[:, 0]), rtol=1e-10)

def test_sub_bin_sigma_is_not_broadened():
    # FLIMKit broadens the IRF only for sigma above 0.05 bins
    ref, ours, X = setUp('sigma', 'poisson')
    X[7, :] = np.linspace(0.0, 0.05, X.shape[1])
    want = np.array([ref(X[:, i]) for i in range(X.shape[1])])
    np.testing.assert_allclose(ours(X), want, rtol=1e-10)

def test_a_wide_sigma_reflects_past_both_ends():
    # a Gaussian wider than the histogram wraps the reflection more than once
    ref, ours, X = setUp('sigma', 'poisson')
    short = 40
    X[7, :] = 15.0
    idx = np.arange(3, short)
    decay = np.random.default_rng(2).poisson(50.0, short).astype(float)
    irf = prompt()[:short] / prompt()[:short].sum()
    ref = _DECostPoissonLogTau(RES, short, irf, 3, 30.0, False, True, True, idx, decay)
    ours = plugin.CKernels(lib).summed_de_cost(decay, irf, idx, RES, short, 3, 30.0, False, True, True)
    want = np.array([ref(X[:, i]) for i in range(X.shape[1])])
    np.testing.assert_allclose(ours(X), want, rtol=1e-10)

def test_a_tvb_profile_of_the_wrong_length_is_declined():
    decay = np.ones(N_BINS)
    got = plugin.CKernels(lib).summed_de_cost(decay, prompt(), FIT_IDX, RES, N_BINS, 2, 30.0, False,
                                              True, False, tvb_profile=np.ones(N_BINS - 1), fit_tvb=True)
    assert got is None

def test_more_exponentials_than_the_kernel_holds_are_declined():
    decay = np.ones(N_BINS)
    got = plugin.CKernels(lib).summed_de_cost(decay, prompt(), FIT_IDX, RES, N_BINS, 7, 30.0, False,
                                              True, False)
    assert got is None

def test_a_summed_fit_through_the_hook_gives_flimkits_lifetimes(monkeypatch):
    import contextlib, io
    from flimkit.FLIM import fitters
    from flimkit.GPU._base import GPUBackend
    if hasattr(GPUBackend, 'summed_de_cost') == False:
        pytest.skip('this FLIMKit has no summed_de_cost')
    p = np.array([4.0e-9, 0.8e-9, 2e4, 3e4, 0.0, 20.0])
    decay = np.random.default_rng(5).poisson(
        reconvolution_model(p, RES, N_BINS, prompt(), 2, 0.0, False, True, False)).astype(float)
    taus = []
    for backend in (None, plugin.CKernels(lib)):
        monkeypatch.setattr(fitters, '_gpu_backend_cache', backend)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            popt, summary = fitters.fit_summed(decay, RES, N_BINS, prompt(), False, True, False, 2,
                                               0.1, 15.0, workers=1)
        taus.append(popt[:2])
    assert 'DE cost on' in out.getvalue()
    np.testing.assert_allclose(taus[1], taus[0], atol=1e-13)
