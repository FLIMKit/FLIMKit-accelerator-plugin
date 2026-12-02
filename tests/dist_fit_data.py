import numpy as np

from flimkit.FLIM.models import dist_reconvolution_model

N_BINS = 128
RES = 0.1e-9

def prompt():
    t = np.arange(N_BINS, dtype=float)
    p = np.exp(-0.5 * ((t - 12.0) / 1.5) ** 2) + 1e-4
    return p / p.sum()

def truth(n_comp):
    if n_comp == 2:
        return np.array([0.8e-9, 3.0e-9]), np.array([0.15e-9, 0.4e-9]), np.array([0.5, 0.5])
    return np.array([0.4e-9, 1.5e-9, 4.5e-9]), np.array([0.1e-9, 0.2e-9, 0.6e-9]), np.array([0.3, 0.4, 0.3])

def makeStack(n_comp=2, dist_type='gaussian', ny=4, nx=4, peak=2000.0, bg=3.0, seed=0,
              dtype=np.float32, period=None, params=None):
    c, w, a = truth(n_comp) if params is None else params
    p = np.concatenate([c, w, a, [1.0]])
    model = dist_reconvolution_model(p, RES, N_BINS, prompt(), n_comp, dist_type, 0.0, False, False,
                                     rep_period_s=period)
    model = model / model.max() * peak + bg
    rng = np.random.default_rng(seed)
    return rng.poisson(model, size=(ny, nx, N_BINS)).astype(dtype)

def globalPopt(n_comp):
    c, w, a = truth(n_comp)
    # a start near the truth but not on it, as a summed fit would give
    return np.concatenate([c * 1.1, w * 0.9, a, [1.0]])
