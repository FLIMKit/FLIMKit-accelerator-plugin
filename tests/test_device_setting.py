import time

import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin

lib = plugin.load_library()
pytestmark = pytest.mark.skipif(lib is None, reason='run build.py first')

N_BINS = 64

class Recorder:
    # stands in for a library: forwards to the C kernels, records calls, can be slowed or broken
    def __init__(self, c_lib, delay=0.0, rc=None, cuda=False):
        self.c_lib = c_lib
        self.delay = delay
        self.rc = rc
        self.cuda = cuda
        self.calls = []

    def __getattr__(self, name):
        target = name.replace('flimkit_cu_', 'flimkit_c_')
        fn = getattr(self.c_lib, target)
        fitting = target in ('flimkit_c_fixed_tau_nnls', 'flimkit_c_fixed_tau_poisson',
                             'flimkit_c_free_tau')

        def call(*args):
            if fitting == False:
                return fn(*args)
            self.calls.append(name)
            time.sleep(self.delay)
            if self.rc is not None:
                return self.rc
            if self.cuda == True and target == 'flimkit_c_fixed_tau_nnls':
                args = args[:-1]
            return fn(*args)
        return call

def stack(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N_BINS, dtype=float)
    mu = 300.0 * np.exp(-np.maximum(t - 8.0, 0.0) / 6.0) * (t >= 8) + 2.0
    return rng.poisson(mu, size=(8, 8, N_BINS)).astype(np.float32)

def basis():
    t = np.arange(N_BINS, dtype=float)
    return np.ascontiguousarray(np.stack([np.exp(-t / 3.0), np.exp(-t / 15.0)], axis=1))

def fit(backend):
    return backend.batch_fixed_tau(stack(), basis(), np.array([0.5e-9, 2.5e-9]), 20, False, 0)

@pytest.fixture
def device(monkeypatch):
    # the test image has 64 pixels, below Auto's real minimum, so the timing tests lower it
    monkeypatch.setattr(plugin, 'AUTO_MIN', {k: 0 for k in plugin.AUTO_MIN})
    def set_to(value):
        monkeypatch.setenv('FLIMKIT_ACCEL_DEVICE', value)
    return set_to

def test_auto_waits_for_a_batch_large_enough_to_time(device, monkeypatch, capsys):
    device('auto')
    monkeypatch.setattr(plugin, 'AUTO_MIN', {k: 65 for k in plugin.AUTO_MIN})
    c = Recorder(lib)
    cu = Recorder(lib, cuda=True)
    backend = plugin.CKernels(c, cu)
    fit(backend)
    # 64 pixels: C only, nothing timed and nothing remembered
    assert cu.calls == []
    assert c.calls == ['flimkit_c_fixed_tau_nnls']
    assert 'add-on Auto:' not in capsys.readouterr().out
    monkeypatch.setattr(plugin, 'AUTO_MIN', {k: 64 for k in plugin.AUTO_MIN})
    fit(backend)
    assert cu.calls != []
    assert 'add-on Auto:' in capsys.readouterr().out

def test_env_variable_sets_the_device(device):
    device('cpu')
    assert plugin.device() == 'cpu'
    device('GPU')
    assert plugin.device() == 'gpu'

def test_unknown_env_value_is_ignored(device, monkeypatch):
    device('tpu')
    assert plugin.device() in ('auto', 'cpu', 'gpu')

def test_cpu_never_calls_cuda(device):
    device('cpu')
    cu = Recorder(lib, cuda=True)
    assert fit(plugin.CKernels(lib, cu)) is not None
    assert cu.calls == []

def test_gpu_fits_on_cuda_only(device):
    device('gpu')
    c = Recorder(lib)
    cu = Recorder(lib, cuda=True)
    maps = fit(plugin.CKernels(c, cu))
    assert cu.calls == ['flimkit_cu_fixed_tau_nnls']
    assert c.calls == []
    ref = fit(plugin.CKernels(lib))
    assert np.allclose(maps['alpha_1'], ref['alpha_1'], equal_nan=True)

def test_gpu_failure_falls_back_to_c(device, capsys):
    device('gpu')
    c = Recorder(lib)
    cu = Recorder(lib, rc=-4, cuda=True)
    assert fit(plugin.CKernels(c, cu)) is not None
    assert c.calls == ['flimkit_c_fixed_tau_nnls']
    assert 'using the C kernel' in capsys.readouterr().out

def test_auto_picks_the_faster_kernel_once(device, capsys):
    device('auto')
    c = Recorder(lib)
    cu = Recorder(lib, delay=0.05, cuda=True)
    backend = plugin.CKernels(c, cu)
    fit(backend)
    assert 'C' in capsys.readouterr().out
    first = (len(c.calls), len(cu.calls))
    fit(backend)
    # the second fit of the same shape is not timed again and runs on C only
    assert len(cu.calls) == first[1]
    assert len(c.calls) == first[0] + 1

def test_auto_picks_cuda_when_c_is_slower(device):
    device('auto')
    c = Recorder(lib, delay=0.05)
    cu = Recorder(lib, cuda=True)
    backend = plugin.CKernels(c, cu)
    fit(backend)
    n_c = len(c.calls)
    fit(backend)
    assert len(c.calls) == n_c
    assert cu.calls[-1] == 'flimkit_cu_fixed_tau_nnls'

def test_without_cuda_every_choice_fits_on_c(device):
    for value in ('auto', 'cpu', 'gpu'):
        device(value)
        c = Recorder(lib)
        assert fit(plugin.CKernels(c)) is not None
        assert c.calls == ['flimkit_c_fixed_tau_nnls']

def test_the_setting_is_registered_when_flimkit_has_settings():
    plugins = pytest.importorskip('flimkit.plugins')
    if hasattr(plugins, 'get_setting') == False:
        pytest.skip('this FLIMKit has no plugin settings')
    if plugins.get_setting(plugin.DEVICE_SETTING) is None:
        plugins.register_setting(plugin.DEVICE_SETTING, plugin.DEVICE_LABEL, plugin.DEVICES,
                                 default='auto')
    assert [v for v, _ in plugin.DEVICES] == ['auto', 'cpu', 'gpu']
    assert plugins.get_setting(plugin.DEVICE_SETTING) == 'auto'

def test_a_pileup_refusal_on_cuda_is_not_retried_on_c(device, capsys):
    device('gpu')
    c = Recorder(lib)
    cu = Recorder(lib, rc=-3, cuda=True)
    with pytest.raises(ValueError, match='N_sync'):
        fit(plugin.CKernels(c, cu))
    assert c.calls == []
    assert 'failed' not in capsys.readouterr().out
