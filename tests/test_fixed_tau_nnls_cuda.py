import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from test_fixed_tau_nnls import basis, make_stack, runNnls, tvb_profile

cuda = plugin.load_cuda_library()
pytestmark = pytest.mark.skipif(cuda is None, reason='no CUDA library or device')

N_BINS = 128

def caseStack(name, dtype='float32'):
    if name == 'two':
        A = basis([4.0, 20.0])
        amps = np.array([[3000.0, 1200.0]] * 25 + [[0.0, 1500.0]] * 25)
        return A, make_stack(A, amps, dtype=dtype), {}
    if name == 'three_window':
        A = basis([3.0, 15.0, 40.0])
        amps = np.array([[2000.0, 1000.0, 500.0]] * 50)
        return A, make_stack(A, amps, seed=2, dtype=dtype), {'idx': np.arange(30, 120)}
    if name == 'pileup':
        A = basis([4.0, 20.0])
        stack = make_stack(A, np.array([[3000.0, 1200.0]] * 40), seed=6, dtype=dtype)
        return A, stack, {'n_sync': 50.0 * float(stack.sum(axis=1).max())}
    if name == 'tvb_pileup':
        A = basis([3.0, 15.0, 40.0])
        tvb = tvb_profile()
        stack = make_stack(A, np.array([[2000.0, 1000.0, 500.0]] * 40), seed=9, tvb=tvb,
                           tvb_amp=4.0, dtype=dtype)
        return A, stack, {'tvb': tvb, 'n_sync': 40.0 * float(stack.sum(axis=1).max()),
                          'idx': np.arange(25, 110)}
    A = basis([10.0, 10.5, 40.0])
    return A, make_stack(A, np.array([[1000.0, 1000.0, 400.0]] * 30), seed=8, dtype=dtype), {}

def same(c_out, cu_out):
    assert cu_out[0] == 0 and c_out[0] == 0
    for x, y in zip(c_out[1:5], cu_out[1:5]):
        assert np.allclose(y, x, rtol=1e-10, atol=1e-10)
    assert np.array_equal(c_out[5], cu_out[5])

@pytest.mark.parametrize('name', ['two', 'three_window', 'pileup', 'tvb_pileup', 'collinear'])
@pytest.mark.parametrize('dtype', ['float32', 'float64', 'uint16', 'uint32'])
def test_cuda_matches_c(name, dtype):
    A, stack, kw = caseStack(name, dtype)
    same(runNnls(stack, A, **kw), runNnls(stack, A, cuda=cuda, **kw))

def test_cuda_many_blocks_match_one_block():
    A = basis([3.0, 15.0, 40.0])
    stack = make_stack(A, np.array([[2000.0, 1000.0, 500.0]] * 3000), seed=21)
    pix = np.arange(stack.shape[0])[::-1].copy()
    one = runNnls(stack, A, pix=pix, cuda=cuda)
    many = runNnls(stack, A, pix=pix, cuda=cuda, budget=64 * 1024)
    for x, y in zip(one, many):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    same(runNnls(stack, A, pix=pix), many)

def test_cuda_last_partial_block():
    A = basis([4.0, 20.0])
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 1001), seed=22, dtype='uint16')
    same(runNnls(stack, A), runNnls(stack, A, cuda=cuda, budget=64 * 1024))

def test_cuda_pileup_sync_too_small_returns_minus_3():
    A = basis([4.0, 20.0])
    stack = make_stack(A, np.array([[3000.0, 1200.0]] * 3), seed=11)
    assert runNnls(stack, A, n_sync=10.0, cuda=cuda)[0] == -3
