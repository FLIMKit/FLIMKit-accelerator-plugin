import numpy as np
import pytest

import flimkit_accelerator_plugin as plugin
from test_grid_scan import makeStack, runScan, tvbProfile

cuda = plugin.load_cuda_library()
pytestmark = pytest.mark.skipif(cuda is None, reason='no CUDA library or device')

CASES = {
    'plain': dict(),
    'window': dict(idx=np.arange(22, 120)),
    'pileup': dict(n_sync='auto', idx=np.arange(15, 125)),
    'tvb': dict(tvb=True),
    'tvb_pileup': dict(tvb=True, n_sync='auto'),
}

def args(name, stack):
    kw = dict(CASES[name])
    if kw.get('tvb') == True:
        kw['tvb'] = tvbProfile()
    if kw.get('n_sync') == 'auto':
        kw['n_sync'] = 50.0 * float(stack.sum(axis=1).max())
    return kw

def same(c, cu):
    assert c[0] == 0 and cu[0] == 0
    assert np.array_equal(c[1]['best'], cu[1]['best'])
    assert np.array_equal(c[1]['valid'], cu[1]['valid'])
    for key in ('amp', 'tvb', 'bg', 'num', 'exp'):
        assert np.allclose(c[1][key], cu[1][key], rtol=1e-10, atol=1e-10), key

@pytest.mark.parametrize('name', sorted(CASES))
@pytest.mark.parametrize('dtype', ['float32', 'float64', 'uint16', 'uint32'])
def test_cuda_matches_c(name, dtype):
    stack = np.ascontiguousarray(makeStack(n=200, seed=3, tvb_counts=4.0 if 'tvb' in name else 0.0)
                                 .astype(dtype))
    kw = args(name, stack)
    same(runScan(stack, **kw), runScan(stack, cuda=cuda, **kw))

def test_cuda_many_blocks_match_one_block():
    stack = makeStack(n=3000, seed=21)
    one = runScan(stack, cuda=cuda)
    many = runScan(stack, cuda=cuda, budget=64 * 1024)
    for key in one[1]:
        assert np.array_equal(one[1][key], many[1][key]), key
    same(runScan(stack), many)

def test_cuda_pileup_sync_too_small_returns_minus_3():
    assert runScan(makeStack(n=3, seed=9), n_sync=10.0, cuda=cuda)[0] == -3
