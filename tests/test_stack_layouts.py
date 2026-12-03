import numpy as np
import pytest

import test_dist_backend as dist
import test_fixed_tau_backend as fixed
import test_grid_backend as grid
from test_fixed_tau_backend import N_BINS, NX, NY, makeStack

pytestmark = fixed.pytestmark

def variants():
    base = makeStack([0.8, 3.0], [0.5, 0.5], seed=20)
    wide = np.zeros((NY, NX, 2 * N_BINS), dtype=np.float32)
    wide[:, :, ::2] = base
    return {'big-endian': base.astype('>f4'),
            'strided': wide[:, :, ::2],
            'fortran': np.asfortranarray(base),
            'int16': base.astype(np.int16)}

@pytest.mark.parametrize('name', list(variants()))
def test_nnls_reads_any_layout(name):
    stack = variants()[name]
    cpu, addon = fixed.fitBoth(stack, [0.8, 3.0], fixed.Spy(fixed.lib))
    fixed.assertSameMaps(cpu, addon)

@pytest.mark.parametrize('name', list(variants()))
def test_lifetime_scan_reads_any_layout(name):
    grid.assertSameMaps(*grid.fitBoth(variants()[name]))

@pytest.mark.parametrize('name', list(variants()))
def test_distribution_scan_reads_any_layout(name):
    dist.assertSame(*dist.fitBoth(variants()[name]))
