import ctypes
import os
import sys
import time

import numpy as np

from flimkit.FLIM.fit_tools import TAU_FIT_UNIT_S, calibrated_from_terms, distribution_dof
from flimkit.GPU import PluginBackend
from flimkit.GPU._base import fit_window, subset_solvers
from flimkit.plugins import fit_backend
try:
    from flimkit.plugins import get_setting, register_setting
except ImportError:
    # FLIMKit 0.15.1 and older have no plugin settings: Auto, or FLIMKIT_ACCEL_DEVICE
    get_setting = None
    register_setting = None

__version__ = '0.10.1'
FLIMKIT_PLUGIN_API = 1
ABI_VERSION = 13
HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE_SETTING = 'accelerator.device'
DEVICE_LABEL = 'Accelerator add-on fits on'
DEVICES = [('auto', 'Auto: time both, use the faster'),
           ('cpu', 'CPU (C kernels)'),
           ('gpu', 'GPU (CUDA kernels)')]
AUTO_SAMPLE = {'nnls': 131072, 'grid': 65536, 'poisson': 65536, 'free-tau': 4096}
# Auto decides only on a batch at least this large; a nearly empty tile would time launch overheads
AUTO_MIN = {k: v // 8 for k, v in AUTO_SAMPLE.items()}

def device():
    env = os.environ.get('FLIMKIT_ACCEL_DEVICE', '').strip().lower()
    if env in ('auto', 'cpu', 'gpu'):
        return env
    if get_setting is not None:
        try:
            value = get_setting(DEVICE_SETTING)
        except Exception:
            value = None
        if value is not None:
            return value
    return 'auto'

_f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
_i64p = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
GRID_ARGS = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, _i64p, ctypes.c_int64, _i64p,
             ctypes.c_int64, _f64, ctypes.c_int64, _f64, ctypes.c_int64, _f64, _f64, _f64, _f64,
             ctypes.c_int64, ctypes.c_double,
             np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS'), _f64, _f64, _f64, _f64, _f64,
             np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')]

# the CUDA screen of the grid scans: float32 products in 32-term slices, so each is
# within (SCREEN_TK + 4) float32 roundings of |y| |w| (twice that kept as margin);
# a pixel with more candidates than SCREEN_MAX_CAND is scanned in full by C
SCREEN_TK = 32
SCREEN_EPS = 2.0 * (SCREEN_TK + 4) * 2.0 ** -24
SCREEN_MAX_CAND = 64

SKETCH = 64
SKETCH_MAX = 256
OVERSAMPLE = 10

def sketch_svd(scan, k):
    # randomised range finder with one orthogonalised power step, fixed seed
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(scan @ rng.standard_normal((scan.shape[1], k)))
    z, _ = np.linalg.qr(scan.T @ q)
    q, _ = np.linalg.qr(scan @ z)
    _, s, vt = np.linalg.svd(q.T @ scan, full_matrices=False)
    return s, vt

def reduced_basis(scan):
    # right singular vectors above numpy's pinv cutoff, or None when the rank is
    # too high for them to save work over direct dot products (a float32 basis,
    # whose rounding is full rank in float64). A large basis is sketched first:
    # 0.02 s instead of 0.4 s for 1500 x 2000. The sketch keeps OVERSAMPLE spare
    # directions so components at the cutoff are not dropped, and doubles up to
    # SKETCH_MAX when it fills; past that the scan is direct.
    n_grid, n_idx = scan.shape
    tol = max(scan.shape) * np.finfo(float).eps
    k = SKETCH
    while True:
        if min(scan.shape) <= 2 * k:
            _, s, vt = np.linalg.svd(scan, full_matrices=False)
            break
        s, vt = sketch_svd(scan, k)
        if s[0] <= 0.0 or (s > s[0] * tol).sum() <= k - OVERSAMPLE:
            break
        if 2 * k > SKETCH_MAX:
            return None
        k = 2 * k
    if s.size == 0 or s[0] <= 0.0:
        return vt[:1]
    r = max(1, int((s > s[0] * tol).sum()))
    if r * (n_idx + n_grid) >= n_grid * n_idx:
        return None
    return vt[:r]

def grid_tables(basis_fit, tvb_f=None, bb=None, direct=False):
    # per image, small: the scanned basis (TVB-projected when there is a TVB
    # profile), its row norms, and its SVD kept to rounding for the kernels
    basis = np.ascontiguousarray(basis_fit, dtype=np.float64)
    n_idx = basis.shape[1]
    up = np.zeros((2, n_idx))
    tvb = np.zeros(1)
    has_tvb = 0
    scan = basis
    if tvb_f is not None:
        tvb = np.ascontiguousarray(tvb_f, dtype=np.float64)
        U = np.column_stack([tvb, np.ones(n_idx)])
        up = np.linalg.pinv(U)
        scan = basis - (basis @ up.T) @ U.T
        has_tvb = 1
    if bb is None or tvb_f is not None:
        bb = np.maximum((scan ** 2).sum(axis=1), 1e-20)
    vt = None if direct == True else reduced_basis(scan)
    if vt is None:
        # direct: w is the scanned basis and there is no vt (r = 0)
        vt = np.zeros((0, n_idx))
        w = scan
    else:
        w = scan @ vt.T
    return dict(vt=np.ascontiguousarray(vt), w=np.ascontiguousarray(w),
                bb=np.ascontiguousarray(bb, dtype=np.float64), basis=basis, tvb=tvb,
                up=np.ascontiguousarray(up), has_tvb=has_tvb, scan=scan)

def screen_tables(t):
    # the scanned basis in float32 for the CUDA screen, and its float64 row norms
    return dict(w32=np.ascontiguousarray(t['scan'], dtype=np.float32),
                wnorm=np.sqrt((t['scan'] ** 2).sum(axis=1)))

def library_name():
    if sys.platform == 'win32':
        return 'flimkit_accelerator.dll'
    if sys.platform == 'darwin':
        return 'libflimkit_accelerator.dylib'
    return 'libflimkit_accelerator.so'

def cuda_library_name():
    if sys.platform == 'win32':
        return 'flimkit_accelerator_cuda.dll'
    return 'libflimkit_accelerator_cuda.so'

def load_cuda_library(path=None):
    if path is None:
        path = HERE + os.sep + cuda_library_name()
    if os.path.isfile(path) == False:
        return None
    try:
        lib = ctypes.CDLL(path)
        if lib.flimkit_cu_abi_version() != ABI_VERSION or lib.flimkit_cu_available() != 1:
            return None
    except OSError:
        return None
    f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    u8 = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
    i64p = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    i32p = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    i64 = ctypes.c_int64
    f = ctypes.c_double
    lib.flimkit_cu_free_tau.argtypes = [f64, f64, f64, i64, i64, i64, f64, i64p, i64, f, f, f64, i64, f,
                                        f64, f64, f64, i64, f, f64, f64, i32p, f64, f64, u8]
    lib.flimkit_cu_free_tau.restype = ctypes.c_int
    f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    lib.flimkit_cu_fixed_tau_poisson.argtypes = [f32, i64, i64, f64, i64, i64, f,
                                                 f64, f64, f64, f64, u8]
    lib.flimkit_cu_fixed_tau_poisson.restype = ctypes.c_int
    lib.flimkit_cu_fixed_tau_nnls.argtypes = [ctypes.c_void_p, i64, i64, i64p, i64, i64p, i64,
                                              f64, i64, f64, i64, f64, i64, f64, f, f64, f64,
                                              f64, f64, u8, i64]
    lib.flimkit_cu_fixed_tau_nnls.restype = ctypes.c_int
    lib.flimkit_cu_grid_screen.argtypes = [f32, i64, i64, f32, i64, f64, f64, f64, f, i64, i32p, i32p,
                                           i64]
    lib.flimkit_cu_grid_screen.restype = ctypes.c_int
    lib.flimkit_cu_device_count.restype = ctypes.c_int
    return lib

def load_library(path=None):
    if path is None:
        path = HERE + os.sep + library_name()
    if os.path.isfile(path) == False:
        return None
    lib = ctypes.CDLL(path)
    if lib.flimkit_c_abi_version() != ABI_VERSION:
        raise OSError(path + ' was built for another version of this add-on, run build.py again')
    f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    u8 = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
    i64p = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    i32p = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    i64 = ctypes.c_int64
    f = ctypes.c_double
    vp = ctypes.c_void_p
    lib.flimkit_c_row_sums.argtypes = [vp, i64, i64, i64, f64]
    lib.flimkit_c_row_sums.restype = ctypes.c_int
    lib.flimkit_c_fixed_tau_nnls.argtypes = [vp, i64, i64, i64p, i64, i64p, i64, f64, i64,
                                             f64, i64, f64, i64, f64, f, f64, f64, f64, f64, u8]
    lib.flimkit_c_fixed_tau_nnls.restype = ctypes.c_int
    lib.flimkit_c_grid_scan_1exp.argtypes = GRID_ARGS
    lib.flimkit_c_grid_scan_1exp.restype = ctypes.c_int
    lib.flimkit_c_fixed_tau_poisson.argtypes = [f32, i64, i64, f64, i64, i64, f,
                                                f64, f64, f64, f64, u8]
    lib.flimkit_c_fixed_tau_poisson.restype = ctypes.c_int
    lib.flimkit_c_free_tau.argtypes = [f64, f64, f64, i64, i64, i64, f64, i64p, i64, f, f, f64, i64, f,
                                       f64, f64, f64, i64, f, f64, f64, i32p, f64, f64, u8]
    lib.flimkit_c_free_tau.restype = ctypes.c_int
    lib.flimkit_c_free_tau_prep.argtypes = [vp, i64, i64, i64p, i64, i64, f, f64, f64, f64]
    lib.flimkit_c_free_tau_prep.restype = ctypes.c_int
    lib.flimkit_c_dist_model.argtypes = [f64, f64, i64, i64, f64, i64, f, f, f, i64, f64]
    lib.flimkit_c_dist_model.restype = ctypes.c_int
    lib.flimkit_c_dist_fit.argtypes = [vp, i64, i64, i64p, i64, i64p, i64, f64, i64, f, f, i64,
                                       i64, f64, f64, f64, f64, i64, f, f, f64, f64, i32p,
                                       f64, f64, u8]
    lib.flimkit_c_dist_fit.restype = ctypes.c_int
    lib.flimkit_c_summed_cost.argtypes = [f64, i64, i64, i64, f64, f64, i64, i64, i64p, i64, f, f, f,
                                          i64, i64, i64, vp, i64, f, i64, vp, f64]
    lib.flimkit_c_summed_cost.restype = ctypes.c_int
    lib.flimkit_c_grid_prep32.argtypes = [vp, i64, i64, i64p, i64, i64p, i64, f64, f64, i64, f, f32, f64]
    lib.flimkit_c_grid_prep32.restype = ctypes.c_int
    lib.flimkit_c_grid_rescore.argtypes = GRID_ARGS + [i32p, i32p, i64]
    lib.flimkit_c_grid_rescore.restype = ctypes.c_int
    return lib

MAX_EXP = 3
# the C free-lifetime fit takes up to six; CUDA and the other kernels three
FREE_MAX_EXP = 6


DTYPES = {np.dtype('float32'): 0, np.dtype('float64'): 1,
          np.dtype('uint16'): 2, np.dtype('uint32'): 3}

def flat_image(stack):
    ny, nx, n_bins = stack.shape
    flat = stack.reshape(ny * nx, n_bins)
    if flat.dtype not in DTYPES or flat.flags['C_CONTIGUOUS'] == False:
        # the one copy, only for a dtype or layout the kernels can't read in place
        flat = np.ascontiguousarray(flat, dtype=np.float64)
    return flat


class CKernels(PluginBackend):
    estimators = ('nnls', 'poisson')
    free_tau_rep_period = True
    # the distribution scan is split into blocks, so FLIMKit's 1 GB limit need not apply
    dist_scan_blocked = True

    def __init__(self, lib, cuda=None):
        self._lib = lib
        self._cuda = cuda
        self._faster = {}

    def _run(self, name, key, n, c_fn, cu_fn, call):
        # call(fn, a0, a1) runs one kernel on pixels a0..a1 and returns its code
        use = 'C'
        if cu_fn is not None:
            choice = device()
            if choice == 'gpu':
                use = 'CUDA'
            elif choice == 'auto':
                use = self._timed(name, key, n, c_fn, cu_fn, call)
        if use == 'CUDA':
            rc = call(cu_fn, 0, n)
            # -3 is the data (N_sync too small), which C would refuse the same way
            if rc == 0 or rc == -3:
                return rc
            print('  [per-pixel] add-on CUDA ' + name + ' fit failed (' + str(rc)
                  + '), using the C kernel')
        return call(c_fn, 0, n)

    def _timed(self, name, key, n, c_fn, cu_fn, call):
        # Auto: time both kernels once per fit shape on a sample of the pixels
        if key in self._faster:
            return self._faster[key]
        if n < AUTO_MIN[name]:
            # too few pixels to time; fit on C and decide on a later, larger batch
            return 'C'
        m = min(n, AUTO_SAMPLE[name])
        call(cu_fn, 0, min(m, 256))
        t0 = time.perf_counter()
        rc = call(cu_fn, 0, m)
        t1 = time.perf_counter()
        call(c_fn, 0, m)
        t2 = time.perf_counter()
        use = 'CUDA' if rc == 0 and t1 - t0 < t2 - t1 else 'C'
        self._faster[key] = use
        print('  [per-pixel] add-on Auto: ' + name + ' fits on ' + use + ' (C '
              + str(round((t2 - t1) * 1000)) + ' ms, CUDA ' + str(round((t1 - t0) * 1000))
              + ' ms on ' + str(m) + ' pixels)')
        return use

    def __repr__(self):
        where = 'cuda+cpu' if self._cuda is not None else 'cpu'
        return ('CKernels(' + __version__ + ', ' + where + ', threads='
                + str(self._lib.flimkit_c_threads()) + ')')

    def _image(self, stack, min_photons):
        # the photon sums in one C pass: the intensity map and the pixels to fit
        ny, nx, n_bins = stack.shape
        flat = flat_image(stack)
        sums = np.empty(flat.shape[0])
        if self._lib.flimkit_c_row_sums(flat.ctypes.data, DTYPES[flat.dtype],
                                        flat.shape[0], n_bins, sums) != 0:
            return None
        intensity = sums.reshape(ny, nx).astype(np.zeros(1, stack.dtype).sum().dtype)
        return flat, intensity, np.flatnonzero(sums >= min_photons)

    def batch_grid_scan_1exp(self, stack, basis_grid, bb_grid, tau_grid, min_photons,
                             correct_pileup, n_sync_px, progress_callback=None,
                             tvb_profile=None, fit_tvb=False, fit_idx=None, **kwargs):
        ny, nx, n_bins = stack.shape
        win = fit_window(fit_idx, n_bins)
        idx = np.arange(n_bins, dtype=np.int64) if win is None else np.ascontiguousarray(win, dtype=np.int64)
        basis_grid = np.asarray(basis_grid)
        tau_grid = np.asarray(tau_grid, dtype=np.float64)
        if basis_grid.ndim != 2 or basis_grid.shape != (tau_grid.size, n_bins):
            return None
        image = self._image(stack, min_photons)
        if image is None:
            return None
        flat, intensity, valid_idx = image
        maps = self._init_maps(ny, nx, 1, intensity=intensity,
                               taus_fixed_ns=np.array([np.nan]), free_tau=True)
        with_tvb = fit_tvb == True and tvb_profile is not None
        if with_tvb == True:
            maps['tvb_scale'] = np.full((ny, nx), np.nan)
        if valid_idx.size == 0:
            return maps
        # bb_grid from FLIMKit is over all bins; the CPU scan uses the window, as grid_tables does
        t = grid_tables(np.asarray(basis_grid, dtype=np.float64)[:, idx],
                        np.asarray(tvb_profile, dtype=np.float64)[idx] if with_tvb == True else None)
        n_sync = float(n_sync_px) if (correct_pileup == True and n_sync_px > 0) else 0.0
        out = self._grid_scan(flat, valid_idx, idx, t, n_sync, ('grid', tau_grid.size))
        if out is None:
            return None
        best, amp, tvb, bg, numerator, expected, valid = out
        # fitters.py:1229-1245: only pixels with a positive amplitude, chi2 over n_idx - 2
        good = amp > 0
        yi, xi = np.unravel_index(valid_idx[good], (ny, nx))
        tau_ns = tau_grid[best[good]] * 1e9
        maps['tau_1'][yi, xi] = tau_ns
        maps['tau_mean_amp'][yi, xi] = tau_ns
        maps['tau_mean_int'][yi, xi] = tau_ns
        maps['alpha_1'][yi, xi] = amp[good]
        maps['frac_1'][yi, xi] = 1.0
        maps['chi2_r'][yi, xi] = numerator[good] / max(idx.size - 2, 1)
        maps['calibrated_chi2_r'][yi, xi] = calibrated_from_terms(
            numerator, expected, valid.astype(bool))[good]
        if with_tvb == True:
            maps['tvb_scale'][yi, xi] = tvb[good]
        if progress_callback is not None:
            progress_callback(valid_idx.size, valid_idx.size)
        return maps

    def _grid_scan(self, flat, valid_idx, idx, t, n_sync, kind):
        # the scan kernels on every valid pixel; None if the kernels refuse
        n_bins = flat.shape[1]
        pix = np.ascontiguousarray(valid_idx, dtype=np.int64)
        n = pix.size
        best = np.zeros(n, dtype=np.int32)
        amp = np.zeros(n)
        tvb = np.zeros(n)
        bg = np.zeros(n)
        numerator = np.zeros(n)
        expected = np.zeros(n)
        valid = np.zeros(n, dtype=np.uint8)
        head = [flat.ctypes.data, DTYPES[flat.dtype], n_bins]
        tables = [idx, idx.size, t['vt'], t['vt'].shape[0], t['w'], t['w'].shape[0], t['bb'],
                  t['basis'], t['tvb'], t['up'], t['has_tvb'], n_sync]
        # on the GPU: C prepares each pixel, CUDA screens every row in float32, and C
        # scores the rows the screen kept exactly as the full scan does
        cu_fn = None
        if self._cuda is not None:
            cu_fn = self._cuda.flimkit_cu_grid_screen
            sc = screen_tables(t)
        n_grid = t['bb'].size
        per_pixel = 4 * (idx.size + n_grid + SCREEN_MAX_CAND) + 16

        def outs(a0, a1):
            return [best[a0:a1], amp[a0:a1], tvb[a0:a1], bg[a0:a1], numerator[a0:a1],
                    expected[a0:a1], valid[a0:a1]]

        def block(b0, b1, dev):
            m = b1 - b0
            work32 = np.empty((m, idx.size), dtype=np.float32)
            dsq = np.empty(m)
            rc = self._lib.flimkit_c_grid_prep32(*(head + [pix[b0:b1], m, idx, idx.size, t['tvb'],
                                                           t['up'], t['has_tvb'], n_sync, work32, dsq]))
            if rc != 0:
                return rc
            count = np.empty(m, dtype=np.int32)
            cand = np.empty((m, SCREEN_MAX_CAND), dtype=np.int32)
            rc = cu_fn(work32, m, idx.size, sc['w32'], n_grid, sc['wnorm'], t['bb'], dsq,
                       SCREEN_EPS, SCREEN_MAX_CAND, count, cand, dev)
            if rc != 0:
                return rc
            return self._lib.flimkit_c_grid_rescore(*(head + [pix[b0:b1], m] + tables + outs(b0, b1)
                                                      + [count, cand, SCREEN_MAX_CAND]))

        def screened(a0, a1):
            # blocks dealt out to every card, one host thread each (ctypes drops the GIL)
            n_dev = max(1, int(self._cuda.flimkit_cu_device_count()))
            step = max(1024, min(int(self.block_bytes()) // per_pixel, -(-(a1 - a0) // n_dev)))
            starts = list(range(a0, a1, step))
            n_dev = min(n_dev, len(starts))

            def lane(dev):
                for b0 in starts[dev::n_dev]:
                    rc = block(b0, min(a1, b0 + step), dev)
                    if rc != 0:
                        return rc
                return 0
            if n_dev == 1:
                return lane(0)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(n_dev) as pool:
                codes = list(pool.map(lane, range(n_dev)))
            return next((rc for rc in codes if rc != 0), 0)

        def call(fn, a0, a1):
            if fn is cu_fn:
                return screened(a0, a1)
            return fn(*(head + [pix[a0:a1], a1 - a0] + tables + outs(a0, a1)))
        key = kind + (n_bins, idx.size, t['has_tvb'], n_sync > 0, flat.dtype.str)
        rc = self._run('grid', key, n, self._lib.flimkit_c_grid_scan_1exp, cu_fn, call)
        if rc == -3:
            raise ValueError('coates_pileup_correction needs the excitation-pulse count N_sync; '
                             'N_sync must exceed the photon count.')
        if rc != 0:
            return None
        return best, amp, tvb, bg, numerator, expected, valid

    def batch_dist_scan_unimodal(self, stack, basis, bb_grid, param_pairs, irf_fixed, tcspc_res,
                                 n_bins, dist_type, min_photons, progress_callback=None,
                                 tvb_profile=None, fit_tvb=False, fit_idx=None, **kwargs):
        # fitters.py:1786-1880: the lifetime scan over (centre, width) pairs, no pile-up
        ny, nx, n_stack = stack.shape
        win = fit_window(fit_idx, n_stack)
        idx = np.arange(n_stack, dtype=np.int64) if win is None else np.ascontiguousarray(win, dtype=np.int64)
        basis = np.asarray(basis)
        pairs = np.asarray(param_pairs)
        if (basis.ndim != 2 or basis.shape[1] != idx.size or np.size(bb_grid) != basis.shape[0]
                or pairs.ndim != 2 or pairs.shape[0] != basis.shape[0]):
            return None
        image = self._image(stack, min_photons)
        if image is None:
            return None
        flat, intensity, valid_idx = image
        if flat.dtype == np.float64:
            # the CPU distribution scan reads the stack as float32 (fitters.py:1808);
            # integer dtypes are exact in float32 and stay in place
            flat = np.ascontiguousarray(flat, dtype=np.float32)
        with_tvb = fit_tvb == True and tvb_profile is not None
        maps = dict(intensity=intensity)
        for key in ('tau_mean_amp', 'tau_mean_int', 'chi2_r', 'calibrated_chi2_r', 'tau_center_1',
                    'width_1', 'alpha_1', 'frac_1') + (('tvb_scale',) if with_tvb == True else ()):
            maps[key] = np.full((ny, nx), np.nan)
        if valid_idx.size == 0:
            return maps
        # the CPU scans the float32 basis in float64, with the hook's float32 row norms
        # without TVB and float64 norms of the projected basis with it. A float32 basis
        # is full rank in float64, so the SVD search would end in the direct scan anyway
        t = grid_tables(basis.astype(np.float64),
                        np.asarray(tvb_profile, dtype=np.float64)[idx] if with_tvb == True else None,
                        bb=np.asarray(bb_grid).astype(np.float64), direct=True)
        out = self._grid_scan(flat, valid_idx, idx, t, 0.0, ('dist', basis.shape[0]))
        if out is None:
            return None
        best, amp, tvb, bg, numerator, expected, valid = out
        calibrated = calibrated_from_terms(numerator, expected, valid.astype(bool))
        if with_tvb == True:
            # float32 arithmetic on the pairs, and only positive amplitudes, as the CPU's TVB branch
            good = amp > 0
            tau = pairs[best, 0]
            w = pairs[best, 1]
            dof = distribution_dof(idx.size, 1, True)
            maps['tvb_scale'].flat[valid_idx[good]] = tvb[good]
        else:
            good = np.ones(amp.size, dtype=bool)
            tau = pairs[best, 0].astype(np.float64)
            w = pairs[best, 1].astype(np.float64)
            dof = distribution_dof(idx.size, 1, False)
        at = valid_idx[good]
        tau = tau[good]
        w = w[good]
        maps['tau_center_1'].flat[at] = tau * 1e9
        maps['width_1'].flat[at] = w * 1e9
        maps['alpha_1'].flat[at] = amp[good]
        maps['frac_1'].flat[at] = 1.0
        maps['tau_mean_amp'].flat[at] = tau * 1e9
        maps['tau_mean_int'].flat[at] = (tau + w ** 2 / np.maximum(tau, 1e-15)) * 1e9
        maps['chi2_r'].flat[at] = numerator[good] / dof
        maps['calibrated_chi2_r'].flat[at] = calibrated[good]
        if progress_callback is not None:
            progress_callback(valid_idx.size, valid_idx.size)
        return maps

    def summed_de_cost(self, decay, irf_prompt, fit_idx, tcspc_res, n_bins, n_exp, bg_fixed,
                       has_tail, fit_bg, fit_sigma, cost_function='poisson', weights=None,
                       tvb_profile=None, fit_tvb=False, n_sync=None, rep_period_s=None, **kwargs):
        # models.py _DECostPoissonLogTau / _DECostLogTau for a whole DE population at once
        from flimkit.FLIM.models import period_grid_bins
        if n_exp < 1 or n_exp > FREE_MAX_EXP or cost_function not in ('poisson', 'chi2'):
            return None
        try:
            n_grid = period_grid_bins(rep_period_s, tcspc_res, n_bins)
        except ValueError:
            return None
        decay = np.ascontiguousarray(decay, dtype=np.float64)
        prompt = np.ascontiguousarray(irf_prompt, dtype=np.float64)
        idx = np.ascontiguousarray(fit_idx, dtype=np.int64)
        if decay.shape != (n_bins,) or prompt.shape != (n_bins,) or idx.size == 0:
            return None
        tvb = None
        if tvb_profile is not None:
            tvb = np.ascontiguousarray(tvb_profile, dtype=np.float64)
            if tvb.shape != (n_bins,):
                return None
        w = None
        if cost_function == 'chi2':
            w = np.ascontiguousarray(weights, dtype=np.float64)
            if w.shape != idx.shape:
                return None
        n_par = 2 * n_exp + 1 + int(fit_sigma) + int(fit_bg) + int(fit_tvb) + 2 * int(has_tail)
        period = float(rep_period_s) if rep_period_s else 0.0
        lib = self._lib

        def cost(X):
            X = np.asarray(X, dtype=np.float64)
            one = X.ndim == 1
            P = np.ascontiguousarray(X.reshape(n_par, -1).T)
            out = np.empty(P.shape[0])
            rc = lib.flimkit_c_summed_cost(
                P, P.shape[0], n_par, n_exp, decay, prompt, n_bins, n_grid, idx, idx.size,
                float(tcspc_res), period, float(bg_fixed), int(has_tail), int(fit_bg),
                int(fit_sigma), None if tvb is None else tvb.ctypes.data, int(fit_tvb),
                float(n_sync) if n_sync else 0.0, int(cost_function == 'chi2'),
                None if w is None else w.ctypes.data, out)
            if rc != 0:
                raise RuntimeError('the add-on summed cost failed (' + str(rc) + ')')
            return out[0] if one == True else out
        return cost

    def batch_dist_fit(self, stack, irf, tcspc_res, n_bins, n_components, dist_type, p0, lo, hi,
                       unit, min_photons, progress_callback=None, fit_idx=None, rep_period_s=None,
                       **kwargs):
        # fitters.py:1881-1975: every pixel fitted in C on the stack in place
        n_comp = int(n_components)
        if n_comp < 1 or n_comp > MAX_EXP:
            return None
        ny, nx, n_stack = stack.shape
        win = fit_window(fit_idx, n_stack)
        idx = np.arange(n_stack, dtype=np.int64) if win is None else np.ascontiguousarray(win, dtype=np.int64)
        irf = np.ascontiguousarray(irf, dtype=np.float64)
        p0, lo, hi, unit = [np.ascontiguousarray(v, dtype=np.float64) for v in (p0, lo, hi, unit)]
        if irf.ndim != 1 or irf.size < n_stack or any(v.shape != (3 * n_comp,) for v in (p0, lo, hi, unit)):
            return None
        if (lo < hi).all() == False:
            # SciPy refuses these bounds and the CPU leaves every pixel empty
            return None
        image = self._image(stack, min_photons)
        if image is None:
            return None
        flat, intensity, valid_idx = image
        if flat.dtype == np.float64:
            # the CPU reads the stack as float32 (fitters.py:1885)
            flat = np.ascontiguousarray(flat, dtype=np.float32)
        maps = dict(intensity=intensity)
        for key in ('tau_mean_amp', 'tau_mean_int', 'chi2_r', 'calibrated_chi2_r'):
            maps[key] = np.full((ny, nx), np.nan)
        for i in range(n_comp):
            for key in ('tau_center_', 'width_', 'alpha_', 'frac_'):
                maps[key + str(i + 1)] = np.full((ny, nx), np.nan)
        n = valid_idx.size
        if n == 0:
            return maps
        pix = np.ascontiguousarray(valid_idx, dtype=np.int64)
        out_p = np.zeros((n, 3 * n_comp))
        cost = np.zeros(n)
        nfev = np.zeros(n, dtype=np.int32)
        numerator = np.zeros(n)
        expected = np.zeros(n)
        valid = np.zeros(n, dtype=np.uint8)
        # SciPy's least_squares settings on the CPU path: max_nfev 500, ftol and xtol 1e-8.
        # In blocks, so the progress bar moves: a pixel takes milliseconds.
        block = max(1024, n // 100)
        for lo_px in range(0, n, block):
            hi_px = min(n, lo_px + block)
            rc = self._lib.flimkit_c_dist_fit(
                flat.ctypes.data, DTYPES[flat.dtype], n_stack, pix[lo_px:hi_px], hi_px - lo_px,
                idx, idx.size, irf, irf.size, float(tcspc_res),
                float(rep_period_s) if rep_period_s else 0.0, n_comp,
                0 if dist_type == 'gaussian' else 1, p0, lo, hi, unit, 500, 1e-8, 1e-8,
                out_p[lo_px:hi_px], cost[lo_px:hi_px], nfev[lo_px:hi_px], numerator[lo_px:hi_px],
                expected[lo_px:hi_px], valid[lo_px:hi_px])
            if rc != 0:
                return None
            if progress_callback is not None and hi_px < n:
                progress_callback(hi_px, n)
        sol = out_p * unit
        tau_cs = sol[:, :n_comp]
        ws = sol[:, n_comp:2 * n_comp]
        amps = sol[:, 2 * n_comp:]
        fracs = amps / np.maximum(amps.sum(axis=1), 1e-30)[:, None]
        maps['tau_mean_amp'].flat[pix] = (fracs * tau_cs).sum(axis=1) * 1e9
        maps['tau_mean_int'].flat[pix] = ((amps * tau_cs ** 2).sum(axis=1)
                                          / np.maximum((amps * tau_cs).sum(axis=1), 1e-30)) * 1e9
        maps['chi2_r'].flat[pix] = numerator / distribution_dof(idx.size, n_comp, False)
        maps['calibrated_chi2_r'].flat[pix] = calibrated_from_terms(numerator, expected,
                                                                    valid.astype(bool))
        for i in range(n_comp):
            maps['tau_center_' + str(i + 1)].flat[pix] = tau_cs[:, i] * 1e9
            maps['width_' + str(i + 1)].flat[pix] = ws[:, i] * 1e9
            maps['alpha_' + str(i + 1)].flat[pix] = amps[:, i]
            maps['frac_' + str(i + 1)].flat[pix] = fracs[:, i]
        if progress_callback is not None:
            progress_callback(n, n)
        return maps

    def batch_fixed_tau(self, stack, A, taus_fixed, min_photons, correct_pileup,
                        n_sync_px, progress_callback=None, tvb_profile=None,
                        fit_tvb=False, fit_idx=None, estimator='nnls', **kwargs):
        if estimator not in self.estimators or A.shape[1] > MAX_EXP:
            return None
        if estimator == 'poisson' and ((fit_tvb == True and tvb_profile is not None) or
                                       (correct_pileup == True and n_sync_px > 0)):
            return None
        ny, nx, n_bins = stack.shape
        n_exp = A.shape[1]
        image = self._image(stack, min_photons)
        if image is None:
            return None
        flat, intensity, valid_idx = image
        maps = self._init_maps(ny, nx, n_exp, intensity=intensity,
                               taus_fixed_ns=taus_fixed * 1e9, free_tau=False)
        if valid_idx.size == 0:
            return maps
        # the kernels index the row with these, so they must be in range
        win = fit_window(fit_idx, n_bins)
        idx = np.arange(n_bins, dtype=np.int64) if win is None else np.ascontiguousarray(win, dtype=np.int64)
        if estimator == 'poisson':
            # whole rows copy several times faster than the same bins through np.ix_
            rows = flat[valid_idx] if win is None else flat[np.ix_(valid_idx, idx)]
            decay = np.ascontiguousarray(rows, dtype=np.float32)
            A_used = np.ascontiguousarray(A[idx], dtype=np.float64)
            return self._fixed_tau_poisson(maps, valid_idx, decay, A_used, taus_fixed,
                                           ny, nx, progress_callback, kwargs)
        n_sync = float(n_sync_px) if (correct_pileup == True and n_sync_px > 0) else 0.0
        return self._fixed_tau_nnls(maps, flat, valid_idx, idx, A, taus_fixed,
                                    tvb_profile if fit_tvb == True else None, n_sync,
                                    ny, nx, progress_callback)

    def _fixed_tau_nnls(self, maps, flat, valid_idx, idx, A, taus_fixed, tvb_profile,
                        n_sync, ny, nx, progress_callback):
        n_bins = flat.shape[1]
        n_exp = A.shape[1]
        a = np.ascontiguousarray(A[idx], dtype=np.float64)
        cols = [a]
        has_tvb = 0
        tvb = np.zeros(1)
        if tvb_profile is not None:
            has_tvb = 1
            tvb = np.ascontiguousarray(np.asarray(tvb_profile, dtype=np.float64)[idx])
            cols = cols + [tvb[:, None], np.ones((idx.size, 1))]
        solvers, gram = subset_solvers(np.hstack(cols))
        n_cols = n_exp + 2 * has_tvb
        pix = np.ascontiguousarray(valid_idx, dtype=np.int64)
        n = pix.size
        coeffs = np.empty((n, n_cols))
        bg = np.empty(n)
        numerator = np.empty(n)
        expected = np.empty(n)
        valid = np.empty(n, dtype=np.uint8)
        head = [flat.ctypes.data, DTYPES[flat.dtype], n_bins]
        mid = [idx, idx.size, a, n_exp, tvb, has_tvb, np.ascontiguousarray(solvers),
               solvers.shape[0] // n_cols, np.ascontiguousarray(gram), n_sync]
        cu_fn = None if self._cuda is None else self._cuda.flimkit_cu_fixed_tau_nnls

        def call(fn, a0, a1):
            args = (head + [pix[a0:a1], a1 - a0] + mid
                    + [coeffs[a0:a1], bg[a0:a1], numerator[a0:a1], expected[a0:a1], valid[a0:a1]])
            if fn is cu_fn:
                args.append(int(self.block_bytes()))
            return fn(*args)
        key = ('nnls', n_cols, n_bins, idx.size, n_sync > 0, flat.dtype.str)
        rc = self._run('nnls', key, n, self._lib.flimkit_c_fixed_tau_nnls, cu_fn, call)
        if rc == -3:
            raise ValueError('coates_pileup_correction needs the excitation-pulse count N_sync; '
                             'N_sync must exceed the photon count.')
        if rc != 0:
            return None
        self._scatter_fixed_tau(maps, valid_idx=valid_idx, amps=coeffs[:, :n_exp], bg=bg,
                                decay_valid=None, A=a, taus_ns=taus_fixed * 1e9,
                                ny=ny, nx=nx,
                                tvb=coeffs[:, n_exp] if has_tvb == 1 else None,
                                tvb_profile=tvb if has_tvb == 1 else None,
                                chi2_parts=(numerator, expected, valid.astype(bool)))
        if progress_callback is not None:
            progress_callback(valid_idx.size, valid_idx.size)
        return maps

    def _fixed_tau_poisson(self, maps, valid_idx, decay, A_used, taus_fixed, ny, nx,
                           progress_callback, options):
        n = decay.shape[0]
        n_bins = decay.shape[1]
        n_exp = A_used.shape[1]
        a = np.ascontiguousarray(A_used, dtype=np.float64)
        iters = int(options.get('poisson_iters', 1500))
        tol = float(options.get('poisson_tol', 1e-7))
        amps = np.empty((n, n_exp))
        offset = np.empty(n)
        numerator = np.empty(n)
        expected = np.empty(n)
        valid = np.empty(n, dtype=np.uint8)
        cu_fn = None if self._cuda is None else self._cuda.flimkit_cu_fixed_tau_poisson

        def call(fn, a0, a1):
            return fn(decay[a0:a1], a1 - a0, n_bins, a, n_exp, iters, tol, amps[a0:a1],
                      offset[a0:a1], numerator[a0:a1], expected[a0:a1], valid[a0:a1])
        rc = self._run('poisson', ('poisson', n_exp, n_bins), n,
                       self._lib.flimkit_c_fixed_tau_poisson, cu_fn, call)
        if rc != 0:
            return None
        self._scatter_fixed_tau(maps, valid_idx=valid_idx, amps=amps, bg=offset,
                                decay_valid=decay, A=A_used, taus_ns=taus_fixed * 1e9,
                                ny=ny, nx=nx,
                                chi2_parts=(numerator, expected, valid.astype(bool)))
        if progress_callback is not None:
            progress_callback(valid_idx.size, valid_idx.size)
        return maps

    def batch_free_tau_fit(self, stack, irf_array, tcspc_res, taus_init, tau_min_s,
                           tau_max_s, n_exp, min_photons, correct_pileup, n_sync_px,
                           n_steps=50, lr=None, tvb_profile=None, fit_tvb=False,
                           fit_idx=None, n_sync_model=None, progress_callback=None,
                           max_iter=200, tol=1e-8, rep_period_s=None, bg_per_pixel=None, **kwargs):
        if n_exp < 1 or n_exp > FREE_MAX_EXP:
            return None
        with_tvb = fit_tvb == True and tvb_profile is not None
        ny, nx, n_bins = stack.shape
        if with_tvb == True and np.size(tvb_profile) != n_bins:
            # the kernel reads the profile at every fitted bin
            return None
        flat = flat_image(stack)
        # as FLIMKit's numba path selects pixels: the sum in the stack's own dtype
        valid_idx = np.flatnonzero(stack.reshape(ny * nx, n_bins).sum(axis=1) >= min_photons)
        maps = self._init_maps(ny, nx, n_exp, intensity=stack.sum(axis=2),
                               taus_fixed_ns=taus_init * 1e9, free_tau=True)
        if valid_idx.size == 0:
            return maps
        win = fit_window(fit_idx, n_bins)
        idx = np.arange(n_bins) if win is None else win
        idx = np.ascontiguousarray(idx, dtype=np.int64)
        irf = np.ascontiguousarray(irf_array, dtype=np.float64)
        dt = tcspc_res / TAU_FIT_UNIT_S
        period_bins = 0.0
        n_grid = n_bins
        if rep_period_s:
            from flimkit.FLIM.models import period_grid_bins
            n_grid = period_grid_bins(rep_period_s, tcspc_res, n_bins)
            period_bins = float(rep_period_s) / float(tcspc_res)
            irf = np.ascontiguousarray(np.pad(irf, (0, n_grid - n_bins)))
        # raw counts, the fitted decay (pile-up corrected) and its background, in C
        # from the stack in place, zero-padded to the period grid
        n = valid_idx.size
        pix = np.ascontiguousarray(valid_idx, dtype=np.int64)
        n_sync = float(n_sync_px) if (correct_pileup == True and n_sync_px > 0) else 0.0
        raw = np.empty((n, n_grid))
        data = np.empty((n, n_grid)) if n_sync > 0.0 else raw
        bg = np.empty(n)
        rc = self._lib.flimkit_c_free_tau_prep(flat.ctypes.data, DTYPES[flat.dtype], n_bins, pix, n,
                                               n_grid, n_sync, data, raw, bg)
        if rc == -3:
            raise ValueError('coates_pileup_correction needs the excitation-pulse count N_sync; '
                             'N_sync must exceed the photon count.')
        if rc != 0:
            return None
        if bg_per_pixel is not None:
            bg = np.full(n, float(bg_per_pixel))
        # FLIMKit starts and bounds the amplitudes from the whole image's maximum
        top = float(stack.max())
        amp_hi = top * 10.0
        p0 = np.ascontiguousarray(
            np.concatenate([taus_init / TAU_FIT_UNIT_S, np.full(n_exp, top / n_exp)]), dtype=np.float64)
        lo = np.ascontiguousarray(
            [float(tau_min_s) / TAU_FIT_UNIT_S] * n_exp + [0.0] * n_exp, dtype=np.float64)
        hi = np.ascontiguousarray(
            [float(tau_max_s) / TAU_FIT_UNIT_S] * n_exp + [amp_hi] * n_exp, dtype=np.float64)
        tvb = np.zeros(1)
        if with_tvb == True:
            # fitters.py: a TVB scale from 0 to the brightest pixel's photons, started at
            # the image's maximum, and no constant background
            tvb = np.ascontiguousarray(tvb_profile, dtype=np.float64)
            p0 = np.append(p0, top)
            lo = np.append(lo, 0.0)
            hi = np.append(hi, float(stack.sum(axis=2).max()))
        n_model = float(n_sync_model) if n_sync_model is not None else 0.0
        n_par = p0.size
        out_p = np.empty((n, n_par))
        out_cost = np.empty(n)
        out_iter = np.empty(n, dtype=np.int32)
        numerator = np.empty(n)
        expected = np.empty(n)
        valid = np.empty(n, dtype=np.uint8)
        # the CUDA kernel has neither a TVB, pile-up in the model nor more than three
        plain = with_tvb == False and n_model == 0.0 and n_exp <= MAX_EXP
        cu_fn = None if (self._cuda is None or plain == False) else self._cuda.flimkit_cu_free_tau

        def call(fn, a0, a1):
            return fn(data[a0:a1], raw[a0:a1], bg[a0:a1], a1 - a0, n_grid, n_exp, irf, idx,
                      idx.size, dt, period_bins, tvb, 1 if with_tvb == True else 0, n_model,
                      p0, lo, hi, max_iter, tol, out_p[a0:a1],
                      out_cost[a0:a1], out_iter[a0:a1], numerator[a0:a1], expected[a0:a1],
                      valid[a0:a1])
        rc = self._run('free-tau', ('free-tau', n_exp, n_grid, idx.size, period_bins > 0, plain), n,
                       self._lib.flimkit_c_free_tau, cu_fn, call)
        if rc != 0:
            return None
        taus = out_p[:, :n_exp]
        amps = out_p[:, n_exp:2 * n_exp]
        order = np.argsort(taus, axis=1)
        taus = np.take_along_axis(taus, order, 1) * TAU_FIT_UNIT_S
        amps = np.take_along_axis(amps, order, 1)
        # FLIMKit leaves a pixel whose amplitudes sum to zero or less empty
        ok = valid.astype(bool) & np.all(np.isfinite(out_p), axis=1) & (amps.sum(axis=1) > 0)
        dof = max(idx.size - 2 * n_exp, 1)
        calibrated = calibrated_from_terms(numerator, expected, ok)
        self._scatter_free_tau(
            maps, valid_idx=valid_idx[ok], taus_s=taus[ok], amps=amps[ok],
            chi2_r=numerator[ok] / dof, calibrated_values=calibrated[ok],
            ny=ny, nx=nx, n_exp=n_exp)
        if with_tvb == True:
            maps['tvb_scale'] = np.full((ny, nx), np.nan)
            maps['tvb_scale'].flat[valid_idx[ok]] = out_p[ok, 2 * n_exp]
        if progress_callback is not None:
            progress_callback(valid_idx.size, valid_idx.size)
        return maps

if register_setting is not None:
    register_setting(DEVICE_SETTING, DEVICE_LABEL, DEVICES, default='auto')

@fit_backend('accelerator',
             'FLIMKit accelerator ' + __version__ + ': C fixed-tau and free-tau (ctypes)',
             priority=100)
def make_backend():
    lib = load_library()
    return None if lib is None else CKernels(lib, load_cuda_library())
