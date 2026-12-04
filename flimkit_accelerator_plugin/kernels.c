/* FLIMKit add-on fit kernels in C, loaded through ctypes.
 *
 * flimkit_c_fixed_tau_nnls: exact fixed-lifetime NNLS over every column subset,
 *                      from raw counts in the image's own dtype (nnls_core.h).
 * flimkit_c_row_sums:  per-pixel photon sums, one pass.
 * flimkit_c_grid_scan_1exp: the one-exponential lifetime grid scan (grid_core.h).
 * flimkit_c_fixed_tau_poisson: the same fixed lifetimes, amplitudes and a constant
 *                      offset by Poisson maximum likelihood (EM over the non-zero
 *                      bins), one pixel per iteration.
 * flimkit_c_free_tau:  per-pixel free-lifetime reconvolution fit, up to three
 *                      exponentials, the same projected Levenberg-Marquardt and
 *                      the same step sequence as FLIMKit's numba kernel.
 * Both reproduce FLIMKit's own arithmetic, so the maps agree to rounding.
 *
 * Threads are pthreads, or CreateThread on Windows, rather than OpenMP. A
 * second OpenMP runtime in the process aborts it, and PyTorch carries its own,
 * so an OpenMP build of these kernels dies with OMP: Error #15 as soon as
 * either runtime initialises second. Threads take chunks from a shared counter
 * rather than one block each, because slow pixels cluster in real images.
 * FLIMKIT_C_THREADS caps the pool. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define MAX_EXP 3
#define MAX_P (2 * MAX_EXP)
#define CHUNK 256

#include "nnls_core.h"
#include "grid_core.h"
#include "dist_core.h"

EXPORT int flimkit_c_abi_version(void) { return 13; }

static int cpu_count(void)
{
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (int)info.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

EXPORT int flimkit_c_threads(void)
{
    const char *env = getenv("FLIMKIT_C_THREADS");
    int n = cpu_count();
    if (env != NULL) {
        int want = atoi(env);
        if (want > 0 && want < n)
            n = want;
    }
    return n < 1 ? 1 : n;
}

typedef void (*chunk_fn)(void *work, void *local, int64_t lo, int64_t hi);
typedef void *(*local_new_fn)(void *work);

typedef struct {
    chunk_fn fn;
    local_new_fn local_new;
    void *work;
    int64_t n;
    int64_t next;
    int64_t chunk;
#if defined(_WIN32)
    CRITICAL_SECTION lock;
#else
    pthread_mutex_t lock;
#endif
    int failed;
} pool_t;

static int64_t pool_take(pool_t *p)
{
    int64_t lo;
#if defined(_WIN32)
    EnterCriticalSection(&p->lock);
    lo = p->next;
    p->next += p->chunk;
    LeaveCriticalSection(&p->lock);
#else
    pthread_mutex_lock(&p->lock);
    lo = p->next;
    p->next += p->chunk;
    pthread_mutex_unlock(&p->lock);
#endif
    return lo;
}

static void pool_run(pool_t *p)
{
    void *local = NULL;
    if (p->local_new != NULL) {
        local = p->local_new(p->work);
        if (local == NULL) {
            p->failed = 1;
            return;
        }
    }
    for (;;) {
        int64_t lo = pool_take(p);
        if (lo >= p->n)
            break;
        int64_t hi = lo + p->chunk < p->n ? lo + p->chunk : p->n;
        p->fn(p->work, local, lo, hi);
    }
    free(local);
}

#if defined(_WIN32)
static DWORD WINAPI pool_entry(LPVOID arg)
{
    pool_run((pool_t *)arg);
    return 0;
}
#else
static void *pool_entry(void *arg)
{
    pool_run((pool_t *)arg);
    return NULL;
}
#endif

/* threads take chunk items at a time from a shared counter */
static int parallel_for_chunked(chunk_fn fn, local_new_fn local_new, void *work, int64_t n,
                                int64_t chunk)
{
    if (n < 1)
        return 0;
    pool_t p;
    p.chunk = chunk;
    p.fn = fn;
    p.local_new = local_new;
    p.work = work;
    p.n = n;
    p.next = 0;
    p.failed = 0;
#if defined(_WIN32)
    InitializeCriticalSection(&p.lock);
#else
    pthread_mutex_init(&p.lock, NULL);
#endif
    int n_threads = flimkit_c_threads();
    if ((int64_t)n_threads * chunk > n)
        n_threads = (int)((n + chunk - 1) / chunk);
    if (n_threads < 1)
        n_threads = 1;
#if defined(_WIN32)
    HANDLE *handles = (HANDLE *)malloc((size_t)n_threads * sizeof(HANDLE));
#else
    pthread_t *handles = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
#endif
    int started = 0;
    if (handles != NULL) {
        for (int t = 0; t + 1 < n_threads; t++) {
#if defined(_WIN32)
            handles[t] = CreateThread(NULL, 0, pool_entry, &p, 0, NULL);
            if (handles[t] == NULL)
                break;
#else
            if (pthread_create(&handles[t], NULL, pool_entry, &p) != 0)
                break;
#endif
            started++;
        }
    }
    pool_run(&p);
    for (int t = 0; t < started; t++) {
#if defined(_WIN32)
        WaitForSingleObject(handles[t], INFINITE);
        CloseHandle(handles[t]);
#else
        pthread_join(handles[t], NULL);
#endif
    }
    free(handles);
#if defined(_WIN32)
    DeleteCriticalSection(&p.lock);
#else
    pthread_mutex_destroy(&p.lock);
#endif
    return p.failed == 1 ? -2 : 0;
}

static int parallel_for(chunk_fn fn, local_new_fn local_new, void *work, int64_t n)
{
    /* CHUNK pixels a take, fewer on a small image so every thread gets about four */
    int64_t per = n / (4 * (int64_t)flimkit_c_threads());
    return parallel_for_chunked(fn, local_new, work, n, per < 1 ? 1 : (per < CHUNK ? per : CHUNK));
}

typedef struct {
    const void *stack;
    int64_t dtype;
    int64_t n_bins;
    double *sums;
} sums_t;

static void sums_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    const sums_t *g = (const sums_t *)work;
    double *row = (double *)local;
    for (int64_t r = lo; r < hi; r++) {
        load_row(g->stack, g->dtype, r, g->n_bins, row);
        double s = 0.0;
        for (int64_t k = 0; k < g->n_bins; k++)
            s += row[k];
        g->sums[r] = s;
    }
}

static void *sums_local(void *work)
{
    return malloc((size_t)((const sums_t *)work)->n_bins * sizeof(double));
}

/* per-pixel photon sums in one pass over the image, in its own dtype */
EXPORT int flimkit_c_row_sums(const void *stack, int64_t dtype, int64_t n_rows,
                              int64_t n_bins, double *sums)
{
    if (dtype_ok(dtype) == 0 || n_bins < 1)
        return -1;
    sums_t g;
    g.stack = stack;
    g.dtype = dtype;
    g.n_bins = n_bins;
    g.sums = sums;
    return parallel_for(sums_chunk, sums_local, &g, n_rows);
}

typedef struct {
    const void *stack;
    int64_t dtype;
    int64_t n_bins;
    const int64_t *pix;
    const int64_t *idx;
    int64_t n_idx;
    const double *a;
    int64_t n_exp;
    const double *tvb;
    int64_t has_tvb;
    const double *solvers;
    int64_t n_sub;
    const double *gram;
    double n_sync;
    double *coeffs;
    double *bg;
    double *numerator;
    double *expected;
    uint8_t *valid;
    volatile int pileup_failed;
} nnls_t;

static void *nnls_local(void *work)
{
    return malloc((size_t)(3 * ((const nnls_t *)work)->n_bins) * sizeof(double));
}

static void nnls_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    nnls_t *g = (nnls_t *)work;
    int64_t n_bins = g->n_bins, n_cols = g->n_exp + 2 * g->has_tvb;
    double *row = (double *)local, *scratch = row + n_bins, *y = scratch + n_bins;
    for (int64_t p = lo; p < hi; p++) {
        load_row(g->stack, g->dtype, g->pix[p], n_bins, row);
        if (fit_pixel(row, n_bins, g->idx, g->n_idx, g->a, g->n_exp, g->tvb, g->has_tvb,
                      g->solvers, g->n_sub, g->gram, g->n_sync, scratch, y, 1,
                      g->coeffs + p * n_cols, g->bg + p, g->numerator + p,
                      g->expected + p, g->valid + p) != 0)
            g->pileup_failed = 1;
    }
}

/* Exact fixed-lifetime NNLS (FLIMKit's pick_nnls over every column subset),
 * from raw counts: background, Coates pile-up, fit window and chi-square terms
 * all here, reading the image in place.
 * stack     n_rows x n_bins, C order, dtype DT_F32/F64/U16/U32, never copied
 * pix       n_pix int64, the rows to fit
 * idx       n_idx int64, fit window
 * a         n_idx x n_exp float64, windowed basis
 * tvb       n_idx float64, windowed TVB profile, read when has_tvb == 1
 * solvers, gram  FLIMKit subset_solvers([a | tvb | 1]); n_sub = 2^n_cols - 1
 * n_sync    pulses per pixel for Coates, 0 = off
 * coeffs    n_pix x n_cols, [amps, tvb, constant] with TVB; bg n_pix (estimate, or the constant)
 * returns 0, -1 bad arguments, -2 thread failure, -3 n_sync <= a pixel's photons */
EXPORT int flimkit_c_fixed_tau_nnls(
    const void *stack, int64_t dtype, int64_t n_bins,
    const int64_t *pix, int64_t n_pix,
    const int64_t *idx, int64_t n_idx,
    const double *a, int64_t n_exp,
    const double *tvb, int64_t has_tvb,
    const double *solvers, int64_t n_sub, const double *gram,
    double n_sync,
    double *coeffs, double *bg,
    double *numerator, double *expected, uint8_t *valid)
{
    int64_t n_cols = n_exp + 2 * (has_tvb == 1 ? 1 : 0);
    if (dtype_ok(dtype) == 0 || n_exp < 1 || n_cols > MAX_COLS || n_sub != (1 << n_cols) - 1
            || n_idx < 1 || n_idx > n_bins)
        return -1;
    nnls_t g;
    g.stack = stack;
    g.dtype = dtype;
    g.n_bins = n_bins;
    g.pix = pix;
    g.idx = idx;
    g.n_idx = n_idx;
    g.a = a;
    g.n_exp = n_exp;
    g.tvb = tvb;
    g.has_tvb = has_tvb == 1 ? 1 : 0;
    g.solvers = solvers;
    g.n_sub = n_sub;
    g.gram = gram;
    g.n_sync = n_sync;
    g.coeffs = coeffs;
    g.bg = bg;
    g.numerator = numerator;
    g.expected = expected;
    g.valid = valid;
    g.pileup_failed = 0;
    int rc = parallel_for(nnls_chunk, nnls_local, &g, n_pix);
    if (rc != 0)
        return rc;
    return g.pileup_failed == 1 ? -3 : 0;
}

typedef struct {
    const float *decay;
    int64_t n_bins;
    const double *a;
    int64_t n_exp;
    const double *colsum;
    int64_t iters;
    double tol;
    double *amps;
    double *offset;
    double *numerator;
    double *expected;
    uint8_t *valid;
} poisson_t;

static void *poisson_local(void *work)
{
    const poisson_t *g = (const poisson_t *)work;
    return malloc((size_t)g->n_bins * sizeof(int32_t));
}

static void poisson_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    const poisson_t *g = (const poisson_t *)work;
    int32_t *idx = (int32_t *)local;
    int64_t n_bins = g->n_bins, n_exp = g->n_exp, n_col = n_exp + 1;
    double inv_bins = 1.0 / (double)n_bins;
    for (int64_t p = lo; p < hi; p++) {
        const float *d = g->decay + p * n_bins;
        double *amp = g->amps + p * n_exp;
        double a[MAX_EXP + 1], num[MAX_EXP + 1];
        int64_t m = 0;
        double tot = 0.0;
        for (int64_t k = 0; k < n_bins; k++) {
            if (d[k] > 0.0f) {
                idx[m++] = (int32_t)k;
                tot += d[k];
            }
        }
        for (int64_t e = 0; e < n_exp; e++)
            amp[e] = 0.0;
        g->offset[p] = 0.0;
        if (m == 0) {
            g->numerator[p] = 0.0;
            g->expected[p] = 0.0;
            g->valid[p] = 0;
            continue;
        }
        for (int64_t c = 0; c < n_col; c++)
            a[c] = tot / (double)n_col / g->colsum[c];
        for (int64_t it = 0; it < g->iters; it++) {
            for (int64_t c = 0; c < n_col; c++)
                num[c] = 0.0;
            for (int64_t j = 0; j < m; j++) {
                int64_t b = idx[j];
                const double *row = g->a + b * n_exp;
                double mu = a[n_exp] * inv_bins;
                for (int64_t e = 0; e < n_exp; e++)
                    mu += a[e] * row[e];
                if (mu < 1e-12)
                    mu = 1e-12;
                double r = (double)d[b] / mu;
                for (int64_t e = 0; e < n_exp; e++)
                    num[e] += r * row[e];
                num[n_exp] += r * inv_bins;
            }
            double dmax = 0.0;
            for (int64_t c = 0; c < n_col; c++) {
                double next = a[c] * num[c] / g->colsum[c];
                double diff = fabs(next - a[c]) / (a[c] + 1e-12);
                if (diff > dmax)
                    dmax = diff;
                a[c] = next;
            }
            if (dmax < g->tol)
                break;
        }
        double b0 = a[n_exp] * inv_bins;
        for (int64_t e = 0; e < n_exp; e++)
            amp[e] = a[e];
        g->offset[p] = b0;
        double sq = 0.0, exp_sum = 0.0;
        uint8_t ok = 1;
        for (int64_t k = 0; k < n_bins; k++) {
            double mm = b0;
            for (int64_t e = 0; e < n_exp; e++)
                mm += amp[e] * g->a[k * n_exp + e];
            double dk = d[k];
            if (!isfinite(dk) || dk < 0.0 || !isfinite(mm) || mm < 0.0)
                ok = 0;
            double r = dk - mm;
            sq += r * r / (mm > 1.0 ? mm : 1.0);
            exp_sum += mm < 1.0 ? mm : 1.0;
        }
        g->numerator[p] = sq;
        g->expected[p] = exp_sum;
        g->valid[p] = ok;
    }
}

/* decay      n_pix x n_bins, float32, C order (raw counts)
 * a          n_bins x n_exp, float64 (convolved basis), n_exp at most MAX_EXP
 * amps       n_pix x n_exp, float64, written
 * offset     n_pix, float64, written (constant per bin)
 * numerator, expected  n_pix, float64, written
 * valid      n_pix, uint8, written
 * returns 0, or -1 for an unsupported n_exp, or -2 when memory ran out */
EXPORT int flimkit_c_fixed_tau_poisson(
    const float *decay, int64_t n_pix, int64_t n_bins, const double *a, int64_t n_exp,
    int64_t iters, double tol,
    double *amps, double *offset, double *numerator, double *expected, uint8_t *valid)
{
    if (n_exp < 1 || n_exp > MAX_EXP || n_bins < 1)
        return -1;
    double colsum[MAX_EXP + 1];
    for (int64_t e = 0; e < n_exp; e++) {
        colsum[e] = 0.0;
        for (int64_t k = 0; k < n_bins; k++)
            colsum[e] += a[k * n_exp + e];
    }
    colsum[n_exp] = 1.0;
    poisson_t g;
    g.decay = decay;
    g.n_bins = n_bins;
    g.a = a;
    g.n_exp = n_exp;
    g.colsum = colsum;
    g.iters = iters;
    g.tol = tol;
    g.amps = amps;
    g.offset = offset;
    g.numerator = numerator;
    g.expected = expected;
    g.valid = valid;
    return parallel_for(poisson_chunk, poisson_local, &g, n_pix);
}

static void exp_conv(const double *irf, int64_t n, double r, double *y, double *z)
{
    double rn = pow(r, (double)n), rn1 = pow(r, (double)(n - 1));
    double y0 = irf[0], z0 = 0.0, rk = 1.0, rk1 = 1.0;
    for (int64_t k = 1; k < n; k++) {
        rk1 = rk;
        rk *= r;
        y0 += rk * irf[n - k];
        z0 += (double)k * rk1 * irf[n - k];
    }
    y[0] = y0;
    z[0] = z0;
    for (int64_t i = 1; i < n; i++) {
        y[i] = r * y[i - 1] + (1.0 - rn) * irf[i];
        z[i] = y[i - 1] + r * z[i - 1] - (double)n * rn1 * irf[i];
    }
}

static void periodic_scale(double *y, double *z, int64_t n, double r, double period_bins)
{
    if ((period_bins > 0.0) == 0)
        return;
    double re = pow(r, period_bins), gain = 1.0 / (1.0 - re);
    double dgain = period_bins * pow(r, period_bins - 1.0) * gain * gain;
    for (int64_t i = 0; i < n; i++) {
        if (z != NULL)
            z[i] = z[i] * gain + y[i] * dgain;
        y[i] *= gain;
    }
}

static int cholesky_solve(double *A, double *b, int64_t n)
{
    for (int64_t j = 0; j < n; j++) {
        double s = A[j * n + j];
        for (int64_t k = 0; k < j; k++)
            s -= A[j * n + k] * A[j * n + k];
        if ((s > 0.0) == 0)
            return -1;
        double d = sqrt(s);
        A[j * n + j] = d;
        for (int64_t i = j + 1; i < n; i++) {
            double t = A[i * n + j];
            for (int64_t k = 0; k < j; k++)
                t -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = t / d;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        double t = b[i];
        for (int64_t k = 0; k < i; k++)
            t -= A[i * n + k] * b[k];
        b[i] = t / A[i * n + i];
    }
    for (int64_t i = n - 1; i >= 0; i--) {
        double t = b[i];
        for (int64_t k = i + 1; k < n; k++)
            t -= A[k * n + i] * b[k];
        b[i] = t / A[i * n + i];
    }
    return 0;
}

/* free-lifetime fits: up to six exponentials, plus a TVB scale */
#define FREE_MAX_EXP 6
#define FREE_MAX_P (2 * FREE_MAX_EXP + 1)

typedef struct {
    const double *data;
    const double *w_data;
    const double *bg;
    const double *irf;
    const int64_t *idx;
    int64_t n_bins;
    int64_t n_fit;
    int64_t n_exp;
    int64_t n_par;
    int64_t top;
    const double *tvb;
    double n_sync_model;
    double irf_sum;
    double dt;
    double period_bins;
    const double *p0;
    const double *lo;
    const double *hi;
    int64_t max_iter;
    double tol;
    double *out_p;
    double *out_cost;
    int32_t *out_iter;
    double *numerator;
    double *expected;
    uint8_t *valid;
} free_t;

typedef struct {
    double *y;
    double *z;
    double *M;
    double *D;
    double *res;
    double *J;
} scratch_t;

static void *free_local_new(void *work)
{
    const free_t *g = (const free_t *)work;
    int64_t np = g->n_par;
    size_t doubles = (size_t)(2 * g->n_exp * g->n_bins + g->top * (np + 1) + g->n_fit * (np + 1));
    scratch_t *s = (scratch_t *)malloc(sizeof(scratch_t) + doubles * sizeof(double));
    if (s == NULL)
        return NULL;
    double *buf = (double *)(s + 1);
    s->y = buf;
    s->z = s->y + g->n_exp * g->n_bins;
    s->M = s->z + g->n_exp * g->n_bins;
    s->D = s->M + g->top;
    s->J = s->D + g->top * np;
    s->res = s->J + g->n_fit * np;
    return s;
}

/* The model on bins 0..top-1 into s->M and, with want_J, its derivatives in
 * the parameters into s->D (top x n_par): the exponentials convolved with the
 * IRF, the background (bg * sum(irf), or a fitted TVB scale times the profile
 * with no background, as FLIMKit's CPU path), then pile-up folded in when
 * n_sync_model > 0 (models.apply_pileup, each bin depending on the bins before). */
static void free_model(const free_t *g, scratch_t *s, const double *p, double bg, int want_J)
{
    int64_t n = g->n_bins, ne = g->n_exp, np = g->n_par;
    double drdt[FREE_MAX_EXP];
    for (int64_t j = 0; j < ne; j++) {
        double tau = p[j] > 1e-6 ? p[j] : 1e-6;
        double r = exp(-g->dt / tau);
        drdt[j] = r * g->dt / (tau * tau);
        exp_conv(g->irf, n, r, s->y + j * n, s->z + j * n);
        periodic_scale(s->y + j * n, s->z + j * n, n, r, g->period_bins);
    }
    double base = g->tvb != NULL ? 0.0 : bg * g->irf_sum;
    for (int64_t i = 0; i < g->top; i++) {
        double m = base;
        for (int64_t j = 0; j < ne; j++)
            m += p[ne + j] * s->y[j * n + i];
        if (g->tvb != NULL)
            m += p[2 * ne] * g->tvb[i];
        s->M[i] = m;
        if (want_J == 1) {
            double *Di = s->D + i * np;
            for (int64_t j = 0; j < ne; j++) {
                Di[j] = p[ne + j] * s->z[j * n + i] * drdt[j];
                Di[ne + j] = s->y[j * n + i];
            }
            if (g->tvb != NULL)
                Di[2 * ne] = g->tvb[i];
        }
    }
    if (g->n_sync_model > 0.0) {
        /* P_i = N exp(-c_i) (1 - exp(-l_i)), l = max(m, 0) / N, c_i the sum of l
         * before i: dP_i/dm_i = exp(-c_i - l_i), dP_i/dm_k = -P_i / N for k < i */
        double ns = g->n_sync_model, cum = 0.0, S[FREE_MAX_P];
        for (int64_t k = 0; k < np; k++)
            S[k] = 0.0;
        for (int64_t i = 0; i < g->top; i++) {
            double m = s->M[i], lam = (m > 0.0 ? m : 0.0) / ns, ec = exp(-cum);
            double P = ns * ec * (1.0 - exp(-lam));
            if (want_J == 1) {
                double e = ec * exp(-lam), *Di = s->D + i * np;
                for (int64_t k = 0; k < np; k++) {
                    double t = m > 0.0 ? Di[k] : 0.0;
                    Di[k] = e * t - P / ns * S[k];
                    S[k] += t;
                }
            }
            s->M[i] = P;
            cum += lam;
        }
    }
}

static double evaluate(const free_t *g, scratch_t *s, const double *p,
                       const double *d, double bg, int want_J)
{
    int64_t np = g->n_par;
    free_model(g, s, p, bg, want_J);
    double cost = 0.0;
    for (int64_t q = 0; q < g->n_fit; q++) {
        int64_t i = g->idx[q];
        double m = s->M[i];
        /* Poisson maximum likelihood by Fisher scoring: weights from the current model, cost is the deviance */
        double mm = m > 1e-12 ? m : 1e-12, di = d[i];
        cost += di > 0.0 ? 2.0 * (mm - di + di * log(di / mm)) : 2.0 * mm;
        if (want_J == 1) {
            double wi = sqrt(mm > 1.0 ? mm : 1.0);
            /* the deviance's exact slope times wi, as FLIMKit's nb_freetau */
            double slope = m > 1e-12 ? (di > 0.0 ? 1.0 - di / mm : 1.0) : 0.0;
            s->res[q] = slope * wi;
            for (int64_t k = 0; k < np; k++)
                s->J[q * np + k] = s->D[i * np + k] / wi;
        }
    }
    return cost;
}

static void chi2_terms(const free_t *g, scratch_t *s, const double *p,
                       const double *d, double bg, int64_t b)
{
    free_model(g, s, p, bg, 0);
    double num = 0.0, exp_sum = 0.0;
    uint8_t ok = 1;
    for (int64_t q = 0; q < g->n_fit; q++) {
        int64_t i = g->idx[q];
        double m = s->M[i], dk = d[i];
        if (!isfinite(dk) || dk < 0.0 || !isfinite(m) || m < 0.0)
            ok = 0;
        double r = dk - m;
        num += r * r / (m > 1.0 ? m : 1.0);
        exp_sum += m < 1.0 ? m : 1.0;
    }
    g->numerator[b] = num;
    g->expected[b] = exp_sum;
    g->valid[b] = ok;
}

/* The bound-aware Levenberg-Marquardt from p (cost already evaluated with the
 * Jacobian in s); leaves the solution in p and returns its cost. */
static double bounded_fit(const free_t *g, scratch_t *s, double *p, const double *d, double bg,
                          double cost, int64_t *n_out)
{
    int64_t np = g->n_par, n_it = g->max_iter, it;
    double pt[FREE_MAX_P], A[FREE_MAX_P * FREE_MAX_P], M[FREE_MAX_P * FREE_MAX_P];
    double gr[FREE_MAX_P], step[FREE_MAX_P], lam = 1e-3;
    for (it = 0; it < g->max_iter; it++) {
        for (int64_t k = 0; k < np; k++) {
            gr[k] = 0.0;
            for (int64_t l = 0; l < np; l++)
                A[k * np + l] = 0.0;
        }
        for (int64_t q = 0; q < g->n_fit; q++) {
            const double *Jq = s->J + q * np;
            for (int64_t k = 0; k < np; k++) {
                gr[k] += Jq[k] * s->res[q];
                for (int64_t l = 0; l <= k; l++)
                    A[k * np + l] += Jq[k] * Jq[l];
            }
        }
        for (int64_t k = 0; k < np; k++)
            for (int64_t l = 0; l < k; l++)
                A[l * np + k] = A[k * np + l];
        int accepted = 0;
        while (lam < 1e12) {
            if (dist_step(A, gr, lam, p, g->lo, g->hi, np, M, step) == 0) {
                double dp = 0.0, pn = 0.0;
                for (int64_t k = 0; k < np; k++) {
                    double v = p[k] + step[k];
                    pt[k] = v < g->lo[k] ? g->lo[k] : (v > g->hi[k] ? g->hi[k] : v);
                    dp += (pt[k] - p[k]) * (pt[k] - p[k]);
                    pn += p[k] * p[k];
                }
                if (dp == 0.0)
                    break;
                double ct = evaluate(g, s, pt, d, bg, 0);
                if (ct < cost) {
                    /* gr and A are half the cost's gradient and curvature */
                    double pred = 0.0;
                    for (int64_t k = 0; k < np; k++) {
                        double s2 = 0.0;
                        for (int64_t l = 0; l < np; l++)
                            s2 += A[k * np + l] * (pt[l] - p[l]);
                        pred -= (pt[k] - p[k]) * (gr[k] + 0.5 * s2);
                    }
                    double ratio = pred > 0.0 ? 0.5 * (cost - ct) / pred : 0.0;
                    double rel = (cost - ct) / (cost > 1e-300 ? cost : 1e-300);
                    memcpy(p, pt, sizeof(double) * (size_t)np);
                    cost = evaluate(g, s, p, d, bg, 1);
                    if (ratio > 0.75)
                        lam = lam * 0.1 > 1e-12 ? lam * 0.1 : 1e-12;
                    else if (ratio < 0.25)
                        lam *= 4.0;
                    accepted = ((rel < g->tol && ratio > 0.25)
                                || sqrt(dp) < g->tol * (g->tol + sqrt(pn))) ? 2 : 1;
                    break;
                }
            }
            lam *= 10.0;
        }
        if (accepted != 1) {
            n_it = it;
            break;
        }
    }
    *n_out = n_it;
    return cost;
}

/* A fit at heavy pile-up can end with a component dropped: its amplitude at 0,
 * or its lifetime merged with another's, where SciPy keeps a small short one,
 * or the TVB scale at 0. Such a component restarts from its starting lifetime
 * with 5 per cent of the amplitude (the TVB from its start), the others where
 * they are, and the lower of the two fits stays. */
static void revive(const free_t *g, scratch_t *s, double *p, const double *d, double bg,
                   double *cost, int64_t *n_it)
{
    int64_t ne = g->n_exp, np = g->n_par;
    double total = 0.0, q[FREE_MAX_P];
    for (int64_t j = 0; j < ne; j++)
        total += p[ne + j];
    if ((total > 0.0) == 0)
        return;
    int dead = 0;
    memcpy(q, p, sizeof(double) * (size_t)np);
    for (int64_t j = 0; j < ne; j++) {
        int gone = p[ne + j] < 1e-3 * total;
        for (int64_t k = 0; k < ne; k++)
            if (k != j && fabs(p[j] - p[k]) < 0.01 * p[k] && p[ne + j] < p[ne + k])
                gone = 1;
        if (gone) {
            double t = g->p0[j], a = 0.05 * total;
            q[j] = t < g->lo[j] ? g->lo[j] : (t > g->hi[j] ? g->hi[j] : t);
            q[ne + j] = a > g->hi[ne + j] ? g->hi[ne + j] : a;
            dead = 1;
        }
    }
    /* a TVB scale that fell onto 0 restarts from its starting value */
    if (g->tvb != NULL && p[2 * ne] < 1e-3 * g->p0[2 * ne]) {
        q[2 * ne] = g->p0[2 * ne];
        dead = 1;
    }
    if (dead == 0)
        return;
    int64_t it2;
    double c2 = bounded_fit(g, s, q, d, bg, evaluate(g, s, q, d, bg, 1), &it2);
    if (c2 < *cost) {
        memcpy(p, q, sizeof(double) * (size_t)np);
        *cost = c2;
        *n_it += it2;
    }
    /* leave s describing p, as the caller expects */
    evaluate(g, s, p, d, bg, 0);
}

static void free_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    const free_t *g = (const free_t *)work;
    scratch_t *s = (scratch_t *)local;
    int64_t n = g->n_bins, np = g->n_par;
    for (int64_t b = lo; b < hi; b++) {
        const double *d = g->data + b * n;
        double p[FREE_MAX_P], pt[FREE_MAX_P], A[FREE_MAX_P * FREE_MAX_P], M[FREE_MAX_P * FREE_MAX_P];
        double gr[FREE_MAX_P], step[FREE_MAX_P];
        memcpy(p, g->p0, sizeof(double) * (size_t)np);
        for (int64_t k = 0; k < np; k++) {
            if (p[k] < g->lo[k]) p[k] = g->lo[k];
            if (p[k] > g->hi[k]) p[k] = g->hi[k];
        }
        double lam = 1e-3;
        double cost = evaluate(g, s, p, d, g->bg[b], 1);
        int64_t n_it = g->max_iter, it;
        if (g->n_sync_model > 0.0) {
            /* pile-up in the model: no numba fit to mirror, FLIMKit's reference is
             * SciPy's trf. Bound-aware steps as the distribution fit takes them: at
             * heavy pile-up the clipped steps below lost a component on 39 of 192
             * pixels (up to 1.6 above SciPy), these on 12 (up to 0.5) and went lower
             * than SciPy on 64. With TVB or four to six exponentials the clipped steps
             * do better (bound-aware ones stop early on flat four-exponential costs). */
            cost = bounded_fit(g, s, p, d, g->bg[b], cost, &n_it);
            revive(g, s, p, d, g->bg[b], &cost, &n_it);
        }
        else
        for (it = 0; it < g->max_iter; it++) {
            for (int64_t k = 0; k < np; k++) {
                gr[k] = 0.0;
                for (int64_t l = 0; l < np; l++)
                    A[k * np + l] = 0.0;
            }
            for (int64_t q = 0; q < g->n_fit; q++) {
                const double *Jq = s->J + q * np;
                for (int64_t k = 0; k < np; k++) {
                    gr[k] -= Jq[k] * s->res[q];
                    for (int64_t l = 0; l <= k; l++)
                        A[k * np + l] += Jq[k] * Jq[l];
                }
            }
            for (int64_t k = 0; k < np; k++)
                for (int64_t l = 0; l < k; l++)
                    A[l * np + k] = A[k * np + l];
            int accepted = 0;
            while (lam < 1e12) {
                memcpy(M, A, sizeof(double) * (size_t)(np * np));
                for (int64_t k = 0; k < np; k++) {
                    double dk = A[k * np + k];
                    M[k * np + k] += lam * (dk > 1e-30 ? dk : 1e-30);
                    step[k] = gr[k];
                }
                for (int64_t k = 0; k < np; k++) {
                    if ((p[k] <= g->lo[k] && gr[k] < 0.0)
                            || (p[k] >= g->hi[k] && gr[k] > 0.0)) {
                        for (int64_t l = 0; l < np; l++) {
                            M[k * np + l] = 0.0;
                            M[l * np + k] = 0.0;
                        }
                        M[k * np + k] = 1.0;
                        step[k] = 0.0;
                    }
                }
                if (cholesky_solve(M, step, np) == 0) {
                    for (int64_t k = 0; k < np; k++) {
                        double v = p[k] + step[k];
                        pt[k] = v < g->lo[k] ? g->lo[k] : (v > g->hi[k] ? g->hi[k] : v);
                    }
                    double ct = evaluate(g, s, pt, d, g->bg[b], 0);
                    if (ct < cost) {
                        double rel = (cost - ct) / (cost > 1e-300 ? cost : 1e-300);
                        double dp = 0.0, pn = 0.0;
                        for (int64_t k = 0; k < np; k++) {
                            dp += (pt[k] - p[k]) * (pt[k] - p[k]);
                            pn += p[k] * p[k];
                            p[k] = pt[k];
                        }
                        cost = evaluate(g, s, p, d, g->bg[b], 1);
                        lam = lam * 0.1 > 1e-12 ? lam * 0.1 : 1e-12;
                        accepted = (rel < g->tol
                                    || dp <= g->tol * g->tol * (pn + g->tol)) ? 2 : 1;
                        break;
                    }
                }
                lam *= 10.0;
            }
            if (accepted != 1) {
                n_it = it;
                break;
            }
        }
        /* TVB or four to six exponentials: no numba fit to mirror, so a dropped
         * component gets the same second chance as with pile-up in the model */
        if (g->n_sync_model <= 0.0 && (g->tvb != NULL || g->n_exp > MAX_EXP))
            revive(g, s, p, d, g->bg[b], &cost, &n_it);
        memcpy(g->out_p + b * np, p, sizeof(double) * (size_t)np);
        g->out_cost[b] = cost;
        g->out_iter[b] = isfinite(cost) ? (int32_t)n_it : -1;
        chi2_terms(g, s, p, d, g->bg[b], b);
    }
}

/* data       n_pix x n_bins, float64, C order (the decay that is fitted, so
 *            pile-up corrected where that applies)
 * w_data     n_pix x n_bins, float64 (raw counts, weights are sqrt(max(w, 1)))
 * bg         n_pix, float64, one constant background per pixel
 * irf        n_bins, float64, already shifted, broadened and tailed
 * idx        n_fit bin indices, int64
 * dt         tcspc_res in the same units as p0, lo and hi
 * period_bins the laser pulse period in bins, 0 for none. When it is set the
 *            model adds the decay left over from every earlier pulse, and the
 *            caller pads data, w_data and irf with zeros out to the period
 *            so n_bins covers it, with idx still inside the measured bins.
 * tvb        the TVB profile over the measured bins when has_tvb is 1: then
 *            the model has no constant background and a fitted TVB scale
 * n_sync_model  pulses per pixel to fold pile-up into the model, 0 for none
 * p0, lo, hi 2 * n_exp (+1 with TVB), lifetimes, amplitudes, the TVB scale
 * out_p      n_pix x (2 * n_exp + has_tvb), float64, written
 * out_cost   n_pix, float64, written
 * out_iter   n_pix, int32, written, -1 when the cost is not finite
 * numerator, expected  n_pix, float64, written, FLIMKit's chi2 terms
 * valid      n_pix, uint8, written
 * Returns 0, -1 on a bad shape, -2 when a thread could not allocate.
 */
EXPORT int flimkit_c_free_tau(
    const double *data, const double *w_data, const double *bg,
    int64_t n_pix, int64_t n_bins, int64_t n_exp,
    const double *irf, const int64_t *idx, int64_t n_fit, double dt, double period_bins,
    const double *tvb, int64_t has_tvb, double n_sync_model,
    const double *p0, const double *lo, const double *hi,
    int64_t max_iter, double tol,
    double *out_p, double *out_cost, int32_t *out_iter,
    double *numerator, double *expected, uint8_t *valid)
{
    if (n_exp < 1 || n_exp > FREE_MAX_EXP || n_bins < 2 || n_fit < 1)
        return -1;
    int64_t top = 0;
    for (int64_t q = 0; q < n_fit; q++) {
        if (idx[q] < 0 || idx[q] >= n_bins)
            return -1;
        top = idx[q] + 1 > top ? idx[q] + 1 : top;
    }
    free_t g;
    g.n_par = 2 * n_exp + (has_tvb == 1 ? 1 : 0);
    g.top = top;
    g.tvb = has_tvb == 1 ? tvb : NULL;
    g.n_sync_model = n_sync_model;
    g.data = data;
    g.w_data = w_data;
    g.bg = bg;
    g.irf = irf;
    g.idx = idx;
    g.n_bins = n_bins;
    g.n_fit = n_fit;
    g.n_exp = n_exp;
    g.irf_sum = 0.0;
    for (int64_t i = 0; i < n_bins; i++)
        g.irf_sum += irf[i];
    g.dt = dt;
    g.period_bins = period_bins;
    g.p0 = p0;
    g.lo = lo;
    g.hi = hi;
    g.max_iter = max_iter;
    g.tol = tol;
    g.out_p = out_p;
    g.out_cost = out_cost;
    g.out_iter = out_iter;
    g.numerator = numerator;
    g.expected = expected;
    g.valid = valid;
    return parallel_for(free_chunk, free_local_new, &g, n_pix);
}

typedef struct {
    const void *stack;
    int64_t dtype;
    int64_t n_bins;
    const int64_t *pix;
    const int64_t *idx;
    int64_t n_idx;
    const double *vt;
    int64_t r;
    const double *w;
    int64_t n_grid;
    const double *bb;
    const double *basis;
    const double *tvb;
    const double *up;
    int64_t has_tvb;
    double n_sync;
    int32_t *best;
    double *amp;
    double *tvb_out;
    double *bg;
    double *numerator;
    double *expected;
    uint8_t *valid;
    volatile int pileup_failed;
    int64_t tile;
    /* screened scan: candidate rows per pixel from the GPU, and the float32 vectors for it */
    const int32_t *count, *cand;
    int64_t max_cand;
    float *work32;
    double *dsq;
} grid_t;

/* up to 32 pixels per tile, fewer for long decays so a thread's tile stays near 1 MB */
#define TILE 32
#define TILE_BYTES (1 << 20)

/* per pixel of a tile: row, work, y (n_bins each), z (r), then dsq, b, cost, bd, g */
static int64_t grid_slot(const grid_t *g)
{
    return 3 * g->n_bins + g->r + 5;
}

static void *grid_local(void *work)
{
    const grid_t *g = (const grid_t *)work;
    return malloc((size_t)(g->tile * grid_slot(g)) * sizeof(double));
}

#if defined(_MSC_VER)
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE __attribute__((noinline))
#endif

/* The scan's product of grid row wrow with one pixel: through z with the SVD
 * (r > 0), else directly with eight partial sums so it vectorises (a different
 * rounding order, as numpy's BLAS has on the CPU path). One compiled copy, so
 * the full scan and the rescoring of screened candidates round alike. */
NOINLINE static double row_dot(const double *wrow, const double *wk, const double *z,
                               int64_t r, int64_t n_idx)
{
    if (r > 0) {
        double bd = 0.0;
        for (int64_t j = 0; j < r; j++)
            bd += wrow[j] * z[j];
        return bd;
    }
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int64_t k = 0;
    for (; k + 8 <= n_idx; k += 8)
        for (int u = 0; u < 8; u++)
            acc[u] += wrow[k + u] * wk[k + u];
    for (; k < n_idx; k++)
        acc[0] += wrow[k] * wk[k];
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

/* A tile of pixels is prepared, then every grid row is scanned against the
 * whole tile, so each row is read once per tile instead of once per pixel.
 * Each pixel still compares the rows in order with a strict <, as the CPU. */
static void grid_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    grid_t *g = (grid_t *)work;
    int64_t n_bins = g->n_bins, n_idx = g->n_idx, r = g->r, slot = grid_slot(g);
    double *buf = (double *)local;
    for (int64_t t0 = lo; t0 < hi; t0 += g->tile) {
        int64_t m = hi - t0 < g->tile ? hi - t0 : g->tile;
        for (int64_t i = 0; i < m; i++) {
            double *row = buf + i * slot, *wk = row + n_bins, *y = wk + n_bins, *z = y + n_bins;
            double *tail = z + r;
            load_row(g->stack, g->dtype, g->pix[t0 + i], n_bins, row);
            if (prep_pixel(row, n_bins, g->idx, n_idx, g->tvb, g->up, g->has_tvb, g->n_sync,
                           wk, y, 1, tail, tail + 1) != 0) {
                /* refused: g < 0 keeps it out of the scan and the finish */
                g->pileup_failed = 1;
                tail[0] = 0.0;
                tail[2] = INFINITY;
                tail[3] = 0.0;
                tail[4] = -1.0;
                continue;
            }
            if (r > 0)
                project_pixel(g->vt, r, n_idx, wk, z, 1);
            tail[2] = INFINITY;
            tail[3] = 0.0;
            tail[4] = 0.0;
        }
        for (int64_t gi = 0; gi < g->n_grid; gi++) {
            const double *wrow = g->w + gi * (r > 0 ? r : n_idx);
            double bbg = g->bb[gi];
            for (int64_t i = 0; i < m; i++) {
                double *row = buf + i * slot, *wk = row + n_bins, *z = wk + 2 * n_bins;
                double *tail = z + r;
                double bd = row_dot(wrow, wk, z, r, n_idx);
                double cost = grid_cost(tail[0], bd, bbg);
                if (tail[4] >= 0.0 && cost < tail[2]) {
                    tail[2] = cost;
                    tail[3] = bd;
                    tail[4] = (double)gi;
                }
            }
        }
        for (int64_t i = 0; i < m; i++) {
            double *row = buf + i * slot, *y = row + 2 * n_bins, *tail = y + n_bins + r;
            int64_t p = t0 + i;
            if (tail[4] < 0.0)
                continue;
            finish_pixel(row, g->idx, n_idx, y, 1, (int64_t)tail[4], tail[3], g->bb, g->basis,
                         g->tvb, g->up, g->has_tvb, tail[1], g->best + p, g->amp + p,
                         g->tvb_out + p, g->bg + p, g->numerator + p, g->expected + p,
                         g->valid + p);
        }
    }
}

/* One-exponential grid scan (fitters.py:1159-1245) from raw counts, reading the
 * image in place. vt (r x n_idx) and w (n_grid x r) are the SVD of the scanned
 * basis (the TVB-projected one with TVB), or with r == 0 w is that basis
 * (n_grid x n_idx) and the products are direct; bb its row norms; basis (n_grid x n_idx)
 * is the windowed basis, up (2 x n_idx) pinv([tvb, 1]).
 * returns 0, -1 bad arguments, -2 thread failure, -3 n_sync <= a pixel's photons */
static int grid_run(
    chunk_fn fn, const void *stack, int64_t dtype, int64_t n_bins,
    const int64_t *pix, int64_t n_pix, const int64_t *idx, int64_t n_idx,
    const double *vt, int64_t r, const double *w, int64_t n_grid, const double *bb,
    const double *basis, const double *tvb, const double *up, int64_t has_tvb, double n_sync,
    int32_t *best, double *amp, double *tvb_out, double *bg,
    double *numerator, double *expected, uint8_t *valid,
    const int32_t *count, const int32_t *cand, int64_t max_cand, float *work32, double *dsq)
{
    if (dtype_ok(dtype) == 0 || n_idx < 1 || n_idx > n_bins || r < 0 || r > n_idx
            || n_grid < 1 || n_grid > 2147483647 || max_cand < 0)
        return -1;
    grid_t g;
    g.count = count;
    g.cand = cand;
    g.max_cand = max_cand;
    g.work32 = work32;
    g.dsq = dsq;
    g.stack = stack;
    g.dtype = dtype;
    g.n_bins = n_bins;
    g.pix = pix;
    g.idx = idx;
    g.n_idx = n_idx;
    g.vt = vt;
    g.r = r;
    g.w = w;
    g.n_grid = n_grid;
    g.bb = bb;
    g.basis = basis;
    g.tvb = tvb;
    g.up = up;
    g.has_tvb = has_tvb == 1 ? 1 : 0;
    g.n_sync = n_sync;
    g.best = best;
    g.amp = amp;
    g.tvb_out = tvb_out;
    g.bg = bg;
    g.numerator = numerator;
    g.expected = expected;
    g.valid = valid;
    g.pileup_failed = 0;
    g.tile = TILE_BYTES / (grid_slot(&g) * (int64_t)sizeof(double));
    g.tile = g.tile < 1 ? 1 : (g.tile > TILE ? TILE : g.tile);
    int rc = parallel_for(fn, grid_local, &g, n_pix);
    if (rc != 0)
        return rc;
    return g.pileup_failed == 1 ? -3 : 0;
}

EXPORT int flimkit_c_grid_scan_1exp(
    const void *stack, int64_t dtype, int64_t n_bins,
    const int64_t *pix, int64_t n_pix, const int64_t *idx, int64_t n_idx,
    const double *vt, int64_t r, const double *w, int64_t n_grid, const double *bb,
    const double *basis, const double *tvb, const double *up, int64_t has_tvb, double n_sync,
    int32_t *best, double *amp, double *tvb_out, double *bg,
    double *numerator, double *expected, uint8_t *valid)
{
    return grid_run(grid_chunk, stack, dtype, n_bins, pix, n_pix, idx, n_idx, vt, r, w, n_grid,
                    bb, basis, tvb, up, has_tvb, n_sync, best, amp, tvb_out, bg, numerator,
                    expected, valid, NULL, NULL, 0, NULL, NULL);
}

/* The screened scan's first half: each pixel's scanned vector (prep_pixel's
 * work) in float32 for the GPU, and its squared norm; -1 for a refused pixel. */
static void prep32_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    grid_t *g = (grid_t *)work;
    int64_t n_bins = g->n_bins, n_idx = g->n_idx;
    double *row = (double *)local, *wk = row + n_bins, *y = wk + n_bins, b;
    for (int64_t p = lo; p < hi; p++) {
        float *out = g->work32 + p * n_idx;
        load_row(g->stack, g->dtype, g->pix[p], n_bins, row);
        if (prep_pixel(row, n_bins, g->idx, n_idx, g->tvb, g->up, g->has_tvb, g->n_sync,
                       wk, y, 1, g->dsq + p, &b) != 0) {
            g->pileup_failed = 1;
            g->dsq[p] = -1.0;
            for (int64_t k = 0; k < n_idx; k++)
                out[k] = 0.0f;
            continue;
        }
        for (int64_t k = 0; k < n_idx; k++)
            out[k] = (float)wk[k];
    }
}

/* The second half: each pixel prepared again, its candidate rows (ascending)
 * scored as the full scan scores them, every row when the GPU found more than
 * max_cand, then finished as the full scan finishes. */
static void rescore_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    grid_t *g = (grid_t *)work;
    int64_t n_bins = g->n_bins, n_idx = g->n_idx, r = g->r;
    double *row = (double *)local, *wk = row + n_bins, *y = wk + n_bins, *z = y + n_bins;
    for (int64_t p = lo; p < hi; p++) {
        double dsq, b;
        load_row(g->stack, g->dtype, g->pix[p], n_bins, row);
        if (prep_pixel(row, n_bins, g->idx, n_idx, g->tvb, g->up, g->has_tvb, g->n_sync,
                       wk, y, 1, &dsq, &b) != 0) {
            g->pileup_failed = 1;
            continue;
        }
        if (r > 0)
            project_pixel(g->vt, r, n_idx, wk, z, 1);
        int64_t nc = g->count[p], all = nc > g->max_cand ? 1 : 0;
        int64_t n_try = all == 1 ? g->n_grid : nc, g_best = 0;
        double cost_best = INFINITY, bd_best = 0.0;
        for (int64_t c = 0; c < n_try; c++) {
            int64_t gi = all == 1 ? c : g->cand[p * g->max_cand + c];
            double bd = row_dot(g->w + gi * (r > 0 ? r : n_idx), wk, z, r, n_idx);
            double cost = grid_cost(dsq, bd, g->bb[gi]);
            if (cost < cost_best) {
                cost_best = cost;
                bd_best = bd;
                g_best = gi;
            }
        }
        finish_pixel(row, g->idx, n_idx, y, 1, g_best, bd_best, g->bb, g->basis, g->tvb, g->up,
                     g->has_tvb, b, g->best + p, g->amp + p, g->tvb_out + p, g->bg + p,
                     g->numerator + p, g->expected + p, g->valid + p);
    }
}

/* flimkit_c_grid_scan_1exp's preparation alone: work32 (n_pix x n_idx) and dsq. */
EXPORT int flimkit_c_grid_prep32(
    const void *stack, int64_t dtype, int64_t n_bins,
    const int64_t *pix, int64_t n_pix, const int64_t *idx, int64_t n_idx,
    const double *tvb, const double *up, int64_t has_tvb, double n_sync,
    float *work32, double *dsq)
{
    return grid_run(prep32_chunk, stack, dtype, n_bins, pix, n_pix, idx, n_idx, NULL, 0, NULL, 1,
                    NULL, NULL, tvb, up, has_tvb, n_sync, NULL, NULL, NULL, NULL, NULL, NULL,
                    NULL, NULL, NULL, 0, work32, dsq);
}

/* flimkit_c_grid_scan_1exp over the candidate rows only: count[p] candidates in
 * cand[p * max_cand ...], ascending; more than max_cand means every row. The
 * result is the full scan's whenever the candidates hold every row it could pick. */
EXPORT int flimkit_c_grid_rescore(
    const void *stack, int64_t dtype, int64_t n_bins,
    const int64_t *pix, int64_t n_pix, const int64_t *idx, int64_t n_idx,
    const double *vt, int64_t r, const double *w, int64_t n_grid, const double *bb,
    const double *basis, const double *tvb, const double *up, int64_t has_tvb, double n_sync,
    int32_t *best, double *amp, double *tvb_out, double *bg,
    double *numerator, double *expected, uint8_t *valid,
    const int32_t *count, const int32_t *cand, int64_t max_cand)
{
    for (int64_t p = 0; p < n_pix; p++)
        for (int64_t c = 0; c < count[p] && c < max_cand; c++)
            if (cand[p * max_cand + c] < 0 || cand[p * max_cand + c] >= n_grid)
                return -1;
    return grid_run(rescore_chunk, stack, dtype, n_bins, pix, n_pix, idx, n_idx, vt, r, w, n_grid,
                    bb, basis, tvb, up, has_tvb, n_sync, best, amp, tvb_out, bg, numerator,
                    expected, valid, count, cand, max_cand, NULL, NULL);
}

/* FLIMKit's dist_reconvolution_model for scaled parameters p (centres, widths,
 * amplitudes; times unit gives seconds and counts), bins 0..n_out-1, for tests.
 * returns 0, -1 bad arguments */
EXPORT int flimkit_c_dist_model(const double *p, const double *unit, int64_t n_comp,
                                int64_t lorentz, const double *irf, int64_t n_grid, double dt,
                                double period, double bg, int64_t n_out, double *out)
{
    if (n_comp < 1 || n_comp > DIST_MAX_COMP || n_out < 1 || n_out > n_grid)
        return -1;
    double qb[DIST_QBUF], irf_sum = 0.0;
    double *U = (double *)malloc((size_t)(n_out * n_comp) * sizeof(double));
    if (U == NULL)
        return -2;
    for (int64_t i = 0; i < n_grid; i++)
        irf_sum += irf[i];
    for (int64_t c = 0; c < n_comp; c++)
        dist_component(p[c] * unit[c], p[n_comp + c] * unit[n_comp + c], lorentz, irf, n_grid,
                       dt, period, n_out, U + c * n_out, qb);
    for (int64_t i = 0; i < n_out; i++) {
        double m = bg * irf_sum;
        for (int64_t c = 0; c < n_comp; c++)
            m += p[2 * n_comp + c] * U[c * n_out + i];
        out[i] = m;
    }
    free(U);
    return 0;
}

typedef struct {
    dist_problem_t P;
    const void *stack;
    int64_t dtype;
    int64_t n_bins;
    const int64_t *pix;
    const double *p0;
    double *out_p;
    double *out_cost;
    int32_t *out_nfev;
    double *numerator;
    double *expected;
    uint8_t *valid;
} distfit_t;

/* per thread: row, work (n_bins each), d (n_idx), U (n_comp x n_out), Fd (n_out),
 * J (n_idx x 3 n_comp), quadrature scratch */
static void *distfit_local(void *work)
{
    const distfit_t *g = (const distfit_t *)work;
    const dist_problem_t *P = &g->P;
    size_t n = (size_t)(2 * g->n_bins + P->n_idx + (P->n_comp + 1) * P->n_out
                        + P->n_idx * 3 * P->n_comp + DIST_QBUF);
    return malloc(n * sizeof(double));
}

static void distfit_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    distfit_t *g = (distfit_t *)work;
    const dist_problem_t *P = &g->P;
    int64_t np = 3 * P->n_comp;
    double *row = (double *)local, *wk = row + g->n_bins, *d = wk + g->n_bins;
    double *U = d + P->n_idx, *Fd = U + P->n_comp * P->n_out, *J = Fd + P->n_out;
    double *qb = J + P->n_idx * np;
    for (int64_t b = lo; b < hi; b++) {
        load_row(g->stack, g->dtype, g->pix[b], g->n_bins, row);
        for (int64_t k = 0; k < P->n_idx; k++)
            d[k] = row[P->idx[k]];
        double base = estimate_bg(row, g->n_bins, wk, 1) * P->irf_sum;
        double *p = g->out_p + b * np;
        g->out_nfev[b] = (int32_t)dist_fit_pixel(P, g->p0, d, base, p, g->out_cost + b, U, Fd,
                                                  J, qb);
        dist_components(P, p, U, qb);
        dist_chi2(P, p, U, d, base, g->numerator + b, g->expected + b, g->valid + b);
    }
}

/* Per-pixel distribution fit (fitters.py:1881-1975) from raw counts, reading
 * the image in place. irf (n_grid) is the IRF on the pulse-period grid, dt the
 * bin width and period the pulse period in seconds (0 for none); p0, lo, hi
 * and unit (3 n_comp) the scaled start, bounds and scale, centres then widths
 * then amplitudes. Writes out_p (n_pix x 3 n_comp, scaled), the deviance, the
 * cost evaluations and the chi-square terms.
 * returns 0, -1 bad arguments, -2 thread failure */
EXPORT int flimkit_c_dist_fit(
    const void *stack, int64_t dtype, int64_t n_bins, const int64_t *pix, int64_t n_pix,
    const int64_t *idx, int64_t n_idx, const double *irf, int64_t n_grid, double dt,
    double period, int64_t n_comp, int64_t lorentz, const double *p0, const double *lo,
    const double *hi, const double *unit, int64_t max_nfev, double ftol, double xtol,
    double *out_p, double *out_cost, int32_t *out_nfev,
    double *numerator, double *expected, uint8_t *valid)
{
    if (dtype_ok(dtype) == 0 || n_comp < 1 || n_comp > DIST_MAX_COMP || n_idx < 1
            || n_idx > n_bins || n_grid < n_bins || max_nfev < 1)
        return -1;
    int64_t top = 0;
    for (int64_t k = 0; k < n_idx; k++) {
        if (idx[k] < 0 || idx[k] >= n_bins)
            return -1;
        top = idx[k] > top ? idx[k] : top;
    }
    distfit_t g;
    g.P.irf = irf;
    g.P.n_grid = n_grid;
    g.P.irf_sum = 0.0;
    for (int64_t i = 0; i < n_grid; i++)
        g.P.irf_sum += irf[i];
    g.P.dt = dt;
    g.P.period = period;
    g.P.n_comp = n_comp;
    g.P.lorentz = lorentz == 1 ? 1 : 0;
    g.P.unit = unit;
    g.P.lo = lo;
    g.P.hi = hi;
    g.P.idx = idx;
    g.P.n_idx = n_idx;
    g.P.n_out = top + 1;
    g.P.max_nfev = max_nfev;
    g.P.ftol = ftol;
    g.P.xtol = xtol;
    g.stack = stack;
    g.dtype = dtype;
    g.n_bins = n_bins;
    g.pix = pix;
    g.p0 = p0;
    g.out_p = out_p;
    g.out_cost = out_cost;
    g.out_nfev = out_nfev;
    g.numerator = numerator;
    g.expected = expected;
    g.valid = valid;
    /* a pixel costs milliseconds, so one at a time: in chunks of 256 an image of
     * a few hundred pixels would run on one or two threads */
    return parallel_for_chunked(distfit_chunk, distfit_local, &g, n_pix, 1);
}

typedef struct {
    const void *stack;
    int64_t dtype;
    int64_t n_bins;
    const int64_t *pix;
    int64_t n_grid;
    double n_sync;
    double *data;
    double *raw;
    double *bg;
    volatile int pileup_failed;
} prep_t;

static void *prep_local(void *work)
{
    const prep_t *g = (const prep_t *)work;
    return malloc((size_t)g->n_bins * sizeof(double));
}

static void prep_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    prep_t *g = (prep_t *)work;
    for (int64_t b = lo; b < hi; b++) {
        double *raw = g->raw + b * g->n_grid, *data = g->data + b * g->n_grid;
        load_row(g->stack, g->dtype, g->pix[b], g->n_bins, raw);
        for (int64_t k = g->n_bins; k < g->n_grid; k++)
            raw[k] = 0.0;
        if (data != raw)
            for (int64_t k = 0; k < g->n_grid; k++)
                data[k] = raw[k];
        if (g->n_sync > 0.0 && coates(data, g->n_bins, g->n_sync, 1) != 0)
            g->pileup_failed = 1;
        g->bg[b] = estimate_bg(data, g->n_bins, (double *)local, 1);
    }
}

/* The per-pixel input of flimkit_c_free_tau from the image in place (fitters.py
 * _free_tau_numba): raw counts and the decay that is fitted (Coates-corrected
 * when n_sync > 0, the same array as raw otherwise), both zero-padded to
 * n_grid, and the background of the fitted decay. returns 0, -1 bad
 * arguments, -2 thread failure, -3 n_sync <= a pixel's photons */
EXPORT int flimkit_c_free_tau_prep(const void *stack, int64_t dtype, int64_t n_bins,
                                   const int64_t *pix, int64_t n_pix, int64_t n_grid,
                                   double n_sync, double *data, double *raw, double *bg)
{
    if (dtype_ok(dtype) == 0 || n_bins < 1 || n_grid < n_bins || (n_sync > 0.0 && data == raw))
        return -1;
    prep_t g = {stack, dtype, n_bins, pix, n_grid, n_sync, data, raw, bg, 0};
    int rc = parallel_for(prep_chunk, prep_local, &g, n_pix);
    if (rc != 0)
        return rc;
    return g.pileup_failed == 1 ? -3 : 0;
}

/* ---- summed fit: the DE cost of FLIMKit's reconvolution model, one candidate per item ---- */

#define SDE_MAX_EXP 6

typedef struct {
    const double *X; /* S x n_par, lifetimes as log10 seconds */
    int64_t n_par, n_exp;
    const double *decay, *prompt, *tvb, *weights;
    const int64_t *idx;
    int64_t n_fit, n_bins, n_grid, top, peak;
    double dt, period, bg_fixed, n_sync;
    int64_t has_tail, fit_bg, fit_sigma, fit_tvb, chi2, w_len;
    double *out;
} sde_t;

typedef struct {
    double *aug, *irf, *M, *tmp, *w;
} sde_scratch_t;

static void *sde_local(void *work)
{
    const sde_t *g = (const sde_t *)work;
    int64_t nb = g->n_bins, ng = g->n_grid;
    sde_scratch_t *s = (sde_scratch_t *)calloc(1, sizeof(sde_scratch_t)
                                                     + sizeof(double) * (size_t)(3 * nb + ng + g->w_len));
    if (s == NULL)
        return NULL;
    s->aug = (double *)(s + 1);
    s->tmp = s->aug + nb;
    s->M = s->tmp + nb;
    s->irf = s->M + nb;
    s->w = s->irf + ng;
    return s;
}

/* scipy.ndimage.gaussian_filter1d(x, sigma), truncate 4, mode 'reflect'; s->w holds
 * the widest sigma in the population */
static void sde_gauss(sde_scratch_t *s, const double *x, double *y, int64_t n, double sigma)
{
    int64_t r = (int64_t)(4.0 * sigma + 0.5);
    double sum = 0.0, *w = s->w;
    for (int64_t k = -r; k <= r; k++) {
        w[k + r] = exp(-0.5 / (sigma * sigma) * (double)(k * k));
        sum += w[k + r];
    }
    for (int64_t k = 0; k <= 2 * r; k++)
        w[k] /= sum;
    for (int64_t i = 0; i < n; i++) {
        double acc = 0.0;
        for (int64_t k = -r; k <= r; k++) {
            int64_t j = (i + k) % (2 * n);
            if (j < 0)
                j += 2 * n;
            if (j >= n)
                j = 2 * n - 1 - j;
            acc += w[k + r] * x[j];
        }
        y[i] = acc;
    }
}

static double sde_one(const sde_t *g, sde_scratch_t *s, const double *p)
{
    int64_t ne = g->n_exp, nb = g->n_bins, ng = g->n_grid;
    double tau[SDE_MAX_EXP], amp[SDE_MAX_EXP];
    for (int64_t j = 0; j < ne; j++) {
        double t = pow(10.0, p[j]);
        tau[j] = t > 1e-14 ? t : 1e-14;
        amp[j] = p[ne + j];
    }
    /* FLIMKit orders the components longest first; the order only changes rounding */
    for (int64_t a = 1; a < ne; a++)
        for (int64_t b = a; b > 0 && tau[b] > tau[b - 1]; b--) {
            double t = tau[b]; tau[b] = tau[b - 1]; tau[b - 1] = t;
            t = amp[b]; amp[b] = amp[b - 1]; amp[b - 1] = t;
        }
    int64_t k = 2 * ne;
    double shift = p[k++];
    double sigma = g->fit_sigma == 1 ? p[k++] : 0.0;
    double bg = g->fit_bg == 1 ? p[k++] : g->bg_fixed;
    double tvb_scale = g->fit_tvb == 1 ? p[k++] : 0.0;
    double tail_amp = 0.0, tail_tau = 1.0;
    if (g->has_tail == 1) {
        tail_amp = p[k];
        tail_tau = p[k + 1];
    }
    /* build_full_irf: tail, normalise, linear shift, optional broadening */
    double tt = tail_tau > 0.1 ? tail_tau : 0.1, sum = 0.0;
    for (int64_t i = 0; i < nb; i++) {
        double v = g->prompt[i] + (i >= g->peak ? tail_amp * exp(-(double)(i - g->peak) / tt) : 0.0);
        s->aug[i] = v;
        sum += v;
    }
    if (sum > 0.0)
        for (int64_t i = 0; i < nb; i++)
            s->aug[i] /= sum;
    double *irf = s->irf;
    for (int64_t i = 0; i < nb; i++) {
        double x = (double)i - shift;
        if (x < 0.0 || x > (double)(nb - 1))
            irf[i] = 0.0;
        else {
            int64_t j = (int64_t)floor(x);
            if (j >= nb - 1)
                irf[i] = s->aug[nb - 1];
            else
                irf[i] = (s->aug[j + 1] - s->aug[j]) * (x - (double)j) + s->aug[j];
        }
    }
    if (sigma > 0.05) {
        sde_gauss(s, irf, s->tmp, nb, sigma);
        double s2 = 0.0;
        for (int64_t i = 0; i < nb; i++)
            s2 += s->tmp[i];
        for (int64_t i = 0; i < nb; i++)
            irf[i] = s2 > 0.0 ? s->tmp[i] / s2 : s->tmp[i];
    }
    for (int64_t i = nb; i < ng; i++)
        irf[i] = 0.0;
    /* circular convolution of each exponential with the IRF over the period grid, in O(n) */
    double irf_sum = 0.0;
    for (int64_t i = 0; i < ng; i++)
        irf_sum += irf[i];
    int64_t top = g->top;
    for (int64_t i = 0; i < top; i++)
        s->M[i] = bg * irf_sum;
    for (int64_t j = 0; j < ne; j++) {
        double tj = tau[j] > 1e-15 ? tau[j] : 1e-15;
        double r = exp(-g->dt / tj), rn = pow(r, (double)ng);
        double gain = g->period > 0.0 ? 1.0 / -expm1(-g->period / tj) : 1.0;
        double y = irf[0], rk = 1.0;
        for (int64_t q = 1; q < ng; q++) {
            rk *= r;
            y += rk * irf[ng - q];
        }
        double c = amp[j] * gain;
        s->M[0] += c * y;
        for (int64_t i = 1; i < top; i++) {
            y = r * y + (1.0 - rn) * irf[i];
            s->M[i] += c * y;
        }
    }
    if (g->tvb != NULL)
        for (int64_t i = 0; i < top; i++)
            s->M[i] += tvb_scale * g->tvb[i];
    if (g->n_sync > 0.0) {
        double ns = g->n_sync, cum = 0.0;
        for (int64_t i = 0; i < top; i++) {
            double lam = (s->M[i] > 0.0 ? s->M[i] : 0.0) / ns;
            s->M[i] = ns * exp(-cum) * (1.0 - exp(-lam));
            cum += lam;
        }
    }
    double cost = 0.0;
    for (int64_t q = 0; q < g->n_fit; q++) {
        int64_t i = g->idx[q];
        double n = g->decay[i];
        if (g->chi2 == 1) {
            double e = (s->M[i] - n) / g->weights[q];
            cost += e * e;
        } else {
            double m = s->M[i] > 1e-10 ? s->M[i] : 1e-10, dev = m - n;
            if (n > 0.0)
                dev += n * log(n / m);
            cost += dev;
        }
    }
    return g->chi2 == 1 ? cost : 2.0 * cost;
}

static void sde_chunk(void *work, void *local, int64_t lo, int64_t hi)
{
    const sde_t *g = (const sde_t *)work;
    for (int64_t c = lo; c < hi; c++)
        g->out[c] = sde_one(g, (sde_scratch_t *)local, g->X + c * g->n_par);
}

EXPORT int flimkit_c_summed_cost(const double *X, int64_t S, int64_t n_par, int64_t n_exp,
                                 const double *decay, const double *prompt, int64_t n_bins,
                                 int64_t n_grid, const int64_t *idx, int64_t n_fit, double dt,
                                 double period, double bg_fixed, int64_t has_tail, int64_t fit_bg,
                                 int64_t fit_sigma, const double *tvb, int64_t fit_tvb,
                                 double n_sync, int64_t chi2, const double *weights, double *out)
{
    if (n_exp < 1 || n_exp > SDE_MAX_EXP || n_bins < 2 || n_grid < n_bins || n_fit < 1)
        return -1;
    sde_t g;
    g.X = X;
    g.n_par = n_par;
    g.n_exp = n_exp;
    g.decay = decay;
    g.prompt = prompt;
    g.tvb = tvb;
    g.weights = weights;
    g.idx = idx;
    g.n_fit = n_fit;
    g.n_bins = n_bins;
    g.n_grid = n_grid;
    g.top = 0;
    for (int64_t q = 0; q < n_fit; q++) {
        if (idx[q] < 0 || idx[q] >= n_bins)
            return -1;
        if (idx[q] + 1 > g.top)
            g.top = idx[q] + 1;
    }
    g.peak = 0;
    for (int64_t i = 1; i < n_bins; i++)
        if (prompt[i] > prompt[g.peak])
            g.peak = i;
    g.dt = dt;
    g.period = period;
    g.bg_fixed = bg_fixed;
    g.n_sync = n_sync;
    g.has_tail = has_tail;
    g.fit_bg = fit_bg;
    g.fit_sigma = fit_sigma;
    g.fit_tvb = fit_tvb;
    g.chi2 = chi2;
    g.out = out;
    g.w_len = 1;
    if (fit_sigma == 1)
        for (int64_t c = 0; c < S; c++) {
            double sg = X[c * n_par + 2 * n_exp + 1];
            if ((sg >= 0.0 && sg < 1e6) == 0) {
                if (sg < 0.0)
                    continue;
                return -1;
            }
            int64_t w = 2 * (int64_t)(4.0 * sg + 0.5) + 1;
            if (w > g.w_len)
                g.w_len = w;
        }
    /* one candidate is microseconds of work, so a thread takes several */
    return parallel_for_chunked(sde_chunk, sde_local, &g, S, S / (4 * (int64_t)flimkit_c_threads()) > 4
                                ? S / (4 * (int64_t)flimkit_c_threads()) : 4);
}
