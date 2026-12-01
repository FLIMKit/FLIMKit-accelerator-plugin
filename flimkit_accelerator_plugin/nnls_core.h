/* Per-pixel pieces of the exact fixed-lifetime NNLS, shared by kernels.c and
 * kernels.cu so the two can't drift apart. Each one reproduces the FLIMKit
 * function named beside it. */
#ifndef FLIMKIT_NNLS_CORE_H
#define FLIMKIT_NNLS_CORE_H

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__)
#define HOSTDEV static inline __host__ __device__
#else
#define HOSTDEV static inline
#endif

#define MAX_COLS 5
#define DT_F32 0
#define DT_F64 1
#define DT_U16 2
#define DT_U32 3

HOSTDEV int dtype_ok(int64_t dtype)
{
    return dtype >= DT_F32 && dtype <= DT_U32;
}

/* the one place the image dtype is handled; the image is read in place */
HOSTDEV void load_row(const void *stack, int64_t dtype, int64_t row, int64_t n_bins, double *out)
{
    int64_t off = row * n_bins;
    if (dtype == DT_F32) {
        const float *s = (const float *)stack + off;
        for (int64_t k = 0; k < n_bins; k++) out[k] = (double)s[k];
    } else if (dtype == DT_F64) {
        const double *s = (const double *)stack + off;
        for (int64_t k = 0; k < n_bins; k++) out[k] = s[k];
    } else if (dtype == DT_U16) {
        const uint16_t *s = (const uint16_t *)stack + off;
        for (int64_t k = 0; k < n_bins; k++) out[k] = (double)s[k];
    } else {
        const uint32_t *s = (const uint32_t *)stack + off;
        for (int64_t k = 0; k < n_bins; k++) out[k] = (double)s[k];
    }
}

/* one bin of the image in its own dtype, as a double */
HOSTDEV double read_bin(const void *stack, int64_t dtype, int64_t i)
{
    if (dtype == DT_F32) return (double)((const float *)stack)[i];
    if (dtype == DT_F64) return ((const double *)stack)[i];
    if (dtype == DT_U16) return (double)((const uint16_t *)stack)[i];
    return (double)((const uint32_t *)stack)[i];
}

/* Every per-pixel array below is read as a[k * st]: st = 1 in C (one row per
 * thread, contiguous), st = pixels in the block on the GPU (bin-major), so
 * neighbouring GPU threads touch neighbouring addresses. */

/* k-th smallest of a[0..n), reorders a so a[0..k) <= a[k] */
HOSTDEV double select_kth(double *a, int64_t n, int64_t k, int64_t st)
{
    int64_t lo = 0, hi = n - 1;
    while (hi > lo) {
        double pivot = a[((lo + hi) / 2) * st];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (a[i * st] < pivot) i++;
            while (a[j * st] > pivot) j--;
            if (i <= j) {
                double t = a[i * st]; a[i * st] = a[j * st]; a[j * st] = t;
                i++; j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return a[k * st];
}

/* np.median: the middle value, or the mean of the two middle values */
HOSTDEV double median(double *a, int64_t n, int64_t st)
{
    double hi = select_kth(a, n, n / 2, st);
    if (n % 2 == 1)
        return hi;
    double lo = a[0];
    for (int64_t k = 1; k < n / 2; k++)
        if (a[k * st] > lo) lo = a[k * st];
    return (lo + hi) / 2.0;
}

/* flimkit.FLIM.fit_tools.estimate_bg(row, argmax(row)), pre_gap 5 */
HOSTDEV double estimate_bg(const double *row, int64_t n_bins, double *scratch, int64_t st)
{
    int64_t peak = 0;
    for (int64_t k = 1; k < n_bins; k++)
        if (row[k * st] > row[peak * st]) peak = k;
    int64_t end = peak - 5 > 0 ? peak - 5 : 0;
    int64_t start = 0, n = end;
    if (end < 5) {
        start = n_bins > 30 ? n_bins - 30 : 0;
        n = n_bins - start;
    }
    for (int64_t k = 0; k < n; k++)
        scratch[k * st] = row[(start + k) * st];
    double m = median(scratch, n, st);
    return m > 0.0 ? m : 0.0;
}

/* flimkit.FLIM.fit_tools.coates_pileup_correction, in place; -3 when n_sync <= photons */
HOSTDEV int coates(double *m, int64_t n_bins, double n_sync, int64_t st)
{
    double total = 0.0;
    for (int64_t k = 0; k < n_bins; k++)
        total += m[k * st];
    if (n_sync <= 0.0 || n_sync <= total)
        return -3;
    double cumulative = 0.0;
    for (int64_t k = 0; k < n_bins; k++) {
        double mk = m[k * st];
        double denom = n_sync - cumulative;
        double ratio = denom > 0.0 ? mk / denom : 0.0;
        double arg = 1.0 - ratio;
        m[k * st] = arg > 0.0 ? -n_sync * log(arg) : 0.0;
        cumulative += mk;
    }
    return 0;
}

/* flimkit.GPU._base.pick_nnls on one pixel: project onto every column subset,
 * keep the feasible one with the largest c'Gc, zeros if none is positive */
HOSTDEV void pick_nnls(const double *solvers, const double *gram, int64_t n_cols,
                       int64_t n_sub, const double *y, int64_t n_idx, int64_t st, double *out)
{
    double best = -INFINITY;
    double c[MAX_COLS], keep[MAX_COLS];
    /* every subset's projection in one pass over y; each sum still runs over k
     * in order, so the result is the same as one pass per projection */
    double acc[MAX_COLS * ((1 << MAX_COLS) - 1)];
    int64_t n_rows = n_sub * n_cols;
    for (int64_t r = 0; r < n_rows; r++)
        acc[r] = 0.0;
    for (int64_t k = 0; k < n_idx; k++) {
        double yk = y[k * st];
        for (int64_t r = 0; r < n_rows; r++)
            acc[r] += solvers[r * n_idx + k] * yk;
    }
    for (int64_t j = 0; j < n_cols; j++)
        keep[j] = 0.0;
    for (int64_t s = 0; s < n_sub; s++) {
        int feasible = 1;
        for (int64_t j = 0; j < n_cols; j++) {
            c[j] = acc[s * n_cols + j];
            if (c[j] < 0.0)
                feasible = 0;
        }
        if (feasible == 0)
            continue;
        double val = 0.0;
        for (int64_t i = 0; i < n_cols; i++) {
            double gi = 0.0;
            for (int64_t j = 0; j < n_cols; j++)
                gi += c[j] * gram[j * n_cols + i];
            val += gi * c[i];
        }
        if (val > best) {
            best = val;
            for (int64_t j = 0; j < n_cols; j++)
                keep[j] = c[j];
        }
    }
    for (int64_t j = 0; j < n_cols; j++)
        out[j] = best > 0.0 ? keep[j] : 0.0;
}

/* one pixel, fitters.py:1255-1277. row: full raw row (read only); work, y:
 * n_bins scratch each; all three read with stride st. Writes coeffs, bg and
 * the chi-square terms. */
HOSTDEV int fit_pixel(const double *row, int64_t n_bins, const int64_t *idx, int64_t n_idx,
                      const double *a, int64_t n_exp, const double *tvb, int64_t has_tvb,
                      const double *solvers, int64_t n_sub, const double *gram,
                      double n_sync, double *work, double *y, int64_t st,
                      double *coeffs, double *bg, double *numerator, double *expected,
                      uint8_t *valid)
{
    int64_t n_cols = n_exp + 2 * has_tvb;
    double b = 0.0;
    if (has_tvb == 1) {
        for (int64_t k = 0; k < n_bins; k++)
            work[k * st] = row[k * st];
    } else {
        b = estimate_bg(row, n_bins, work, st);
        for (int64_t k = 0; k < n_bins; k++) {
            double c = row[k * st] - b;
            work[k * st] = c > 0.0 ? c : 0.0;
        }
    }
    if (n_sync > 0.0 && coates(work, n_bins, n_sync, st) != 0)
        return -3;
    for (int64_t k = 0; k < n_idx; k++)
        y[k * st] = work[idx[k] * st];
    pick_nnls(solvers, gram, n_cols, n_sub, y, n_idx, st, coeffs);
    if (has_tvb == 1)
        b = coeffs[n_exp + 1];
    double num = 0.0, exp_sum = 0.0;
    uint8_t ok = 1;
    for (int64_t k = 0; k < n_idx; k++) {
        double m = b;
        for (int64_t e = 0; e < n_exp; e++)
            m += coeffs[e] * a[k * n_exp + e];
        if (has_tvb == 1)
            m += coeffs[n_exp] * tvb[k];
        double dk = row[idx[k] * st];
        if (!isfinite(dk) || dk < 0.0 || !isfinite(m) || m < 0.0)
            ok = 0;
        double r = dk - m;
        num += r * r / (m > 1.0 ? m : 1.0);
        exp_sum += m < 1.0 ? m : 1.0;
    }
    *bg = b;
    *numerator = num;
    *expected = exp_sum;
    *valid = ok;
    return 0;
}

#endif
