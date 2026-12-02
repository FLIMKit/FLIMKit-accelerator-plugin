/* Per-pixel one-exponential grid scan, FLIMKit's fitters.py:1159-1245, shared by
 * kernels.c and kernels.cu. The dot products with the scanned basis rows go
 * through its SVD, kept to rounding (w @ (vt @ y)); everything else is direct.
 * Arrays row, work, y and z are read with stride st, as in nnls_core.h. */
#ifndef FLIMKIT_GRID_CORE_H
#define FLIMKIT_GRID_CORE_H

#include "nnls_core.h"

/* row: full raw row; work: n_bins, y: n_idx, z: r scratch. Writes the grid
 * index, amplitude, TVB scale, offset and the chi-square terms. */
HOSTDEV int scan_pixel(const double *row, int64_t n_bins, const int64_t *idx, int64_t n_idx,
                       const double *vt, int64_t r, const double *w, int64_t n_grid,
                       const double *bb, const double *basis, const double *tvb,
                       const double *up, int64_t has_tvb, double n_sync,
                       double *work, double *y, double *z, int64_t st,
                       int32_t *best_out, double *amp_out, double *tvb_out, double *bg_out,
                       double *numerator, double *expected, uint8_t *valid)
{
    double b = 0.0, c0 = 0.0, c1 = 0.0;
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
    if (has_tvb == 1) {
        /* y_perp = y - [tvb, 1] (up y), kept in work for the scan */
        for (int64_t k = 0; k < n_idx; k++) {
            c0 += up[k] * y[k * st];
            c1 += up[n_idx + k] * y[k * st];
        }
        for (int64_t k = 0; k < n_idx; k++)
            work[k * st] = y[k * st] - (c0 * tvb[k] + c1);
    } else {
        for (int64_t k = 0; k < n_idx; k++)
            work[k * st] = y[k * st];
    }
    double dsq = 0.0;
    for (int64_t k = 0; k < n_idx; k++)
        dsq += work[k * st] * work[k * st];
    for (int64_t j = 0; j < r; j++)
        z[j * st] = 0.0;
    for (int64_t k = 0; k < n_idx; k++) {
        double yk = work[k * st];
        for (int64_t j = 0; j < r; j++)
            z[j * st] += vt[j * n_idx + k] * yk;
    }
    int64_t g_best = 0;
    double cost_best = INFINITY, bd_best = 0.0;
    for (int64_t g = 0; g < n_grid; g++) {
        double bd = 0.0;
        for (int64_t j = 0; j < r; j++)
            bd += w[g * r + j] * z[j * st];
        double pos = bd > 0.0 ? bd : 0.0;
        double cost = dsq - pos * pos / bb[g];
        if (cost < cost_best) {
            cost_best = cost;
            g_best = g;
            bd_best = bd;
        }
    }
    double amp = bd_best / bb[g_best];
    amp = amp > 0.0 ? amp : 0.0;
    const double *bg_row = basis + g_best * n_idx;
    double tv = 0.0;
    if (has_tvb == 1) {
        double v0 = 0.0, v1 = 0.0;
        for (int64_t k = 0; k < n_idx; k++) {
            double res = y[k * st] - amp * bg_row[k];
            v0 += up[k] * res;
            v1 += up[n_idx + k] * res;
        }
        tv = v0 > 0.0 ? v0 : 0.0;
        b = v1;
    }
    double num = 0.0, exp_sum = 0.0;
    uint8_t ok = 1;
    for (int64_t k = 0; k < n_idx; k++) {
        double m = amp * bg_row[k] + b;
        if (has_tvb == 1)
            m += tv * tvb[k];
        /* the CPU compares the TVB model with the corrected data, the plain one with the raw */
        double dk = has_tvb == 1 ? y[k * st] : row[idx[k] * st];
        if (!isfinite(dk) || dk < 0.0 || !isfinite(m) || m < 0.0)
            ok = 0;
        double rr = dk - m;
        num += rr * rr / (m > 1.0 ? m : 1.0);
        exp_sum += m < 1.0 ? m : 1.0;
    }
    *best_out = (int32_t)g_best;
    *amp_out = amp;
    *tvb_out = tv;
    *bg_out = b;
    *numerator = num;
    *expected = exp_sum;
    *valid = ok;
    return 0;
}

#endif
