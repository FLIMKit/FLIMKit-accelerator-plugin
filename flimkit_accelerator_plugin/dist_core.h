/* Per-pixel distribution fit with one to three components, FLIMKit's
 * fitters.py:1881-1975 (dist_reconvolution_model in models.py:248). Each
 * component is 200 lifetimes spread over centre +- 4 widths, weighted by the
 * Gaussian or Lorentzian, each exponential circularly convolved with the IRF
 * in O(N) by the recurrence exp_conv uses. Fitted by a bounded
 * Levenberg-Marquardt on the Poisson deviance. */
#ifndef FLIMKIT_DIST_CORE_H
#define FLIMKIT_DIST_CORE_H

#include "nnls_core.h"

#define DIST_Q 200
#define DIST_MAX_COMP 3
#define DIST_NP (3 * DIST_MAX_COMP)
/* dist_step also serves the free-lifetime fit: six lifetimes, six amplitudes, a TVB scale */
#define STEP_MAX_P 13
/* scratch doubles for one component: rates, weights, convolved values, powers, 1 - r^N */
#define DIST_QBUF (5 * DIST_Q)

/* One component of unit amplitude, convolved, bins 0..n_out-1 of out.
 * c and w in seconds, period in seconds (0 for none). */
HOSTDEV void dist_component(double c, double w, int64_t lorentz, const double *irf,
                            int64_t n_grid, double dt, double period, int64_t n_out,
                            double *out, double *qb)
{
    double *r = qb, *wt = qb + DIST_Q, *y = qb + 2 * DIST_Q, *rk = qb + 3 * DIST_Q;
    double *c1 = qb + 4 * DIST_Q;
    c = c > 1e-14 ? c : 1e-14;
    w = w > 1e-14 ? w : 1e-14;
    double half = w / 2.0 > 1e-15 ? w / 2.0 : 1e-15;
    double spread = lorentz == 1 ? 8.0 * half : 4.0 * w;
    double lo = c - spread > 1e-12 ? c - spread : 1e-12;
    double hi = c + spread > lo + 1e-12 ? c + spread : lo + 1e-12;
    double step = (hi - lo) / (double)(DIST_Q - 1), asum = 0.0;
    double wg = w > 1e-15 ? w : 1e-15;
    for (int j = 0; j < DIST_Q; j++) {
        /* np.linspace: start + j * step, the last point exactly stop */
        double tau = j == DIST_Q - 1 ? hi : (double)j * step + lo;
        double u = tau - c, a;
        if (lorentz == 1)
            a = half * half / (u * u + half * half);
        else
            a = exp(-0.5 * (u / wg) * (u / wg));
        asum += a;
        double tq = tau > 1e-15 ? tau : 1e-15;
        r[j] = exp(-dt / tq);
        wt[j] = a * (period > 0.0 ? 1.0 / -expm1(-period / tq) : 1.0);
    }
    if (asum > 0.0)
        for (int j = 0; j < DIST_Q; j++)
            wt[j] /= asum;
    /* y_j[0] = sum_m irf[m] r^((N - m) mod N), then y_j[i] = r y_j[i-1] + (1 - r^N) irf[i] */
    for (int j = 0; j < DIST_Q; j++) {
        y[j] = irf[0];
        rk[j] = 1.0;
    }
    for (int64_t k = 1; k < n_grid; k++) {
        double a = irf[n_grid - k];
        for (int j = 0; j < DIST_Q; j++) {
            rk[j] *= r[j];
            y[j] += rk[j] * a;
        }
    }
    double s = 0.0;
    for (int j = 0; j < DIST_Q; j++) {
        c1[j] = 1.0 - rk[j] * r[j];
        s += wt[j] * y[j];
    }
    out[0] = s;
    for (int64_t i = 1; i < n_out; i++) {
        double a = irf[i];
        s = 0.0;
        for (int j = 0; j < DIST_Q; j++) {
            y[j] = r[j] * y[j] + c1[j] * a;
            s += wt[j] * y[j];
        }
        out[i] = s;
    }
}

typedef struct {
    const double *irf;
    int64_t n_grid;
    double irf_sum;
    double dt;
    double period;
    int64_t n_comp;
    int64_t lorentz;
    const double *unit;
    const double *lo;
    const double *hi;
    const int64_t *idx;
    int64_t n_idx;
    int64_t n_out;
    int64_t max_nfev;
    double ftol;
    double xtol;
} dist_problem_t;

/* the deviance FLIMKit's residuals square to (sum of max(dev, 0)), with its floor m >= 1e-10 */
HOSTDEV double dist_cost(const dist_problem_t *P, const double *p, const double *U,
                         const double *d, double base)
{
    double cost = 0.0;
    for (int64_t k = 0; k < P->n_idx; k++) {
        int64_t i = P->idx[k];
        double m = base;
        for (int64_t c = 0; c < P->n_comp; c++)
            m += p[2 * P->n_comp + c] * U[(c * P->n_out + i)];
        double mm = m > 1e-10 ? m : 1e-10, dk = d[k];
        double dev = dk > 0.0 ? mm - dk + dk * log(dk / mm) : mm;
        cost += dev > 0.0 ? dev : 0.0;
    }
    return cost;
}

HOSTDEV void dist_components(const dist_problem_t *P, const double *p, double *U,
                             double *qb)
{
    for (int64_t c = 0; c < P->n_comp; c++)
        dist_component(p[c] * P->unit[c], p[P->n_comp + c] * P->unit[P->n_comp + c], P->lorentz,
                       P->irf, P->n_grid, P->dt, P->period, P->n_out, U + c * P->n_out, qb);
}

HOSTDEV int dist_solve(double *A, double *b, int64_t n)
{
    for (int64_t j = 0; j < n; j++) {
        double s = A[j * n + j];
        for (int64_t k = 0; k < j; k++)
            s -= A[j * n + k] * A[j * n + k];
        if ((s > 0.0) == 0)
            return -1;
        double dd = sqrt(s);
        A[j * n + j] = dd;
        for (int64_t i = j + 1; i < n; i++) {
            double t = A[i * n + j];
            for (int64_t k = 0; k < j; k++)
                t -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = t / dd;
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

/* Gradient of the deviance and the Fisher matrix weighted by 1/max(m, 1).
 * Amplitude columns are exact; centre and width by forward differences
 * (SciPy's 2-point step, flipped at an upper bound). Fd is n_out scratch. */
HOSTDEV void dist_normal(const dist_problem_t *P, const double *p, const double *U,
                         const double *d, double base, double *Fd, double *J, double *qb,
                         double *g, double *A)
{
    int64_t nc = P->n_comp, np = 3 * nc, n = P->n_idx;
    for (int64_t k = 0; k < n; k++)
        for (int64_t c = 0; c < nc; c++)
            J[(k * np + 2 * nc + c)] = U[(c * P->n_out + P->idx[k])];
    for (int64_t c = 0; c < nc; c++) {
        for (int64_t which = 0; which < 2; which++) {
            int64_t pi = which * nc + c;
            double x = p[pi], h = 1.4901161193847656e-08 * (x > 1.0 ? x : (x < -1.0 ? -x : 1.0));
            if (x + h > P->hi[pi])
                h = -h;
            double xh = x + h;
            h = xh - x;
            double cc = (which == 0 ? xh : p[c]) * P->unit[c];
            double ww = (which == 1 ? xh : p[nc + c]) * P->unit[nc + c];
            dist_component(cc, ww, P->lorentz, P->irf, P->n_grid, P->dt, P->period, P->n_out,
                           Fd, qb);
            double amp = p[2 * nc + c];
            for (int64_t k = 0; k < n; k++) {
                int64_t i = P->idx[k];
                J[(k * np + pi)] = amp * (Fd[i] - U[(c * P->n_out + i)]) / h;
            }
        }
    }
    for (int64_t a = 0; a < np; a++) {
        g[a] = 0.0;
        for (int64_t b = 0; b < np; b++)
            A[a * np + b] = 0.0;
    }
    for (int64_t k = 0; k < n; k++) {
        int64_t i = P->idx[k];
        double m = base;
        for (int64_t c = 0; c < nc; c++)
            m += p[2 * nc + c] * U[(c * P->n_out + i)];
        /* below the floor the cost does not move with the model; where d <= 0 the
         * deviance is m - d, so its slope is 1 */
        double gk = m > 1e-10 ? (d[k] > 0.0 ? 1.0 - d[k] / m : 1.0) : 0.0;
        double wk = 1.0 / (m > 1.0 ? m : 1.0);
        const double *Jk = J + k * np;
        for (int64_t a = 0; a < np; a++) {
            g[a] += gk * Jk[a];
            for (int64_t b = 0; b <= a; b++)
                A[a * np + b] += wk * Jk[a] * Jk[b];
        }
    }
    for (int64_t a = 0; a < np; a++)
        for (int64_t b = 0; b < a; b++)
            A[b * np + a] = A[a * np + b];
}

#ifndef DIST_THETA
#define DIST_THETA 0.995
#endif

/* The damped step, as SciPy's trf takes it with bounds. Variables are scaled
 * by the square root of their distance to the bound the gradient points at
 * (Coleman-Li), and damped by lam times the largest scaled curvature, so a
 * parameter slows as it nears a bound instead of landing on it: an amplitude
 * at exactly 0 leaves its centre and width without a gradient for good. One
 * whose step would still cross stops at DIST_THETA of the way and the rest
 * are solved again with that move accounted for. */
HOSTDEV int dist_step(const double *A, const double *g, double lam, const double *p,
                      const double *lo, const double *hi, int64_t np, double *M, double *del)
{
    int fixed[STEP_MAX_P];
    double rhs[STEP_MAX_P], D[STEP_MAX_P], dt[STEP_MAX_P], mu = 0.0;
    for (int64_t a = 0; a < np; a++) {
        double v = g[a] < 0.0 ? hi[a] - p[a] : p[a] - lo[a];
        D[a] = v > 0.0 ? sqrt(v) : 0.0;
        fixed[a] = D[a] == 0.0;
        dt[a] = 0.0;
        double h = D[a] * D[a] * A[a * np + a];
        mu = h > mu ? h : mu;
    }
    mu = mu > 1e-300 ? mu : 1e-300;
    for (int64_t pass = 0; pass <= np; pass++) {
        for (int64_t a = 0; a < np; a++) {
            for (int64_t b = 0; b < np; b++)
                M[a * np + b] = D[a] * A[a * np + b] * D[b];
            M[a * np + a] += lam * mu;
        }
        for (int64_t a = 0; a < np; a++) {
            rhs[a] = -D[a] * g[a];
            for (int64_t b = 0; b < np; b++)
                if (fixed[b] == 1)
                    rhs[a] -= M[a * np + b] * dt[b];
        }
        for (int64_t a = 0; a < np; a++) {
            if (fixed[a] == 1) {
                for (int64_t b = 0; b < np; b++) {
                    M[a * np + b] = 0.0;
                    M[b * np + a] = 0.0;
                }
                M[a * np + a] = 1.0;
                rhs[a] = dt[a];
            }
        }
        if (dist_solve(M, rhs, np) != 0)
            return -1;
        int crossed = 0;
        for (int64_t a = 0; a < np; a++) {
            if (fixed[a] == 1)
                continue;
            double v = p[a] + D[a] * rhs[a];
            if (v < lo[a] || v > hi[a]) {
                dt[a] = DIST_THETA * ((v < lo[a] ? lo[a] : hi[a]) - p[a]) / D[a];
                fixed[a] = 1;
                crossed = 1;
            } else {
                dt[a] = rhs[a];
            }
        }
        if (crossed == 0)
            break;
    }
    for (int64_t a = 0; a < np; a++)
        del[a] = D[a] * dt[a];
    return 0;
}

/* One pixel from p0. d is the windowed data, base the background times the
 * IRF's sum. U (n_comp x n_out), Fd (n_out) and J (n_idx x 3 n_comp) are
 * scratch. Leaves the solution in p and returns the cost evaluations used. */
HOSTDEV int64_t dist_fit_pixel(const dist_problem_t *P, const double *p0, const double *d,
                               double base, double *p, double *cost_out, double *U, double *Fd,
                               double *J, double *qb)
{
    int64_t nc = P->n_comp, np = 3 * nc;
    double pt[DIST_NP], g[DIST_NP], A[DIST_NP * DIST_NP], M[DIST_NP * DIST_NP], step[DIST_NP];
    for (int64_t k = 0; k < np; k++) {
        double v = p0[k];
        p[k] = v < P->lo[k] ? P->lo[k] : (v > P->hi[k] ? P->hi[k] : v);
    }
    dist_components(P, p, U, qb);
    double cost = dist_cost(P, p, U, d, base), lam = 1e-3;
    int64_t nfev = 1;
    while (nfev < P->max_nfev) {
        dist_normal(P, p, U, d, base, Fd, J, qb, g, A);
        int accepted = 0;
        while (lam < 1e12 && nfev < P->max_nfev) {
            if (dist_step(A, g, lam, p, P->lo, P->hi, np, M, step) == 0) {
                double dp = 0.0, pn = 0.0;
                for (int64_t a = 0; a < np; a++) {
                    double v = p[a] + step[a];
                    pt[a] = v < P->lo[a] ? P->lo[a] : (v > P->hi[a] ? P->hi[a] : v);
                    dp += (pt[a] - p[a]) * (pt[a] - p[a]);
                    pn += p[a] * p[a];
                }
                if (dp == 0.0)
                    break;
                dist_components(P, pt, U, qb);
                double ct = dist_cost(P, pt, U, d, base);
                nfev++;
                if (ct < cost) {
                    /* predicted reduction from the quadratic model, as trf's ratio */
                    double pred = 0.0;
                    for (int64_t a = 0; a < np; a++) {
                        double s2 = 0.0;
                        for (int64_t b = 0; b < np; b++)
                            s2 += A[a * np + b] * (pt[b] - p[b]);
                        pred -= (pt[a] - p[a]) * (g[a] + 0.5 * s2);
                    }
                    double ratio = pred > 0.0 ? (cost - ct) / pred : 0.0;
                    double rel = (cost - ct) / (cost > 1e-300 ? cost : 1e-300);
                    for (int64_t a = 0; a < np; a++)
                        p[a] = pt[a];
                    cost = ct;
                    if (ratio > 0.75)
                        lam = lam * 0.1 > 1e-12 ? lam * 0.1 : 1e-12;
                    else if (ratio < 0.25)
                        lam *= 4.0;
                    /* SciPy's tests: ftol only on a step the model predicted well */
                    accepted = ((rel < P->ftol && ratio > 0.25)
                                || sqrt(dp) < P->xtol * (P->xtol + sqrt(pn))) ? 2 : 1;
                    break;
                }
                /* rejected: U holds the trial, put the current point back */
                dist_components(P, p, U, qb);
            }
            lam *= 10.0;
        }
        if (accepted != 1)
            break;
    }
    *cost_out = cost;
    return nfev;
}

/* FLIMKit's chi-square terms for the model at p against the raw window */
HOSTDEV void dist_chi2(const dist_problem_t *P, const double *p, const double *U,
                       const double *d, double base,
                       double *numerator, double *expected, uint8_t *valid)
{
    double num = 0.0, exp_sum = 0.0;
    uint8_t ok = 1;
    for (int64_t k = 0; k < P->n_idx; k++) {
        int64_t i = P->idx[k];
        double m = base;
        for (int64_t c = 0; c < P->n_comp; c++)
            m += p[2 * P->n_comp + c] * U[(c * P->n_out + i)];
        double dk = d[k];
        if (!isfinite(dk) || dk < 0.0 || !isfinite(m) || m < 0.0)
            ok = 0;
        double rr = dk - m;
        num += rr * rr / (m > 1.0 ? m : 1.0);
        exp_sum += m < 1.0 ? m : 1.0;
    }
    *numerator = num;
    *expected = exp_sum;
    *valid = ok;
}

#endif
