/* The free-lifetime kernel from kernels.c on an NVIDIA GPU, in double precision.
 *
 * One thread per pixel. Each launch gives every unfinished pixel a bounded
 * number of Levenberg-Marquardt steps and saves its state, so no launch
 * outlasts the Windows display watchdog, and finished pixels drop out between
 * launches. The step sequence is the one in kernels.c, so the lifetimes match.
 *
 * flimkit_cu_grid_screen screens the one-component scans (lifetime, and
 * distribution centre and width) in float32 for kernels.c to score exactly.
 *
 * flimkit_cu_fixed_tau_nnls is the exact NNLS from kernels.c, sharing its
 * per-pixel code through nnls_core.h; the image crosses once, in its own dtype.
 *
 * flimkit_cu_fixed_tau_poisson is the Poisson maximum-likelihood fixed-lifetime
 * fit from kernels.c, one thread per pixel, run over pixels in bounded batches.
 *
 * Built only when nvcc is on PATH. Without it the add-on fits on the CPU. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define MAX_EXP 3
#define MAX_P 6
#define MAX_PP 36
#define BLOCK 128

extern "C" EXPORT int flimkit_cu_abi_version(void) { return 13; }

extern "C" EXPORT int flimkit_cu_available(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return 0;
    return n > 0 ? 1 : 0;
}

extern "C" EXPORT int flimkit_cu_threads(void) { return 0; }

extern "C" EXPORT int flimkit_cu_device_count(void)
{
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

__device__ static int cholesky_solve(double *A, double *b, int n)
{
    for (int j = 0; j < n; j++) {
        double s = A[j * n + j];
        for (int k = 0; k < j; k++)
            s -= A[j * n + k] * A[j * n + k];
        if (!(s > 0.0))
            return -1;
        double d = sqrt(s);
        A[j * n + j] = d;
        for (int i = j + 1; i < n; i++) {
            double t = A[i * n + j];
            for (int k = 0; k < j; k++)
                t -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = t / d;
        }
    }
    for (int i = 0; i < n; i++) {
        double t = b[i];
        for (int k = 0; k < i; k++)
            t -= A[i * n + k] * b[k];
        b[i] = t / A[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double t = b[i];
        for (int k = i + 1; k < n; k++)
            t -= A[k * n + i] * b[k];
        b[i] = t / A[i * n + i];
    }
    return 0;
}

struct args_t {
    const double *data;
    const double *w_data;
    const double *bg;
    const double *irf;
    const int64_t *idx;
    int n_bins;
    int n_fit;
    int n_exp;
    double irf_sum;
    double dt;
    double period_bins;
    const double *bounds;
    int max_iter;
    double tol;
};

__device__ static double evaluate(const args_t a, const double *p, int b,
                                  double *A, double *g, int want_jac)
{
    int n = a.n_bins, ne = a.n_exp, np = 2 * ne;
    double r[MAX_EXP], drdt[MAX_EXP], rn[MAX_EXP], rn1[MAX_EXP];
    double y[MAX_EXP], z[MAX_EXP], jq[MAX_P], gain[MAX_EXP], dgain[MAX_EXP];
    for (int j = 0; j < ne; j++) {
        double tau = p[j] > 1e-6 ? p[j] : 1e-6;
        r[j] = exp(-a.dt / tau);
        drdt[j] = r[j] * a.dt / (tau * tau);
        rn[j] = pow(r[j], (double)n);
        rn1[j] = pow(r[j], (double)(n - 1));
        gain[j] = 1.0;
        dgain[j] = 0.0;
        if (a.period_bins > 0.0) {
            gain[j] = 1.0 / (1.0 - pow(r[j], a.period_bins));
            dgain[j] = a.period_bins * pow(r[j], a.period_bins - 1.0) * gain[j] * gain[j];
        }
    }
    if (want_jac) {
        for (int k = 0; k < np; k++) {
            g[k] = 0.0;
            for (int l = 0; l < np; l++)
                A[k * np + l] = 0.0;
        }
    }
    double base = a.bg[b] * a.irf_sum, cost = 0.0;
    double y_prev[MAX_EXP], z_prev[MAX_EXP];
    for (int j = 0; j < ne; j++) {
        double y0 = a.irf[0], z0 = 0.0, rk = 1.0, rk1 = 1.0;
        for (int k = 1; k < n; k++) {
            rk1 = rk;
            rk *= r[j];
            y0 += rk * a.irf[n - k];
            z0 += (double)k * rk1 * a.irf[n - k];
        }
        y_prev[j] = y0;
        z_prev[j] = z0;
    }
    int q = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0) {
            for (int j = 0; j < ne; j++) {
                double yi = r[j] * y_prev[j] + (1.0 - rn[j]) * a.irf[i];
                double zi = y_prev[j] + r[j] * z_prev[j] - (double)n * rn1[j] * a.irf[i];
                y_prev[j] = yi;
                z_prev[j] = zi;
            }
        }
        if (q >= a.n_fit || a.idx[q] != (int64_t)i)
            continue;
        q++;
        double m = base;
        for (int j = 0; j < ne; j++) {
            y[j] = y_prev[j] * gain[j];
            z[j] = z_prev[j] * gain[j] + y_prev[j] * dgain[j];
            m += p[ne + j] * y[j];
        }
        /* Poisson maximum likelihood by Fisher scoring: weights from the current model, cost is the deviance */
        double mm = m > 1e-12 ? m : 1e-12, di = a.data[(size_t)b * n + i];
        cost += di > 0.0 ? 2.0 * (mm - di + di * log(di / mm)) : 2.0 * mm;
        double w = sqrt(mm > 1.0 ? mm : 1.0);
        /* the deviance's exact slope times w, as FLIMKit's nb_freetau */
        double ri = (m > 1e-12 ? (di > 0.0 ? 1.0 - di / mm : 1.0) : 0.0) * w;
        if (want_jac) {
            for (int j = 0; j < ne; j++) {
                jq[j] = p[ne + j] * z[j] * drdt[j] / w;
                jq[ne + j] = y[j] / w;
            }
            for (int k = 0; k < np; k++) {
                g[k] -= jq[k] * ri;
                for (int l = 0; l <= k; l++)
                    A[k * np + l] += jq[k] * jq[l];
            }
        }
    }
    if (want_jac) {
        for (int k = 0; k < np; k++)
            for (int l = 0; l < k; l++)
                A[l * np + k] = A[k * np + l];
    }
    return cost;
}

__global__ static void fit_steps(args_t a, int max_steps, const int *active, int n_active,
                                 double *P, double *Ast, double *gst, double *cst,
                                 double *lamst, int *itst, int8_t *flags)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_active)
        return;
    int b = active[t];
    int ne = a.n_exp, np = 2 * ne;
    double p[MAX_P], pt[MAX_P], lo[MAX_P], hi[MAX_P];
    double A[MAX_PP], M[MAX_PP], g[MAX_P], step[MAX_P];
    for (int k = 0; k < np; k++) {
        lo[k] = a.bounds[MAX_P + k];
        hi[k] = a.bounds[2 * MAX_P + k];
    }
    int fresh = flags[b] == 0;
    double cost = 0.0, lam = 0.0;
    int it = 0;
    if (fresh) {
        for (int k = 0; k < np; k++) {
            double v = a.bounds[k];
            p[k] = v < lo[k] ? lo[k] : (v > hi[k] ? hi[k] : v);
            pt[k] = p[k];
        }
        cost = evaluate(a, p, b, A, g, 1);
        lam = 1e-3;
        fresh = 0;
    } else {
        for (int k = 0; k < np; k++) {
            p[k] = P[(size_t)b * MAX_P + k];
            g[k] = gst[(size_t)b * MAX_P + k];
        }
        for (int k = 0; k < np * np; k++)
            A[k] = Ast[(size_t)b * MAX_PP + k];
        cost = cst[b];
        lam = lamst[b];
        it = itst[b];
    }
    int done = 0;
    for (int steps = 0; steps < max_steps; steps++) {
        if (lam >= 1e12) {
            done = 1;
            break;
        }
        for (int k = 0; k < np * np; k++)
            M[k] = A[k];
        for (int k = 0; k < np; k++) {
            double dk = A[k * np + k];
            M[k * np + k] += lam * (dk > 1e-30 ? dk : 1e-30);
            step[k] = g[k];
        }
        for (int k = 0; k < np; k++) {
            if ((p[k] <= lo[k] && g[k] < 0.0) || (p[k] >= hi[k] && g[k] > 0.0)) {
                for (int l = 0; l < np; l++) {
                    M[k * np + l] = 0.0;
                    M[l * np + k] = 0.0;
                }
                M[k * np + k] = 1.0;
                step[k] = 0.0;
            }
        }
        if (cholesky_solve(M, step, np) != 0) {
            lam *= 10.0;
            continue;
        }
        for (int k = 0; k < np; k++) {
            double v = p[k] + step[k];
            pt[k] = v < lo[k] ? lo[k] : (v > hi[k] ? hi[k] : v);
        }
        double ct = evaluate(a, pt, b, NULL, NULL, 0);
        if (ct < cost) {
            double rel = (cost - ct) / (cost > 1e-300 ? cost : 1e-300);
            double dp = 0.0, pn = 0.0;
            for (int k = 0; k < np; k++) {
                dp += (pt[k] - p[k]) * (pt[k] - p[k]);
                pn += p[k] * p[k];
                p[k] = pt[k];
            }
            cost = evaluate(a, p, b, A, g, 1);
            lam = lam * 0.1 > 1e-12 ? lam * 0.1 : 1e-12;
            if (rel < a.tol || dp <= a.tol * a.tol * (pn + a.tol)) {
                done = 1;
                break;
            }
            it++;
            if (it >= a.max_iter) {
                done = 1;
                break;
            }
        } else {
            lam *= 10.0;
        }
    }
    for (int k = 0; k < np; k++)
        P[(size_t)b * MAX_P + k] = p[k];
    cst[b] = cost;
    itst[b] = it;
    if (done) {
        flags[b] = 2;
    } else {
        flags[b] = 1;
        lamst[b] = lam;
        for (int k = 0; k < np; k++)
            gst[(size_t)b * MAX_P + k] = g[k];
        for (int k = 0; k < np * np; k++)
            Ast[(size_t)b * MAX_PP + k] = A[k];
    }
}

__global__ static void chi2_kernel(args_t a, const double *P, int n_pix,
                                   double *numerator, double *expected, uint8_t *valid)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_pix)
        return;
    int n = a.n_bins, ne = a.n_exp;
    double p[MAX_P];
    for (int k = 0; k < 2 * ne; k++)
        p[k] = P[(size_t)b * MAX_P + k];
    double r[MAX_EXP], rn[MAX_EXP], y_prev[MAX_EXP], gain[MAX_EXP];
    for (int j = 0; j < ne; j++) {
        double tau = p[j] > 1e-6 ? p[j] : 1e-6;
        r[j] = exp(-a.dt / tau);
        rn[j] = pow(r[j], (double)n);
        gain[j] = a.period_bins > 0.0 ? 1.0 / (1.0 - pow(r[j], a.period_bins)) : 1.0;
        double y0 = a.irf[0], rk = 1.0;
        for (int k = 1; k < n; k++) {
            rk *= r[j];
            y0 += rk * a.irf[n - k];
        }
        y_prev[j] = y0;
    }
    double base = a.bg[b] * a.irf_sum, num = 0.0, exp_sum = 0.0;
    uint8_t ok = 1;
    int q = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0) {
            for (int j = 0; j < ne; j++)
                y_prev[j] = r[j] * y_prev[j] + (1.0 - rn[j]) * a.irf[i];
        }
        if (q >= a.n_fit || a.idx[q] != (int64_t)i)
            continue;
        q++;
        double m = base;
        for (int j = 0; j < ne; j++)
            m += p[ne + j] * y_prev[j] * gain[j];
        double dk = a.data[(size_t)b * n + i];
        if (!isfinite(dk) || dk < 0.0 || !isfinite(m) || m < 0.0)
            ok = 0;
        double rr = dk - m;
        num += rr * rr / (m > 1.0 ? m : 1.0);
        exp_sum += m < 1.0 ? m : 1.0;
    }
    numerator[b] = num;
    expected[b] = exp_sum;
    valid[b] = ok;
}

#define CHECK(call) do { if ((call) != cudaSuccess) { rc = -3; goto done; } } while (0)

/* Same arguments and the same meaning as flimkit_c_free_tau in kernels.c.
 * Returns 0, -1 on a bad shape, -3 on any CUDA failure, which hands the fit
 * back so the caller can use the CPU kernel. */
extern "C" EXPORT int flimkit_cu_free_tau(
    const double *data, const double *w_data, const double *bg,
    int64_t n_pix, int64_t n_bins, int64_t n_exp,
    const double *irf, const int64_t *idx, int64_t n_fit, double dt, double period_bins,
    const double *tvb, int64_t has_tvb, double n_sync_model,
    const double *p0, const double *lo, const double *hi,
    int64_t max_iter, double tol,
    double *out_p, double *out_cost, int32_t *out_iter,
    double *numerator, double *expected, uint8_t *valid)
{
    /* the same arguments as flimkit_c_free_tau; a TVB or pile-up in the model is C only */
    if (n_exp < 1 || n_exp > MAX_EXP || n_bins < 2 || n_fit < 1 || n_pix < 1
            || has_tvb == 1 || n_sync_model > 0.0)
        return -1;
    int rc = 0;
    size_t cells = (size_t)n_pix * (size_t)n_bins;
    double *d_data = NULL, *d_w = NULL, *d_bg = NULL, *d_irf = NULL, *d_bounds = NULL;
    double *d_P = NULL, *d_A = NULL, *d_g = NULL, *d_cost = NULL, *d_lam = NULL;
    double *d_num = NULL, *d_exp = NULL;
    int64_t *d_idx = NULL;
    int32_t *d_it = NULL;
    int *d_active = NULL;
    int8_t *d_flags = NULL;
    uint8_t *d_valid = NULL;
    int8_t *flags = (int8_t *)calloc((size_t)n_pix, 1);
    int *active = (int *)malloc((size_t)n_pix * sizeof(int));
    double bounds[3 * MAX_P];
    if (flags == NULL || active == NULL) {
        rc = -2;
        goto done;
    }
    for (int k = 0; k < 3 * MAX_P; k++)
        bounds[k] = 0.0;
    for (int k = 0; k < 2 * (int)n_exp; k++) {
        bounds[k] = p0[k];
        bounds[MAX_P + k] = lo[k];
        bounds[2 * MAX_P + k] = hi[k];
    }
    CHECK(cudaMalloc(&d_data, cells * sizeof(double)));
    CHECK(cudaMalloc(&d_w, cells * sizeof(double)));
    CHECK(cudaMalloc(&d_bg, (size_t)n_pix * sizeof(double)));
    CHECK(cudaMalloc(&d_irf, (size_t)n_bins * sizeof(double)));
    CHECK(cudaMalloc(&d_idx, (size_t)n_fit * sizeof(int64_t)));
    CHECK(cudaMalloc(&d_bounds, 3 * MAX_P * sizeof(double)));
    CHECK(cudaMalloc(&d_P, (size_t)n_pix * MAX_P * sizeof(double)));
    CHECK(cudaMalloc(&d_A, (size_t)n_pix * MAX_PP * sizeof(double)));
    CHECK(cudaMalloc(&d_g, (size_t)n_pix * MAX_P * sizeof(double)));
    CHECK(cudaMalloc(&d_cost, (size_t)n_pix * sizeof(double)));
    CHECK(cudaMalloc(&d_lam, (size_t)n_pix * sizeof(double)));
    CHECK(cudaMalloc(&d_it, (size_t)n_pix * sizeof(int32_t)));
    CHECK(cudaMalloc(&d_num, (size_t)n_pix * sizeof(double)));
    CHECK(cudaMalloc(&d_exp, (size_t)n_pix * sizeof(double)));
    CHECK(cudaMalloc(&d_valid, (size_t)n_pix));
    CHECK(cudaMalloc(&d_flags, (size_t)n_pix));
    CHECK(cudaMalloc(&d_active, (size_t)n_pix * sizeof(int)));
    CHECK(cudaMemcpy(d_data, data, cells * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_w, w_data, cells * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_bg, bg, (size_t)n_pix * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_irf, irf, (size_t)n_bins * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_idx, idx, (size_t)n_fit * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_bounds, bounds, 3 * MAX_P * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_flags, 0, (size_t)n_pix));

    args_t a;
    a.data = d_data;
    a.w_data = d_w;
    a.bg = d_bg;
    a.irf = d_irf;
    a.idx = d_idx;
    a.n_bins = (int)n_bins;
    a.n_fit = (int)n_fit;
    a.n_exp = (int)n_exp;
    a.irf_sum = 0.0;
    for (int64_t i = 0; i < n_bins; i++)
        a.irf_sum += irf[i];
    a.dt = dt;
    a.period_bins = period_bins;
    a.bounds = d_bounds;
    a.max_iter = (int)max_iter;
    a.tol = tol;

    {
        int64_t n_active = n_pix;
        for (int64_t i = 0; i < n_pix; i++)
            active[i] = (int)i;
        int max_steps = 4;
        int64_t max_px = n_pix;
        while (n_active > 0) {
            int64_t part = n_active < max_px ? n_active : max_px;
            CHECK(cudaMemcpy(d_active, active, (size_t)part * sizeof(int),
                             cudaMemcpyHostToDevice));
            int grid = (int)((part + BLOCK - 1) / BLOCK);
            cudaEvent_t t0, t1;
            CHECK(cudaEventCreate(&t0));
            CHECK(cudaEventCreate(&t1));
            CHECK(cudaEventRecord(t0));
            fit_steps<<<grid, BLOCK>>>(a, max_steps, d_active, (int)part, d_P, d_A, d_g,
                                       d_cost, d_lam, d_it, d_flags);
            CHECK(cudaEventRecord(t1));
            CHECK(cudaEventSynchronize(t1));
            float ms = 0.0f;
            CHECK(cudaEventElapsedTime(&ms, t0, t1));
            cudaEventDestroy(t0);
            cudaEventDestroy(t1);
            if (cudaGetLastError() != cudaSuccess) {
                rc = -3;
                goto done;
            }
            CHECK(cudaMemcpy(flags, d_flags, (size_t)n_pix, cudaMemcpyDeviceToHost));
            int64_t before = n_active, kept = 0;
            for (int64_t i = 0; i < n_active; i++) {
                if (flags[active[i]] != 2)
                    active[kept++] = active[i];
            }
            n_active = kept;
            if (ms < 150.0f && part == before && max_steps < 256)
                max_steps *= 2;
            else if (ms > 300.0f) {
                if (max_steps > 1)
                    max_steps /= 2;
                else if (max_px > BLOCK)
                    max_px /= 2;
            }
        }
    }
    {
        int grid = (int)((n_pix + BLOCK - 1) / BLOCK);
        chi2_kernel<<<grid, BLOCK>>>(a, d_P, (int)n_pix, d_num, d_exp, d_valid);
        CHECK(cudaDeviceSynchronize());
        if (cudaGetLastError() != cudaSuccess) {
            rc = -3;
            goto done;
        }
    }
    {
        double *staged = (double *)malloc((size_t)n_pix * MAX_P * sizeof(double));
        if (staged == NULL) {
            rc = -2;
            goto done;
        }
        if (cudaMemcpy(staged, d_P, (size_t)n_pix * MAX_P * sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            free(staged);
            rc = -3;
            goto done;
        }
        for (int64_t b = 0; b < n_pix; b++)
            for (int64_t k = 0; k < 2 * n_exp; k++)
                out_p[b * 2 * n_exp + k] = staged[b * MAX_P + k];
        free(staged);
    }
    CHECK(cudaMemcpy(out_cost, d_cost, (size_t)n_pix * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(out_iter, d_it, (size_t)n_pix * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(numerator, d_num, (size_t)n_pix * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(expected, d_exp, (size_t)n_pix * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(valid, d_valid, (size_t)n_pix, cudaMemcpyDeviceToHost));
    for (int64_t b = 0; b < n_pix; b++) {
        if (!isfinite(out_cost[b]))
            out_iter[b] = -1;
    }
done:
    free(flags);
    free(active);
    cudaFree(d_data);
    cudaFree(d_w);
    cudaFree(d_bg);
    cudaFree(d_irf);
    cudaFree(d_idx);
    cudaFree(d_bounds);
    cudaFree(d_P);
    cudaFree(d_A);
    cudaFree(d_g);
    cudaFree(d_cost);
    cudaFree(d_lam);
    cudaFree(d_it);
    cudaFree(d_num);
    cudaFree(d_exp);
    cudaFree(d_valid);
    cudaFree(d_flags);
    cudaFree(d_active);
    return rc;
}

struct poisson_args {
    const float *decay;
    int *idx;
    const double *a;
    const double *colsum;
    int n_bins;
    int n_exp;
    int iters;
    double tol;
};

__global__ static void poisson_kernel(poisson_args g, int n, double *amps, double *offset,
                                      double *numerator, double *expected, uint8_t *valid)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n)
        return;
    int n_bins = g.n_bins, n_exp = g.n_exp, n_col = n_exp + 1;
    double inv_bins = 1.0 / (double)n_bins;
    const float *d = g.decay + (size_t)p * n_bins;
    int *idx = g.idx + (size_t)p * n_bins;
    double *amp = amps + (size_t)p * n_exp;
    double a[MAX_EXP + 1], num[MAX_EXP + 1];
    int m = 0;
    double tot = 0.0;
    for (int k = 0; k < n_bins; k++) {
        if (d[k] > 0.0f) {
            idx[m++] = k;
            tot += d[k];
        }
    }
    for (int e = 0; e < n_exp; e++)
        amp[e] = 0.0;
    offset[p] = 0.0;
    if (m == 0) {
        numerator[p] = 0.0;
        expected[p] = 0.0;
        valid[p] = 0;
        return;
    }
    for (int c = 0; c < n_col; c++)
        a[c] = tot / (double)n_col / g.colsum[c];
    for (int it = 0; it < g.iters; it++) {
        for (int c = 0; c < n_col; c++)
            num[c] = 0.0;
        for (int j = 0; j < m; j++) {
            int b = idx[j];
            const double *row = g.a + (size_t)b * n_exp;
            double mu = a[n_exp] * inv_bins;
            for (int e = 0; e < n_exp; e++)
                mu += a[e] * row[e];
            if (mu < 1e-12)
                mu = 1e-12;
            double r = (double)d[b] / mu;
            for (int e = 0; e < n_exp; e++)
                num[e] += r * row[e];
            num[n_exp] += r * inv_bins;
        }
        double dmax = 0.0;
        for (int c = 0; c < n_col; c++) {
            double next = a[c] * num[c] / g.colsum[c];
            double diff = fabs(next - a[c]) / (a[c] + 1e-12);
            if (diff > dmax)
                dmax = diff;
            a[c] = next;
        }
        if (dmax < g.tol)
            break;
    }
    double b0 = a[n_exp] * inv_bins;
    for (int e = 0; e < n_exp; e++)
        amp[e] = a[e];
    offset[p] = b0;
    double sq = 0.0, exp_sum = 0.0;
    uint8_t ok = 1;
    for (int k = 0; k < n_bins; k++) {
        double mm = b0;
        for (int e = 0; e < n_exp; e++)
            mm += amp[e] * g.a[(size_t)k * n_exp + e];
        double dk = d[k];
        if (!isfinite(dk) || dk < 0.0 || !isfinite(mm) || mm < 0.0)
            ok = 0;
        double r = dk - mm;
        sq += r * r / (mm > 1.0 ? mm : 1.0);
        exp_sum += mm < 1.0 ? mm : 1.0;
    }
    numerator[p] = sq;
    expected[p] = exp_sum;
    valid[p] = ok;
}

/* Same arguments and the same meaning as flimkit_c_fixed_tau_poisson in kernels.c.
 * Returns 0, -1 on a bad shape, -2 when host memory ran out, -3 on any CUDA
 * failure, which hands the fit back so the caller can use the CPU kernel. */
extern "C" EXPORT int flimkit_cu_fixed_tau_poisson(
    const float *decay, int64_t n_pix, int64_t n_bins, const double *a, int64_t n_exp,
    int64_t iters, double tol,
    double *amps, double *offset, double *numerator, double *expected, uint8_t *valid)
{
    if (n_exp < 1 || n_exp > MAX_EXP || n_bins < 1)
        return -1;
    int rc = 0;
    double colsum[MAX_EXP + 1];
    double *d_a = NULL, *d_colsum = NULL, *d_amps = NULL, *d_off = NULL;
    double *d_num = NULL, *d_exp = NULL;
    float *d_decay = NULL;
    int *d_idx = NULL;
    uint8_t *d_valid = NULL;
    int64_t chunk = (int64_t)(192u * 1024u * 1024u) / (8 * n_bins);
    if (chunk > 131072)
        chunk = 131072;
    if (chunk < BLOCK)
        chunk = BLOCK;
    if (chunk > n_pix)
        chunk = n_pix;
    for (int64_t e = 0; e < n_exp; e++) {
        colsum[e] = 0.0;
        for (int64_t k = 0; k < n_bins; k++)
            colsum[e] += a[k * n_exp + e];
    }
    colsum[n_exp] = 1.0;
    CHECK(cudaMalloc(&d_a, (size_t)(n_bins * n_exp) * sizeof(double)));
    CHECK(cudaMalloc(&d_colsum, (size_t)(n_exp + 1) * sizeof(double)));
    CHECK(cudaMalloc(&d_decay, (size_t)(chunk * n_bins) * sizeof(float)));
    CHECK(cudaMalloc(&d_idx, (size_t)(chunk * n_bins) * sizeof(int)));
    CHECK(cudaMalloc(&d_amps, (size_t)(chunk * n_exp) * sizeof(double)));
    CHECK(cudaMalloc(&d_off, (size_t)chunk * sizeof(double)));
    CHECK(cudaMalloc(&d_num, (size_t)chunk * sizeof(double)));
    CHECK(cudaMalloc(&d_exp, (size_t)chunk * sizeof(double)));
    CHECK(cudaMalloc(&d_valid, (size_t)chunk));
    CHECK(cudaMemcpy(d_a, a, (size_t)(n_bins * n_exp) * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_colsum, colsum, (size_t)(n_exp + 1) * sizeof(double),
                     cudaMemcpyHostToDevice));
    for (int64_t first = 0; first < n_pix; first += chunk) {
        int64_t part = n_pix - first < chunk ? n_pix - first : chunk;
        poisson_args g;
        g.decay = d_decay;
        g.idx = d_idx;
        g.a = d_a;
        g.colsum = d_colsum;
        g.n_bins = (int)n_bins;
        g.n_exp = (int)n_exp;
        g.iters = (int)iters;
        g.tol = tol;
        CHECK(cudaMemcpy(d_decay, decay + first * n_bins, (size_t)(part * n_bins) * sizeof(float),
                         cudaMemcpyHostToDevice));
        int grid = (int)((part + BLOCK - 1) / BLOCK);
        poisson_kernel<<<grid, BLOCK>>>(g, (int)part, d_amps, d_off, d_num, d_exp, d_valid);
        CHECK(cudaDeviceSynchronize());
        if (cudaGetLastError() != cudaSuccess) {
            rc = -3;
            goto done;
        }
        CHECK(cudaMemcpy(amps + first * n_exp, d_amps, (size_t)(part * n_exp) * sizeof(double),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(offset + first, d_off, (size_t)part * sizeof(double),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(numerator + first, d_num, (size_t)part * sizeof(double),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(expected + first, d_exp, (size_t)part * sizeof(double),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(valid + first, d_valid, (size_t)part, cudaMemcpyDeviceToHost));
    }
done:
    cudaFree(d_a);
    cudaFree(d_colsum);
    cudaFree(d_decay);
    cudaFree(d_idx);
    cudaFree(d_amps);
    cudaFree(d_off);
    cudaFree(d_num);
    cudaFree(d_exp);
    cudaFree(d_valid);
    return rc;
}

#include <string.h>
#include "nnls_core.h"

/* block rows (row-major, the image's dtype) -> bin-major doubles, through a
 * 32 x 32 shared tile so both the read and the write are coalesced */
__global__ void transpose_kernel(const void *stage, int64_t dtype, int64_t n_bins, int64_t part,
                                 int64_t st, double *row)
{
    __shared__ double tile[32][33];
    int64_t k0 = (int64_t)blockIdx.x * 32, p0 = (int64_t)blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        int64_t p = p0 + i, k = k0 + threadIdx.x;
        if (p < part && k < n_bins)
            tile[i][threadIdx.x] = read_bin(stage, dtype, p * n_bins + k);
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        int64_t k = k0 + i, p = p0 + threadIdx.x;
        if (p < part && k < n_bins)
            row[k * st + p] = tile[threadIdx.x][i];
    }
}

__global__ void nnls_kernel(int64_t n_bins, int64_t part, int64_t st,
                            const int64_t *idx, int64_t n_idx, const double *a, int64_t n_exp,
                            const double *tvb, int64_t has_tvb, const double *solvers,
                            int64_t n_sub, const double *gram, double n_sync, double *scratch,
                            double *coeffs, double *bg, double *numerator, double *expected,
                            uint8_t *valid, int *failed)
{
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= part)
        return;
    int64_t n_cols = n_exp + 2 * has_tvb;
    /* scratch is three bin-major planes of n_bins x st: row, work, y */
    double *row = scratch + p, *work = row + n_bins * st, *y = work + n_bins * st;
    if (fit_pixel(row, n_bins, idx, n_idx, a, n_exp, tvb, has_tvb, solvers, n_sub, gram,
                  n_sync, work, y, st, coeffs + p * n_cols, bg + p, numerator + p, expected + p,
                  valid + p) != 0)
        *failed = 1;
}

#define CUCHECK(call) do { if ((call) != cudaSuccess) { rc = -4; goto done; } } while (0)

/* One per-pixel output: where it goes on the host and how many bytes per pixel.
 * Doubles first, then int32, then bytes, so every plane stays aligned. */
typedef struct {
    char *host;
    int64_t bytes;
} plane_t;

#define MAX_PLANES 8

/* Launches the fit on one staged block; d_planes[i] are the device planes in the
 * order given, d_fail the block's failure flag. */
typedef void (*launch_fn)(void *ctx, cudaStream_t s, int64_t part, int64_t chunk,
                          double *d_scratch, char **d_planes, int *d_fail);

/* The shared GPU data path: only the rows in pix cross to the device, once, in
 * the image's own dtype. The host gathers each block straight into a pinned
 * buffer, two streams overlap one block's gather and copy with the other's fit,
 * a coalesced transpose puts each block bin-major into the scratch planes (rows
 * first), and every output plane comes back in one pinned copy per block.
 * Returns 0, -3 if a block reported a pile-up failure, -4 any CUDA failure. */
static int run_blocks(const void *stack, int64_t dtype, int64_t n_bins, const int64_t *pix,
                      int64_t n_pix, int64_t budget_bytes, int64_t scratch_doubles,
                      const plane_t *planes, int n_planes, launch_fn launch, void *ctx)
{
    int rc = 0;
    int64_t dsz = dtype == DT_F64 ? 8 : dtype == DT_U16 ? 2 : 4;
    int64_t row_bytes = n_bins * dsz;
    int64_t out_bytes = 0;
    for (int i = 0; i < n_planes; i++)
        out_bytes += planes[i].bytes;
    int64_t per_pixel = row_bytes + scratch_doubles * 8 + out_bytes;
    int64_t chunk = budget_bytes / (2 * per_pixel);
    if (chunk > n_pix)
        chunk = n_pix;
    if (chunk > 65535LL * 32)
        chunk = 65535LL * 32;
    if (chunk < BLOCK)
        chunk = n_pix < BLOCK ? n_pix : BLOCK;
    int64_t first_of[2] = {-1, -1}, part_of[2] = {0, 0};
    cudaStream_t stream[2] = {NULL, NULL};
    char *h_stage[2] = {NULL, NULL}, *h_out[2] = {NULL, NULL};
    char *d_stage[2] = {NULL, NULL}, *d_out[2] = {NULL, NULL};
    double *d_scratch[2] = {NULL, NULL};
    for (int s = 0; s < 2; s++) {
        CUCHECK(cudaStreamCreate(&stream[s]));
        CUCHECK(cudaHostAlloc((void **)&h_stage[s], (size_t)(chunk * row_bytes), cudaHostAllocDefault));
        CUCHECK(cudaHostAlloc((void **)&h_out[s], (size_t)(8 + chunk * out_bytes), cudaHostAllocDefault));
        CUCHECK(cudaMalloc((void **)&d_stage[s], (size_t)(chunk * row_bytes)));
        CUCHECK(cudaMalloc((void **)&d_out[s], (size_t)(8 + chunk * out_bytes)));
        CUCHECK(cudaMalloc((void **)&d_scratch[s], (size_t)(chunk * scratch_doubles) * sizeof(double)));
    }
    /* per slot: failed flag (8 bytes) | each plane, chunk pixels long */
    for (int64_t b = 0, first = 0; first < n_pix || first_of[0] >= 0 || first_of[1] >= 0; b++) {
        int s = (int)(b % 2);
        if (first_of[s] >= 0) {
            CUCHECK(cudaStreamSynchronize(stream[s]));
            int64_t f = first_of[s], m = part_of[s];
            char *o = h_out[s] + 8;
            for (int i = 0; i < n_planes; i++) {
                memcpy(planes[i].host + f * planes[i].bytes, o, (size_t)(m * planes[i].bytes));
                o += chunk * planes[i].bytes;
            }
            if (*(int *)h_out[s] != 0)
                rc = -3;
            first_of[s] = -1;
        }
        if (first >= n_pix)
            continue;
        int64_t part = n_pix - first < chunk ? n_pix - first : chunk;
        for (int64_t p = 0; p < part; p++)
            memcpy(h_stage[s] + p * row_bytes, (const char *)stack + pix[first + p] * row_bytes,
                   (size_t)row_bytes);
        char *d_planes[MAX_PLANES];
        char *d = d_out[s] + 8;
        for (int i = 0; i < n_planes; i++) {
            d_planes[i] = d;
            d += chunk * planes[i].bytes;
        }
        CUCHECK(cudaMemsetAsync(d_out[s], 0, 8, stream[s]));
        CUCHECK(cudaMemcpyAsync(d_stage[s], h_stage[s], (size_t)(part * row_bytes),
                                cudaMemcpyHostToDevice, stream[s]));
        dim3 tgrid((unsigned)((n_bins + 31) / 32), (unsigned)((part + 31) / 32));
        transpose_kernel<<<tgrid, dim3(32, 8), 0, stream[s]>>>(d_stage[s], dtype, n_bins, part,
                                                              chunk, d_scratch[s]);
        launch(ctx, stream[s], part, chunk, d_scratch[s], d_planes, (int *)d_out[s]);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaMemcpyAsync(h_out[s], d_out[s], (size_t)(8 + chunk * out_bytes),
                                cudaMemcpyDeviceToHost, stream[s]));
        first_of[s] = first;
        part_of[s] = part;
        first += part;
    }
done:
    for (int s = 0; s < 2; s++) {
        if (stream[s] != NULL) {
            cudaStreamSynchronize(stream[s]);
            cudaStreamDestroy(stream[s]);
        }
        cudaFreeHost(h_stage[s]);
        cudaFreeHost(h_out[s]);
        cudaFree(d_stage[s]);
        cudaFree(d_out[s]);
        cudaFree(d_scratch[s]);
    }
    return rc;
}

/* copies a small per-call table to the device */
static int upload(void **dev, const void *host, size_t bytes)
{
    if (cudaMalloc(dev, bytes) != cudaSuccess)
        return -4;
    return cudaMemcpy(*dev, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -4;
}

typedef struct {
    int64_t n_bins, n_idx, n_exp, has_tvb, n_sub;
    double n_sync;
    const int64_t *idx;
    const double *a, *tvb, *solvers, *gram;
} nnls_ctx;

static void nnls_launch(void *c, cudaStream_t s, int64_t part, int64_t chunk,
                        double *d_scratch, char **d_planes, int *d_fail)
{
    nnls_ctx *g = (nnls_ctx *)c;
    nnls_kernel<<<(unsigned)((part + BLOCK - 1) / BLOCK), BLOCK, 0, s>>>(
        g->n_bins, part, chunk, g->idx, g->n_idx, g->a, g->n_exp, g->tvb, g->has_tvb,
        g->solvers, g->n_sub, g->gram, g->n_sync, d_scratch, (double *)d_planes[0],
        (double *)d_planes[1], (double *)d_planes[2], (double *)d_planes[3],
        (uint8_t *)d_planes[4], d_fail);
}

/* flimkit_c_fixed_tau_nnls on the GPU, same arguments plus budget_bytes for the
 * device memory one block of pixels may use (run_blocks has the data path).
 * Returns 0, -1 bad arguments, -3 n_sync <= a pixel's photons, -4 any CUDA failure. */
extern "C" EXPORT int flimkit_cu_fixed_tau_nnls(
    const void *stack, int64_t dtype, int64_t n_bins,
    const int64_t *pix, int64_t n_pix,
    const int64_t *idx, int64_t n_idx,
    const double *a, int64_t n_exp,
    const double *tvb, int64_t has_tvb,
    const double *solvers, int64_t n_sub, const double *gram,
    double n_sync,
    double *coeffs, double *bg,
    double *numerator, double *expected, uint8_t *valid,
    int64_t budget_bytes)
{
    has_tvb = has_tvb == 1 ? 1 : 0;
    int64_t n_cols = n_exp + 2 * has_tvb;
    if (dtype_ok(dtype) == 0 || n_exp < 1 || n_cols > MAX_COLS || n_sub != (1 << n_cols) - 1
            || n_idx < 1 || n_idx > n_bins)
        return -1;
    if (n_pix < 1)
        return 0;
    int rc = 0;
    int64_t n_tvb = has_tvb == 1 ? n_idx : 1;
    void *d_idx = NULL, *d_a = NULL, *d_tvb = NULL, *d_solvers = NULL, *d_gram = NULL;
    nnls_ctx g;
    plane_t planes[5] = {{(char *)coeffs, n_cols * 8}, {(char *)bg, 8}, {(char *)numerator, 8},
                         {(char *)expected, 8}, {(char *)valid, 1}};
    if ((rc = upload(&d_idx, idx, (size_t)n_idx * sizeof(int64_t))) != 0) goto done;
    if ((rc = upload(&d_a, a, (size_t)(n_idx * n_exp) * sizeof(double))) != 0) goto done;
    if ((rc = upload(&d_tvb, tvb, (size_t)n_tvb * sizeof(double))) != 0) goto done;
    if ((rc = upload(&d_solvers, solvers, (size_t)(n_sub * n_cols * n_idx) * sizeof(double))) != 0) goto done;
    if ((rc = upload(&d_gram, gram, (size_t)(n_cols * n_cols) * sizeof(double))) != 0) goto done;
    g.n_bins = n_bins;
    g.n_idx = n_idx;
    g.n_exp = n_exp;
    g.has_tvb = has_tvb;
    g.n_sub = n_sub;
    g.n_sync = n_sync;
    g.idx = (const int64_t *)d_idx;
    g.a = (const double *)d_a;
    g.tvb = (const double *)d_tvb;
    g.solvers = (const double *)d_solvers;
    g.gram = (const double *)d_gram;
    rc = run_blocks(stack, dtype, n_bins, pix, n_pix, budget_bytes, 3 * n_bins, planes, 5,
                    nnls_launch, &g);
done:
    cudaFree(d_idx);
    cudaFree(d_a);
    cudaFree(d_tvb);
    cudaFree(d_solvers);
    cudaFree(d_gram);
    return rc;
}


/* ---- screened scan: the grid scans' products in float32, candidates for C ----
 *
 * S = work32 @ w32^T, each 32-term slice summed in float32 and the slices in
 * double, so |S - y.w| <= (SC_TK + 4) u |y| |w| with u = 2^-24 (the inputs'
 * rounding, the slice, the final float). A row can be the full scan's choice
 * only if its upper bound on pos(bd)^2 / bb reaches the best lower bound; those
 * rows go back, ascending, and C scores them exactly (flimkit_c_grid_rescore). */

#define SC_TM 64
#define SC_TN 64
#define SC_TK 32

__global__ static void screen_gemm(const float *A, const float *B, int64_t n, int64_t G,
                                   int64_t K, float *S)
{
    __shared__ float As[SC_TK][SC_TM + 1];
    __shared__ float Bs[SC_TK][SC_TN + 1];
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    int64_t p0 = (int64_t)blockIdx.y * SC_TM, g0 = (int64_t)blockIdx.x * SC_TN;
    double acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0;
    for (int64_t k0 = 0; k0 < K; k0 += SC_TK) {
        for (int e = threadIdx.x; e < SC_TM * SC_TK; e += blockDim.x) {
            int i = e / SC_TK, k = e % SC_TK;
            int64_t p = p0 + i, kk = k0 + k, g = g0 + i;
            As[k][i] = (p < n && kk < K) ? A[p * K + kk] : 0.0f;
            Bs[k][i] = (g < G && kk < K) ? B[g * K + kk] : 0.0f;
        }
        __syncthreads();
        float part[4][4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                part[i][j] = 0.0f;
        for (int k = 0; k < SC_TK; k++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) {
                a[i] = As[k][ty * 4 + i];
                b[i] = Bs[k][tx * 4 + i];
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    part[i][j] = fmaf(a[i], b[j], part[i][j]);
        }
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                acc[i][j] += (double)part[i][j];
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            int64_t p = p0 + ty * 4 + i, g = g0 + tx * 4 + j;
            if (p < n && g < G)
                S[p * G + g] = (float)acc[i][j];
        }
}

/* one warp per pixel; dsq < 0 marks a pixel C refused, which gets no candidates */
__global__ static void screen_select(const float *S, int64_t n, int64_t G, const double *wnorm,
                                     const double *bb, const double *dsq, double eps_rel,
                                     int64_t max_cand, int32_t *count, int32_t *cand)
{
    int64_t p = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (p >= n)
        return;
    double d = dsq[p];
    if (d < 0.0) {
        if (lane == 0)
            count[p] = 0;
        return;
    }
    double sq = sqrt(d), best_lo = 0.0;
    const float *row = S + p * G;
    for (int64_t g = lane; g < G; g += 32) {
        double lo = (double)row[g] - eps_rel * wnorm[g] * sq;
        lo = lo > 0.0 ? lo * lo / bb[g] : 0.0;
        best_lo = lo > best_lo ? lo : best_lo;
    }
    for (int off = 16; off > 0; off /= 2) {
        double o = __shfl_xor_sync(0xffffffffu, best_lo, off);
        best_lo = o > best_lo ? o : best_lo;
    }
    /* a little below, for the rounding of C's own float64 costs */
    double cut = best_lo - (1e-12 * best_lo + 1e-15 * d);
    int64_t c = 0;
    for (int64_t base = 0; base < G; base += 32) {
        int64_t g = base + lane;
        int keep = 0;
        if (g < G) {
            double hi = (double)row[g] + eps_rel * wnorm[g] * sq;
            hi = hi > 0.0 ? hi * hi / bb[g] : 0.0;
            keep = hi >= cut ? 1 : 0;
        }
        unsigned m = __ballot_sync(0xffffffffu, keep);
        if (keep == 1) {
            int64_t at = c + __popc(m & ((1u << lane) - 1u));
            if (at < max_cand)
                cand[p * max_cand + at] = (int32_t)g;
        }
        c += __popc(m);
    }
    if (lane == 0)
        count[p] = (int32_t)(c < 2147483647 ? c : 2147483647);
}

/* work32 (n x n_idx) from flimkit_c_grid_prep32 against w32 (n_grid x n_idx), the
 * scanned basis; wnorm its float64 row norms, bb the scan's. count[p] is the number
 * of candidates, cand[p * max_cand ...] the first max_cand of them, ascending.
 * Runs on GPU device, for the calling thread. Returns 0, -1 bad arguments, -4 any
 * CUDA failure. */
extern "C" EXPORT int flimkit_cu_grid_screen(const float *work32, int64_t n, int64_t n_idx,
                                             const float *w32, int64_t n_grid,
                                             const double *wnorm, const double *bb,
                                             const double *dsq, double eps_rel,
                                             int64_t max_cand, int32_t *count, int32_t *cand,
                                             int64_t device)
{
    if (n_idx < 1 || n_grid < 1 || n_grid > 2147483647 || max_cand < 1 || n < 0 || device < 0)
        return -1;
    if (n == 0)
        return 0;
    if (cudaSetDevice((int)device) != cudaSuccess)
        return -4;
    int rc = 0;
    void *d_a = NULL, *d_b = NULL, *d_s = NULL, *d_wn = NULL, *d_bb = NULL, *d_dsq = NULL;
    void *d_count = NULL, *d_cand = NULL;
    if ((rc = upload(&d_a, work32, (size_t)(n * n_idx) * sizeof(float))) != 0) goto done;
    if ((rc = upload(&d_b, w32, (size_t)(n_grid * n_idx) * sizeof(float))) != 0) goto done;
    if ((rc = upload(&d_wn, wnorm, (size_t)n_grid * sizeof(double))) != 0) goto done;
    if ((rc = upload(&d_bb, bb, (size_t)n_grid * sizeof(double))) != 0) goto done;
    if ((rc = upload(&d_dsq, dsq, (size_t)n * sizeof(double))) != 0) goto done;
    if (cudaMalloc(&d_s, (size_t)(n * n_grid) * sizeof(float)) != cudaSuccess
            || cudaMalloc(&d_count, (size_t)n * sizeof(int32_t)) != cudaSuccess
            || cudaMalloc(&d_cand, (size_t)(n * max_cand) * sizeof(int32_t)) != cudaSuccess) {
        rc = -4;
        goto done;
    }
    {
        dim3 grid((unsigned)((n_grid + SC_TN - 1) / SC_TN), (unsigned)((n + SC_TM - 1) / SC_TM));
        screen_gemm<<<grid, 256>>>((const float *)d_a, (const float *)d_b, n, n_grid, n_idx,
                                   (float *)d_s);
        screen_select<<<(unsigned)((n * 32 + 255) / 256), 256>>>(
            (const float *)d_s, n, n_grid, (const double *)d_wn, (const double *)d_bb,
            (const double *)d_dsq, eps_rel, max_cand, (int32_t *)d_count, (int32_t *)d_cand);
    }
    if (cudaGetLastError() != cudaSuccess
            || cudaMemcpy(count, d_count, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess
            || cudaMemcpy(cand, d_cand, (size_t)(n * max_cand) * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        rc = -4;
done:
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_s);
    cudaFree(d_wn);
    cudaFree(d_bb);
    cudaFree(d_dsq);
    cudaFree(d_count);
    cudaFree(d_cand);
    return rc;
}
