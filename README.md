# flimkit-accelerator-plugin

A [FLIMKit](https://github.com/FLIMKit/FLIMKit) fit backend written in C and loaded with `ctypes`, registered through the `@fit_backend` add-on hook. A CUDA build of the kernels is used as well when `build.py` found nvcc and a card is present.

Timings below come from two machines: a Mac with an Apple M4 ("the Mac"), and a Linux machine with an NVIDIA GPU ("the Linux machine"), with CUDA 12.1 when the timings were taken.

It runs FLIMKit's fixed-lifetime `nnls` fit exactly, for one to three components, with or without a fit window, a time-varying background and Coates pile-up correction. For each pixel it estimates the background, corrects for pile-up, projects onto every subset of the basis columns and keeps the best non-negative one, which is FLIMKit's own `pick_nnls` and gives the true NNLS solution. All of that runs in C, reading the image in place in its own dtype (uint16, uint32, float32 or float64), so the image is never copied in Python. The maps match FLIMKit's CPU path (scipy `nnls` per pixel) to 10⁻⁹ relative or less: on the pigskin image (1024×1024 pixels, 1024 bins) to 2×10⁻¹⁴ ns in the mean lifetimes, on 54 tiles sampled from seven PicoQuant collections to 8×10⁻¹⁰, and on 400 low-count datasets to 4×10⁻¹¹. On the pigskin image a fit took 2.0–3.2 s on the Mac against 47–72 s on FLIMKit's CPU path and 13–25 s with MLX, and 0.37–1.0 s on the Linux machine against 44–64 s on the CPU and 2.3–28 s with torch on its GPU. `kernels.cu` has the same fit for an NVIDIA card, sharing the per-pixel code in `nnls_core.h`; on the Linux machine it took 0.76 s against 0.32 s for C with the background median, and 1.27 s against 2.0 s with a time-varying background. Which one runs is a setting, Auto by default (see [Choosing CPU or GPU](#choosing-cpu-or-gpu)).

It also runs FLIMKit's one-component per-pixel fit, which FLIMKit does as a scan over 1,600 lifetimes: for each pixel the background, pile-up correction, fit window and time-varying background as above, then the lifetime whose basis row fits best, its amplitude, and χ². The 1,600 dot products per pixel go through an SVD of the basis rows kept to rounding (28 to 31 components on real data), so each pixel does about a twentieth of the work against tables that stay in cache, with the same result: on the pigskin image the chosen lifetime matched FLIMKit's CPU scan on all 946,064 fitted pixels, and on 54 sampled PicoQuant tiles on every pixel, with the other maps within 4×10⁻¹³ relative. On the pigskin image it took 4.1–4.9 s on the Mac against 42–53 s for FLIMKit's CPU and 10–22 s for MLX, and 2.4–2.7 s on the Linux machine against 62–87 s for the CPU and 6.6–21 s for torch on its GPU, where Auto chose C over CUDA (see [The CUDA screen](#the-cuda-screen)). MLX and torch work in float32 and chose a different lifetime from the CPU on about 92,000 of those pixels.

The one-component distribution scan (`batch_dist_scan_unimodal`) is the same scan over (centre, width) pairs, Gaussian or Lorentzian, without pile-up correction. FLIMKit builds that basis in float32, whose rounding is full rank in float64, so it is scanned directly rather than through the SVD: 32 pixels against each basis row at a time, with eight partial sums. On 65,134 pigskin pixels it took 3.1 s on the Mac against 46.4 s for FLIMKit's CPU and 3.0 s for MLX, and chose the CPU's centre and width on every pixel, as it did on all 108 runs of the low-count distribution set (27,648 pixels). FLIMKit keeps images over 1 GB on the CPU for this scan unless the backend says it splits the work into blocks, which this one does (`dist_scan_blocked`). On an NVIDIA card it is screened in float32 and scored exactly in C, with the same maps as the C scan and 3 to 6 times faster on the Linux machine (see [The CUDA screen](#the-cuda-screen)).

The distribution fit with two or three components (`batch_dist_fit`) is FLIMKit's per-pixel SciPy `least_squares`, one call per pixel, in C. Each pixel's background is estimated as FLIMKit estimates it, the model is FLIMKit's `dist_reconvolution_model` (200 quadrature lifetimes per component, each convolved with the IRF in a single pass by the recurrence for a circularly convolved exponential), and the fit is a bounded Levenberg-Marquardt on the same Poisson deviance, from the same start and within the same bounds. The model agrees with FLIMKit's to 10⁻¹⁰. As with any two local fits, the add-on and SciPy can stop at different points where the cost is flat, so they are compared by the deviance they reach: on synthetic images, two separate components reach SciPy's deviance to 3×10⁻⁸ and its mean lifetimes to 10⁻⁴, and with three components or an absent one the add-on is lower on most pixels and at most 0.06 above on the rest, a small fraction of the change of 1 that marks one standard error. On six images of the low-count distribution set (two Gaussian components, 16×16 pixels, 2000 bins, a 50 ns pulse period, 10⁴ and 10⁵ photons per pixel) the median centres matched SciPy's to 0.002 ns and the truth to within 0.06 ns, the deviance was at most 0.14 above SciPy's on 2 of 1,536 pixels, and a fit took 0.65–2.0 s on the Mac against 18–24 s for SciPy. At 128 bins two components took 0.55 ms a pixel against 28 ms, and three took 4.2 ms against 700 ms. It needs FLIMKit's `batch_dist_fit` hook and has no CUDA version yet.

The summed fit's differential evolution (`summed_de_cost`) scores each generation's whole population in one call. FLIMKit's DE calls its cost once per candidate, about 29,000 times in a three-exponential fit, and that is nearly all of a summed fit's time: the LM polish after it takes about a hundredth of a second. The C cost is FLIMKit's reconvolution model and its Poisson deviance or χ², with the IRF tail, shift and Gaussian broadening, a free or fixed background, a time-varying background, pile-up in the model and the pulse period, and it agrees with FLIMKit's cost to 10⁻¹⁰. SciPy's DE follows the same path when handed the population at once (`vectorized=True`) as it does one candidate at a time, so the two fits differ only where rounding changes a comparison between two candidates. On the 30 files of the synthetic validation set (one to three exponentials, 2000 bins, 10⁶ photons) every lifetime was the same to four decimals, the largest difference 9×10⁻⁶ ns, and the summed fits took 2.7 s against 56.3 s: 0.03 s against 1.5 s for one exponential and 0.15 s against 2.1 s for three. The bootstrap refits each go the same way. It needs FLIMKit's `summed_de_cost` hook; the tail-only and distribution summed fits are left to FLIMKit.

It also runs FLIMKit's Poisson fixed-lifetime fit, FLIMKit's default estimator: amplitudes and a constant offset by maximum likelihood, EM over the non-zero bins, one pixel per loop iteration. FLIMKit asks the backend first and uses its own numba fit when the backend declines, which it does for more than three components. On a tissue tile (201,913 pixels, 528 bins, three components) the C kernel took 0.70 s on the Mac against 1.37 s for FLIMKit's numba fit, and the maps agree to 10⁻¹¹ relative. `kernels.cu` has the same kernel for an NVIDIA card. On the Linux machine it builds without warnings and agrees with the C kernel to 10⁻¹⁵ of the photon count, but it is slower: 1.21 s against 0.30 s for 200,000 pixels at 13 photons each, and 0.99 s against 0.14 s for 100,000 pixels at 300 photons each (synthetic data, three components, 528 bins).

The threads are pthreads, or `CreateThread` on Windows, and not OpenMP. PyTorch carries its own OpenMP runtime, and a second one in the same process aborts it: an OpenMP build of this kernel stopped with `OMP: Error #15` whichever order the two were loaded in, on macOS with Homebrew's libomp. That is an abort, not an exception, so nothing can catch it and FLIMKit closes with it. Dropping OpenMP costs about 8 per cent on this kernel, 33.8 ms against 31.3 ms for 262,144 pixels at 256 bins on the Mac, and the fitted amplitudes are bit-identical. One thread takes 162.1 ms on the same data.

Requires a FLIMKit with the `@fit_backend` hook.

## What is in it

| File | What it does |
|---|---|
| `flimkit_accelerator_plugin/kernels.c` | The C kernels: exact `nnls` and Poisson fixed lifetime, the one-component lifetime and distribution scans, the two- and three-component distribution fit, free lifetime, and the summed fit's DE cost |
| `flimkit_accelerator_plugin/nnls_core.h` | The per-pixel `nnls` code (background, pile-up, subset projection, χ²) shared by the C and CUDA kernels |
| `flimkit_accelerator_plugin/dist_core.h` | The per-pixel distribution model and fit for two and three components |
| `flimkit_accelerator_plugin/grid_core.h` | The per-pixel one-component scan |
| `flimkit_accelerator_plugin/kernels.cu` | The CUDA build of the free-lifetime, Poisson and `nnls` kernels, and the float32 screen of the one-component scans |
| `flimkit_accelerator_plugin/__init__.py` | Finds the shared libraries next to itself, declares their argument types, and wraps them as a backend that fills FLIMKit's maps |
| `build.py` | Compiles the libraries for this machine and, with `--install`, copies the plugin folder into `~/.flimkit/plugins/` |

## Installing

```bash
git clone https://github.com/FLIMKit/flimkit-accelerator-plugin
cd flimkit-accelerator-plugin
python build.py --install
```

`build.py` takes these options:

```bash
python build.py              # build into flimkit_accelerator_plugin/
python build.py --install    # build, then copy the folder into ~/.flimkit/plugins
python build.py --plugin-dir DIR   # build, then copy the folder into DIR instead
python build.py --no-cuda    # skip the CUDA kernel even when nvcc is present
```

That needs a C compiler:

- **Linux:** gcc or clang.
- **macOS:** the Xcode command line tools.
- **Windows:** `pip install ziglang`, which carries its own C compiler and Windows C runtime, so Visual Studio is not needed. MSVC works too. Zig's first Windows build takes a few minutes while it builds that runtime, and seconds after. The CUDA kernel is different: nvcc on Windows only compiles through MSVC, so building it needs Visual Studio Build Tools with "Desktop development with C++", in a version your CUDA supports. `build.py` finds Visual Studio itself when `cl` is not on PATH. Without it, take the prebuilt CUDA library from the release.
- **CUDA, optional:** nvcc from the CUDA toolkit (see [CUDA requirements](#cuda-requirements)). `build.py` looks for it on PATH, then in `CUDA_PATH`, `CUDA_HOME`, `/usr/local/cuda` and `/opt/cuda`, builds the GPU kernel when it finds it and skips it otherwise. `--no-cuda` skips it anyway. It compiles for the compute capabilities `nvidia-smi` reports for every card in the machine, or for the list in `CUDA_ARCHS` (`8.6,7.5`); without either it uses nvcc's default.

The threads are pthreads, so there is no OpenMP flag and no Python headers are needed. `FLIMKIT_C_THREADS` caps the pool at run time.

Alternatively, `.github/workflows/build.yml` builds the libraries for Linux x86_64 and aarch64, Windows x86_64 and arm64, and one universal2 for macOS, and attaches a folder per platform to the release. Unzip the one for your machine into `~/.flimkit/plugins/` and nothing needs building. The CUDA library is built there too, with CUDA 12, for Pascal through Hopper with a PTX fallback for newer cards, so a card needs only its driver and no toolkit.

Then tick "Load from ~/.flimkit/plugins" in `File > Preferences > Plugins` and restart. The Progress log says `using add-on fit backend 'accelerator'` on the first fit.

It has to be installed as a folder, not as a wheel. Python cannot load compiled libraries from inside a zip ([zipimport](https://docs.python.org/3/library/zipimport.html)), and FLIMKit loads a folder from disk, so `ctypes` can open the library beside `__init__.py`. That also works in the compiled app, which has no `pip`.

### CUDA requirements

| | Built with `build.py` | Release download |
|---|---|---|
| CUDA toolkit | 12.0 or newer; tested with 12.1 and 13.1 | not needed |
| NVIDIA driver | one that supports the toolkit used | 525.60 or newer on Linux, 527.41 or newer on Windows (CUDA 12) |
| Compute capability | 5.0 or newer with CUDA 12, 7.5 or newer with CUDA 13 | 6.0 or newer: 6.0 to 9.0 compiled, newer cards through PTX |

The kernels use no CUDA feature that sets a higher floor, so the limit is the toolkit's. They have been run on cards of compute capability 7.5 and 8.6. `nvidia-smi --query-gpu=name,compute_cap --format=csv` shows a card's compute capability. `build.py` reads the nvcc version, names any card in the machine that the toolkit cannot build for and leaves it on the C kernel, and skips the CUDA build when no card qualifies. A card left out by CUDA 13 can be built for with CUDA 12.

## What it covers

**One component.** FLIMKit's lifetime scan (`batch_grid_scan_1exp`), with or without a fit window, a time-varying background and pile-up correction, and its distribution scan (`batch_dist_scan_unimodal`), with or without a fit window and a time-varying background. FLIMKit itself keeps a windowed fit with a time-varying background, and an incomplete decay with a fixed background, on its CPU path.

**Fixed lifetime.** The `nnls` estimator up to three components, with or without a fit window, a time-varying background and pile-up correction, and the Poisson estimator up to three components. The Poisson estimator with a time-varying background or pile-up correction, more than three components and anything else returns `None`, which hands the fit back to FLIMKit: to the GPU backend this one displaced, or to the CPU.

**Free lifetime**, up to six exponentials, with or without a fit window, pile-up correction of the data, a time-varying background and pile-up folded into the model. It takes FLIMKit's incomplete-decay term, a laser pulse period that adds the decay left over from earlier pulses, and advertises that with `free_tau_rep_period`, so FLIMKit only sends a period to a build that models it. The pixels are read from the image in place, and pile-up correction and the background estimate run in C. For up to three exponentials without a time-varying background or pile-up in the model it is the same projected Levenberg-Marquardt as FLIMKit's numba kernel, step for step, and matches it to 10⁻⁹. Both step along the exact slope of the Poisson deviance, which FLIMKit's numba, CUDA and torch fits did not do before `fitter_version` 29 where the model is below one count or the data at or below zero, so at low counts they stopped above the minimum (by up to 4.7 at 100 photons a pixel). The other cases run in FLIMKit's SciPy loop otherwise. With pile-up in the model the fit takes bound-aware steps, and in all three cases a fit that ends with a component dropped (an amplitude or the TVB scale at 0, or two lifetimes merged) is restarted with that component back at its starting value, keeping the better of the two. Against SciPy on 288 pixels a case, at 9,000 pulses a pixel against 7,900 photons, and with a window, a period, a TVB and pile-up in the model together, no pixel ends more than 0.05 above SciPy's deviance, and with four or five exponentials most end below it. At 128 bins it is 160 times faster with a time-varying background, 164 times with pile-up in the model and 4,400 times with four exponentials. The CUDA build takes the cases the numba kernel covers and leaves the others to C.

**Distribution, two and three components** (`batch_dist_fit`), Gaussian or Lorentzian, with or without a fit window and a pulse period. FLIMKit's CPU path for these fits has no time-varying background.

**Summed fit, differential evolution** (`summed_de_cost`), one to six exponentials, Poisson or χ², with any of FLIMKit's reconvolution options. The tail-only and distribution summed fits, `lm_multistart`, and the LM polish stay in FLIMKit.

Fits of more than three distribution components are left to FLIMKit.

| Fit | Where it runs | µs/px, 16,384 px at 256 bins, the Mac |
|---|---|---|
| Free lifetime, this add-on | C, all cores | 5.7 |
| Free lifetime, FLIMKit | numba | 19.2 |
| Free lifetime, CUDA build | slower than C on the Linux machine, see below | |

More kernels are added the same way: write the C, add a method on `CKernels` with the signature in `flimkit/GPU/_base.py`, and decline the cases not covered.

To compare it against the built-in backends without uninstalling it, set `FLIMKIT_FIT_BACKEND` to `cuda`, `mlx`, `cpu` or `accelerator`.

The add-on's version is `__version__` in `__init__.py`, and it shows in the Progress log when the backend is picked, so a user can say which build they have without unzipping anything. Separately, `__init__.py` checks the library's ABI version and refuses one built by an older copy of `build.py`, so rerun `python build.py --install` after pulling. The ABI is 13 as of the CUDA screen of the one-component scans, so a build from before it is refused and FLIMKit fits on its own.

Threads take 256-pixel chunks from a shared counter rather than one block each, because slow pixels cluster in real images.

## Choosing CPU or GPU

With FLIMKit after 0.15.1 the add-on adds **Accelerator add-on fits on** under Plugin settings in `File > Preferences... > Plugins`:

| Choice | What it does |
|---|---|
| Auto (the default) | On the first fit of each kind and shape in a session, fits a sample of the pixels (up to 131,072 for `nnls`, 65,536 for the lifetime scan and Poisson, 4,096 for free lifetime) on both kernels and uses the faster for the rest of the session. A batch of fewer than an eighth of that sample, such as a nearly empty tile, fits on C and leaves the choice to a later, larger batch. The choice and both times are printed in the log. |
| CPU (C kernels) | Never uses the GPU. |
| GPU (CUDA kernels) | Uses CUDA wherever there is a CUDA kernel, falling back to C if it fails. |

Without a CUDA build all three fit on C. `FLIMKIT_ACCEL_DEVICE=auto|cpu|gpu` overrides the setting, for scripts and for older FLIMKit versions, which have no plugin settings and otherwise get Auto. On the Linux machine, Auto picked C for `nnls` and Poisson on the pigskin image. Forcing the GPU there made the three-component Poisson fit take 38.6 s instead of 21.1 s. With fewer CPU threads the GPU is faster more often: with the C kernel held to 8 threads, the two-component `nnls` fit took 0.81 s on C and 0.64 s on CUDA.

## The CUDA screen

The one-component scans compare each pixel with every row of a basis, 1,500 to 1,600 dot products of up to a few thousand bins. In double precision the GPUs in the Linux machine (an RTX A5000 and a TITAN RTX, whose float64 rate is 1/32 to 1/64 of their float32 rate) are no faster than its 24-core CPU: a 262,144-pixel scan against 1,500 rows of 1,024 bins took 2.0 s as a float64 matrix product on one card and 2.3 s in C. In float32 the same product took 0.1 s.

So the GPU screens and C decides. C prepares each pixel as the full scan does (background, pile-up correction, window, TVB projection) and hands the GPU its vector in float32. The GPU forms every product in float32, summing 32 terms at a time and those sums in double, which keeps each product within 36 float32 roundings of |y| |w|, and keeps every row whose largest possible score reaches the smallest possible score of the best row, with a margin of two. C then scores those rows, in ascending order, with the same compiled function the full scan uses, and finishes the pixel as the full scan does. The result is the full scan's whenever the kept rows include its choice, which the bound guarantees; a pixel with more than 64 kept rows is scanned in full in C. On decays of 100 to 100,000 photons the median pixel kept 1 to 14 of 1,500 rows and none kept more than 30.

On the Linux machine, synthetic one-component images with 1,024 bins:

| Scan, 262,144 pixels | C, 48 threads | Screened on one GPU | Maps |
|---|---|---|---|
| Distribution, 1,500 (centre, width) pairs | 5.4–5.5 s | 0.93 s | identical |
| Lifetime, 1,600 lifetimes | 0.54–0.60 s | 0.69 s | identical |

The lifetime scan stays faster in C, because the SVD cuts its work about fiftyfold, and Auto chooses C for it and the GPU for the distribution scan. The screen replaced an earlier double-precision CUDA kernel for the lifetime scan, which took 0.70 s on the same image.

Of a screened distribution scan of those 262,144 pixels, C's preparation took 0.043 s, the GPU 0.345 s with the transfers, and C's scoring 0.066 s, with a median of 12 rows kept per pixel and at most 48. The blocks of pixels are dealt out to every card in the machine, one host thread per card, which brought the whole distribution fit (FLIMKit's basis and maps included) from 0.92 s on one card to 0.77 s on two and 0.73 s on three. `CUDA_VISIBLE_DEVICES` limits the cards used.

## The CUDA free-lifetime kernel

The free-lifetime fit in `kernels.cu` runs one thread per pixel in double precision, with the launch bounded to a few Levenberg-Marquardt steps at a time so no launch outlasts the Windows display watchdog. Finished pixels drop out between launches, and a CUDA failure at any point returns a non-zero code, which falls back to the C kernel.

It gives the same answer as the C kernel within floating point. Measured on the Linux machine, same synthetic data into both, 65,536 pixels per case:

| Case | Largest τ difference |
|---|---|
| 2-exp, 400 photons/px | 0.010 ps |
| 2-exp, 120 photons/px | 0.0002 ps |
| 3-exp, 4,000 photons/px | 0.740 ps |
| 2-exp, fit window from bin 30 | 2.911 ps |
| 1-exp, 2,000 photons/px | 0.000005 ps |
| 2-exp, 4,096 bins | 0.000000 ps |

The largest difference is one pixel out of 65,536. The median difference is below 10⁻⁶ ps in every case, the reduced cost ratio is exactly 1.0, and the valid flags are identical. Shot noise on a 3 ns lifetime at 4,000 photons is around 60 to 70 ps, so none of this reaches a lifetime map.

The remaining difference comes from nvcc contracting multiply-adds into fma, which the host compiler does differently. Building with `-fmad=false` reduces the largest difference to 0.0014 ps and makes the per-pixel iteration counts match everywhere, including the three-exponential case where they otherwise diverge, at a cost of 4 to 30 per cent. It is not the default, because the difference is far below the photon statistics. It is useful when comparing CPU and GPU maps against each other directly, not for ordinary fitting.

Both kernels ran every case with no failures, and pixels that used all 200 iterations had their state saved and resumed across launches, which the watchdog logic depends on.

On the Linux machine it was slower than the C kernel in every case:

| Pixels, 256 bins, 2-exp | C, 48 threads | CUDA, one GPU |
|---|---|---|
| 4,096 | 6.21 µs/px | 69.44 µs/px |
| 65,536 | 2.81 µs/px | 9.99 µs/px |
| 262,144 | 2.67 µs/px | 5.11 µs/px |

Two factors account for this. The fit is float64, and that GPU runs double precision at a small fraction of its single-precision rate. And the C kernel had 48 threads. The ratio falls from 11 to 1.9 as the batch grows, as the fixed cost per launch is spread over more pixels.

With fewer CPU threads the balance shifts towards the GPU, as the `nnls` figures above show, but the free-lifetime fit has not been timed that way. `--no-cuda`, or deleting the CUDA library, leaves the C kernel in use.

## Licence

MIT, same as FLIMKit.
