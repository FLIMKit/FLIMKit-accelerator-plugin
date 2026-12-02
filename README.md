# flimkit-accelerator-plugin

A [FLIMKit](https://github.com/FLIMKit/FLIMKit) fit backend written in C and loaded with `ctypes`, registered through the `@fit_backend` add-on hook. There is a CUDA build of the kernels as well, used when `build.py` found nvcc and a card is present.

It runs FLIMKit's fixed-lifetime `nnls` fit exactly, for one to three components, with or without a fit window, a time-varying background and Coates pile-up correction. For each pixel it estimates the background, corrects for pile-up, projects onto every subset of the basis columns and keeps the best non-negative one, which is FLIMKit's own `pick_nnls` and gives the true NNLS solution. All of that runs in C, reading the image in place in its own dtype (uint16, uint32, float32 or float64), so the image is never copied in Python. The maps match FLIMKit's CPU path (scipy `nnls` per pixel) to 1e-9 relative or better: on the pigskin image (1024×1024 pixels, 1024 bins) to 2e-14 ns in the mean lifetimes, on 54 tiles sampled from seven PicoQuant collections to 8e-10, and on 400 low-count datasets to 4e-11. On the pigskin image a fit took 2.0–3.2 s on a 10-core Mac against 47–72 s on FLIMKit's CPU path and 13–25 s with MLX, and 0.37–1.0 s on 48 threads of a Threadripper PRO 7965WX against 44–64 s on the CPU and 2.3–28 s with torch on an RTX A5000. `kernels.cu` has the same fit for an NVIDIA card, sharing the per-pixel code in `nnls_core.h`; on that machine it took 0.76 s against 0.32 s for C with the background median, and 1.27 s against 2.0 s with a time-varying background. Which one runs is a setting, Auto by default (see [Choosing CPU or GPU](#choosing-cpu-or-gpu)).

It also runs FLIMKit's one-component per-pixel fit, which FLIMKit does as a scan over 1,600 lifetimes: for each pixel the background, pile-up correction, fit window and time-varying background as above, then the lifetime whose basis row fits best, its amplitude, and χ². The 1,600 dot products per pixel go through an SVD of the basis rows kept to rounding (28 to 31 components on real data), so each pixel does about a twentieth of the work against tables that stay in cache, and the result is the same: on the pigskin image the chosen lifetime matched FLIMKit's CPU scan on all 946,064 fitted pixels, and on 54 sampled PicoQuant tiles on every pixel, with the other maps within 4e-13 relative. On the pigskin image it took 4.1–4.9 s on the Mac against 42–53 s for FLIMKit's CPU and 10–22 s for MLX, and 2.4–2.7 s on the Threadripper against 62–87 s for the CPU and 6.6–21 s for torch on the A5000, where CUDA took 2.5–3.2 s and Auto chose C. MLX and torch work in float32 and chose a different lifetime from the CPU on about 92,000 of those pixels.

The one-component distribution scan (`batch_dist_scan_unimodal`) is the same scan over (centre, width) pairs, Gaussian or Lorentzian, without pile-up correction. FLIMKit builds that basis in float32, whose rounding is full rank in float64, so it is scanned directly rather than through the SVD: 32 pixels against each basis row at a time, with eight partial sums. On 65,134 pigskin pixels it took 3.1 s on the Mac against 46.4 s for FLIMKit's CPU and 3.0 s for MLX, and chose the CPU's centre and width on every pixel, as it did on all 108 runs of the low-count distribution set (27,648 pixels). FLIMKit keeps images over 1 GB on the CPU for this scan unless the backend says it splits the work into blocks, which this one does (`dist_scan_blocked`). The direct scan has no CUDA version yet.

It also runs FLIMKit's Poisson fixed-lifetime fit, which is FLIMKit's default estimator now: amplitudes and a constant offset by maximum likelihood, EM over the non-zero bins, one pixel per loop iteration. FLIMKit asks the backend first and uses its own numba fit when the backend declines, which it does for more than three components. On a tissue tile (201,913 pixels, 528 bins, three components) on a 10-core Mac the C kernel took 0.70 s against 1.37 s for FLIMKit's numba fit, and the maps agree to 1e-11 relative. `kernels.cu` has the same kernel for an NVIDIA card. On an RTX A5000 with CUDA 12.1 it builds without warnings and agrees with the C kernel to 1e-15 of the photon count, but it is slower: 1.21 s against 0.30 s for 200,000 pixels at 13 photons each, and 0.99 s against 0.14 s for 100,000 pixels at 300 photons each (synthetic data, three components, 528 bins). The C figures are on 48 threads of a Threadripper PRO 7965WX. 

The threads are pthreads, or `CreateThread` on Windows, and not OpenMP. PyTorch carries its own OpenMP runtime, and a second one in the same process aborts it: an OpenMP build of this kernel died with `OMP: Error #15` whichever order the two were loaded in, measured on macOS with Homebrew's libomp. That is an abort, not an exception, so nothing can catch it and the FLIMKit window goes with it. Dropping OpenMP costs about 8 per cent on this kernel, 33.8 ms against 31.3 ms for 262,144 pixels at 256 bins on a 10-core M4, and the fitted amplitudes are bit-identical. `FLIMKIT_C_THREADS` caps the pool, and one thread takes 162.1 ms on the same data.

Requires a FLIMKit with the `@fit_backend` hook.

## What is in it

| File | What it does |
|---|---|
| `flimkit_accelerator_plugin/kernels.c` | The C kernels: exact `nnls` fixed lifetime, Poisson fixed lifetime and free lifetime |
| `flimkit_accelerator_plugin/nnls_core.h` | The per-pixel `nnls` code (background, pile-up, subset projection, χ²) shared by the C and CUDA kernels |
| `flimkit_accelerator_plugin/grid_core.h` | The per-pixel one-component lifetime scan, shared the same way |
| `flimkit_accelerator_plugin/kernels.cu` | The CUDA build of the free-lifetime, Poisson, `nnls` and one-component scan kernels |
| `flimkit_accelerator_plugin/__init__.py` | Finds the shared library next to itself, declares its argument types, and wraps it as a backend whose `batch_fixed_tau` fills FLIMKit's maps |
| `build.py` | Compiles the library for this machine and, with `--install`, copies the plugin folder into `~/.flimkit/plugins/` |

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

The kernel threads itself with pthreads, so there is nothing to install first and no OpenMP flag. `FLIMKIT_C_THREADS` caps the pool at run time.

That needs a C compiler:

- **Linux:** gcc or clang.
- **macOS:** the Xcode command line tools.
- **Windows:** `pip install ziglang`, which carries its own C compiler and Windows C runtime, so Visual Studio is not needed. MSVC works too if you have it. Zig's first Windows build takes a few minutes while it builds that runtime, and seconds after.
- **CUDA, optional:** nvcc from the CUDA toolkit, 12 or 13. `build.py` looks for it on PATH, then in `CUDA_PATH`, `CUDA_HOME`, `/usr/local/cuda` and `/opt/cuda`, builds the GPU kernel when it finds it and skips it otherwise, so nothing breaks without it. `--no-cuda` skips it anyway. It compiles for the compute capabilities `nvidia-smi` reports, every card in the machine, or for the list in `CUDA_ARCHS` (`8.6,7.5`); without either it falls back to nvcc's default. CUDA 13 dropped cards older than compute capability 7.5. Built with CUDA 13.1 and gcc 15 on Ubuntu 26.04 for an RTX A5000 and a TITAN RTX, all the CUDA tests pass.

No Python headers are needed, and nothing has to be installed for the threads.

Or skip the compiler. `.github/workflows/build.yml` builds the libraries for Linux x86_64 and aarch64, Windows x86_64 and arm64, and one universal2 for macOS, and attaches a drop-in folder per platform to the release. Download the one for your machine, unzip it into `~/.flimkit/plugins/`, and there is nothing to build. The CUDA library is built there too, for Pascal through Hopper with a PTX fallback for anything newer, so a card needs only its driver and no toolkit.

Then tick "Load from ~/.flimkit/plugins" in `File > Preferences > Plugins` and restart. The Progress log says `using add-on fit backend 'accelerator'` on the first fit.

It has to be installed as a folder, not as a wheel. Python cannot load compiled libraries from inside a zip ([zipimport](https://docs.python.org/3/library/zipimport.html)), and FLIMKit loads a folder from disk, so `ctypes` can open the library beside `__init__.py`. That also works in the compiled app, which has no `pip`.

## What it covers

**One component.** FLIMKit's lifetime scan (`batch_grid_scan_1exp`), with or without a fit window, a time-varying background and pile-up correction, and its distribution scan (`batch_dist_scan_unimodal`), with or without a fit window and a time-varying background. FLIMKit itself keeps a windowed fit with a time-varying background, and an incomplete decay with a fixed background, on its CPU path.

**Fixed lifetime.** The `nnls` estimator up to three components, with or without a fit window, a time-varying background and pile-up correction, and the Poisson estimator up to three components. The Poisson estimator with a time-varying background or pile-up correction, more than three components and anything else returns `None`, which hands the fit back to FLIMKit: to the GPU backend this one displaced, or to the CPU.

**Free lifetime**, up to three exponentials, including a fit window and pile-up correction of the data. It takes FLIMKit's incomplete-decay term, a laser pulse period that adds the decay left over from earlier pulses, and advertises that with `free_tau_rep_period`, so FLIMKit only sends a period to a build that models it. It declines a time-varying background, pile-up folded into the model, and more than three components. It is the same projected Levenberg-Marquardt as FLIMKit's numba kernel, step for step, so the two agree: on 16,384 pixels at 256 bins the lifetime, amplitude, fraction and χ² maps match to 1e-14 relative, and kernel against kernel on the same inputs the parameters sit 1.7e-12 apart with identical iteration counts.

Distribution fits with two or more components and the summed DE fit are left to FLIMKit.

| Fit | Where it runs | µs/px, 16,384 px at 256 bins, 10-core M4 |
|---|---|---|
| Free lifetime, this add-on | C, all cores | 5.7 |
| Free lifetime, FLIMKit | numba | 19.2 |
| Free lifetime, CUDA build | see below, slower than C on a 48-core box | |

That is the pattern for adding more kernels: write the C, add a method on `CKernels` with the signature in `flimkit/GPU/_base.py`, and decline the cases you have not covered.

To compare it against the built-in backends without uninstalling it, set `FLIMKIT_FIT_BACKEND` to `cuda`, `mlx`, `cpu` or `accelerator`.

The add-on's version is `__version__` in `__init__.py`, and it shows in the Progress log when the backend is picked, so a user can say which build they have without unzipping anything. Separately, `__init__.py` checks the library's ABI version and refuses one built by an older copy of `build.py`, so rerun `python build.py --install` after pulling. The ABI is 9 as of the direct one-component scan, so a build from before it is refused and FLIMKit fits on its own.

`FLIMKIT_C_THREADS` caps the CPU pool. Threads take 256-pixel chunks from a shared counter rather than one block each, because slow pixels cluster in real images.

## Choosing CPU or GPU

With FLIMKit after 0.15.1 the add-on adds **Accelerator add-on fits on** under Plugin settings in `File > Preferences... > Plugins`:

| Choice | What it does |
|---|---|
| Auto (the default) | On the first fit of each kind and shape in a session, fits a sample of the pixels (up to 131,072 for `nnls`, 65,536 for Poisson, 4,096 for free lifetime) on both kernels and uses the faster for the rest of the session. The choice and both times are printed in the log. |
| CPU (C kernels) | Never uses the GPU. |
| GPU (CUDA kernels) | Uses CUDA wherever there is a CUDA kernel, falling back to C if it fails. |

Without a CUDA build all three fit on C. `FLIMKIT_ACCEL_DEVICE=auto|cpu|gpu` overrides the setting, for scripts and for FLIMKit 0.15.1 and older, which have no plugin settings and otherwise get Auto. On the Threadripper and A5000 below, Auto picked C for `nnls` and Poisson on the pigskin image. Forcing the GPU there made the three-component Poisson fit take 38.6 s instead of 21.1 s. On a machine with fewer cores the GPU wins more often: with the C kernel held to 8 threads, the two-component `nnls` fit took 0.81 s on C and 0.64 s on CUDA.

## The CUDA kernel, and when it is worth building

`kernels.cu` is the free-lifetime kernel for an NVIDIA card, one thread per pixel in double precision, with the launch bounded to a few Levenberg-Marquardt steps at a time so no launch outlasts the Windows display watchdog. Finished pixels drop out between launches, and a CUDA failure at any point returns a non-zero code, which falls back to the C kernel.

It gives the same answer as the C kernel, inside floating point. Measured on an RTX A5000 with CUDA 12.1 against the C kernel on 48 cores, same synthetic data into both, 65,536 pixels per case:

| Case | Worst τ difference |
|---|---|
| 2-exp, 400 photons/px | 0.010 ps |
| 2-exp, 120 photons/px | 0.0002 ps |
| 3-exp, 4,000 photons/px | 0.740 ps |
| 2-exp, fit window from bin 30 | 2.911 ps |
| 1-exp, 2,000 photons/px | 0.000005 ps |
| 2-exp, 4,096 bins | 0.000000 ps |

Worst means one pixel out of 65,536. The median difference is below 1e-6 ps in every case, the reduced cost ratio is exactly 1.0, and the valid flags are identical. Shot noise on a 3 ns lifetime at 4,000 photons is around 60 to 70 ps, so none of this reaches a lifetime map.

What is left is nvcc contracting multiply-adds into fma, which the host compiler does differently. Building with `-fmad=false` drops the worst case to 0.0014 ps and makes the per-pixel iteration counts match everywhere, including the three-exponential case where they otherwise diverge, and costs 4 to 30 per cent. It is not the default, because the difference it removes is invisible next to the photon statistics. Reach for it when comparing CPU and GPU maps against each other directly, not for ordinary fitting.

Both kernels ran every case with no failures, and pixels that used all 200 iterations had their state saved and resumed across launches, which is the part the watchdog logic depends on.

It was slower than the C kernel on that machine, in every case:

| Pixels, 256 bins, 2-exp | C, 48 threads | CUDA, one A5000 |
|---|---|---|
| 4,096 | 6.21 µs/px | 69.44 µs/px |
| 65,536 | 2.81 µs/px | 9.99 µs/px |
| 262,144 | 2.67 µs/px | 5.11 µs/px |

Two things drive that. The fit is float64, and an A5000 runs double precision at a small fraction of its single-precision rate, so the card is working with one hand tied. And 48 cores is a lot of CPU to beat. The gap closes as the batch grows, from 11x down to 1.9x, which is the fixed per-launch cost being amortised.

Where it should win is the machine most people actually have: a few CPU cores next to a decent card. That has not been measured. Build it and compare before assuming either way, and if the GPU loses, `--no-cuda` or deleting the CUDA library leaves the C kernel in charge.

## Licence

MIT, same as FLIMKit.
