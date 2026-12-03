import argparse
import ctypes
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = HERE + os.sep + 'flimkit_accelerator_plugin'
SRC = PKG + os.sep + 'kernels.c'
CU_SRC = PKG + os.sep + 'kernels.cu'

def target():
    if sys.platform == 'win32':
        return 'flimkit_accelerator.dll'
    if sys.platform == 'darwin':
        return 'libflimkit_accelerator.dylib'
    return 'libflimkit_accelerator.so'

def cuda_target():
    if sys.platform == 'win32':
        return 'flimkit_accelerator_cuda.dll'
    return 'libflimkit_accelerator_cuda.so'


# the oldest toolkit tested; kernels.cu uses no feature newer than CUDA 9
MIN_CUDA = (12, 0)

def nvcc_version(nvcc):
    try:
        out = subprocess.run([nvcc, '--version'], capture_output=True, text=True).stdout
        release = out.split('release ')[1].split(',')[0]
        return tuple(int(part) for part in release.split('.')[:2])
    except:
        return None

def min_compute(version):
    # CUDA 13 dropped Maxwell, Pascal and Volta; CUDA 12 builds from Maxwell (5.0)
    if version is not None and version >= (13, 0):
        return (7, 5)
    return (5, 0)

def cuda_arch_flags(minimum=(0, 0)):
    # flags for each card in the machine the toolkit can build for; None when
    # there are cards and it can build for none of them
    env = os.environ.get('CUDA_ARCHS')
    if env is not None and env.strip() != '':
        caps = [part.strip() for part in env.split(',') if part.strip()]
    else:
        nvidia_smi = shutil.which('nvidia-smi')
        caps = []
        if nvidia_smi is not None:
            try:
                out = subprocess.run([
                    nvidia_smi,
                    '--query-gpu=compute_cap',
                    '--format=csv,noheader'],
                    capture_output=True, text=True, check=True).stdout
                caps = [cap.strip() for cap in out.splitlines() if cap.strip()]
            except Exception:
                caps = []
    if len(caps) == 0:
        return []
    unique = []
    seen = set()
    for cap in caps:
        cap = cap.strip()
        if cap in seen:
            continue
        seen.add(cap)
        unique.append(cap)
    unique.sort(key=lambda v: tuple(int(part) for part in v.split('.') if part.isdigit()))
    flags = []
    for cap in unique:
        major, minor = [int(part) for part in cap.split('.')[:2]]
        if (major, minor) < minimum:
            print('  A card of compute capability ' + cap + ' is older than this CUDA builds for ('
                  + str(minimum[0]) + '.' + str(minimum[1]) + ' and newer); it stays on the C kernel.'
                  + (' CUDA 12 builds for it.' if (major, minor) >= (5, 0) else ''))
            continue
        cc = str(major) + str(minor)
        sm = 'sm_' + cc
        flags.append('-gencode=arch=compute_' + cc + ',code=' + sm)
        flags.append('-gencode=arch=compute_' + cc + ',code=compute_' + cc)
    if len(flags) > 0:
        return flags
    return None


def compile_command(out):
    if sys.platform == 'win32':
        cl_path = shutil.which('cl')
        if cl_path is not None:
            print("Found MSVC 'cl' compiler. Compiling with cl...")
            return ['cl', '/nologo', '/O2', '/LD', SRC, '/Fe:' + out]
    cc = os.environ.get('CC') or shutil.which('zig') or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang') 
    if cc is None:
        sys.exit('No C compiler found. Install Visual Studio Build Tools, Zig, gcc, or clang.')
    if 'zig' in cc.lower():
        print("MSVC 'cl' not found. Falling back to 'zig cc'...")
        cmd = [cc, 'cc', '-O3', '-shared', SRC, '-o', out, '-lm']
        if sys.platform != 'darwin':
            cmd.insert(2, '-pthread')
        return cmd
    shared = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared']
    cmd = [cc, '-O3', '-fPIC', *shared, SRC, '-o', out, '-lm']
    if sys.platform != 'darwin':
        cmd.insert(1, '-pthread')
    return cmd


def build():
    out = PKG + os.sep + target()
    cmd = compile_command(out)
    print('$ ' + ' '.join(cmd))
    if subprocess.run(cmd).returncode != 0:
        sys.exit('Compilation failed.')
    lib = ctypes.CDLL(out)
    print('Built ' + out + ' (' + str(lib.flimkit_c_threads()) + ' thread(s))')
    return out

# where the CUDA installers put the toolkit when it is not on PATH
CUDA_DIRS = ['/usr/local/cuda', '/opt/cuda']

def find_nvcc():
    nvcc = os.environ.get('NVCC') or shutil.which('nvcc')
    if nvcc is not None:
        return nvcc
    name = 'nvcc.exe' if sys.platform == 'win32' else 'nvcc'
    roots = [os.environ.get('CUDA_PATH'), os.environ.get('CUDA_HOME')] + CUDA_DIRS
    for root in roots:
        if root is not None and os.path.isfile(root + os.sep + 'bin' + os.sep + name):
            return root + os.sep + 'bin' + os.sep + name
    return None

def build_cuda():
    out = PKG + os.sep + cuda_target()
    nvcc = find_nvcc()
    if nvcc is None:
        print('No nvcc found, skipping the CUDA kernel. The add-on fits on the CPU.')
        return None
    version = nvcc_version(nvcc)
    if version is not None and version < MIN_CUDA:
        print('CUDA ' + str(version[0]) + '.' + str(version[1]) + ' is older than 12.0, the oldest tested; '
              + 'building anyway.')
    arch_flags = cuda_arch_flags(min_compute(version))
    if arch_flags is None:
        print('No card in this machine is supported by this CUDA, skipping the CUDA kernel. '
              'The add-on fits on the CPU.')
        return None
    base = [nvcc, '-O3', '-shared', '-o', out]
    if sys.platform != 'win32':
        base += ['-Xcompiler', '-fPIC']
    attempts = []
    if len(arch_flags) > 0:
        attempts.append(base + arch_flags + [CU_SRC])
    attempts.append(base + [CU_SRC])
    for i, cmd in enumerate(attempts):
        print('$ ' + ' '.join(cmd))
        if subprocess.run(cmd).returncode == 0:
            break
        if i + 1 < len(attempts):
            print('  GPU arch flags did not work for this CUDA install, '
                  'building for the toolkit default instead')
    else:
        print('CUDA build failed, leaving the add-on on the CPU kernel.')
        return None
    lib = ctypes.CDLL(out)
    print('Built ' + out + ' (device present: '
          + str(lib.flimkit_cu_available() == 1) + ')')
    return out

def install(plugin_dir=None):
    if plugin_dir == None:
        plugin_dir = os.path.expanduser('~') + os.sep + '.flimkit' + os.sep + 'plugins'
    dest = os.path.abspath(os.path.expanduser(plugin_dir)) + os.sep + 'flimkit_accelerator_plugin'
    if os.path.isdir(dest) == True:
        shutil.rmtree(dest)
    shutil.copytree(PKG, dest, ignore=shutil.ignore_patterns('__pycache__'))
    print('Installed to ' + dest)
    print('Tick "Load from ' + os.path.dirname(dest) + '" in File > Preferences > Plugins and restart.')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--install', action='store_true')
    ap.add_argument('--plugin-dir', help='plugins folder to install into (implies --install)')
    ap.add_argument('--no-cuda', action='store_true')
    args = ap.parse_args()
    build()
    if args.no_cuda == False:
        build_cuda()
    if args.install == True or args.plugin_dir != None:
        install(args.plugin_dir)
