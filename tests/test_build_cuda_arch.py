import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shutil
import subprocess

module_path = Path(__file__).resolve().parents[1] / 'build.py'
spec = importlib.util.spec_from_file_location('project_build', module_path)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_cuda_arch_flags_support_multiple_visible_gpus(monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda name: '/usr/bin/nvidia-smi' if name == 'nvidia-smi' else None)

    def fake_run(cmd, capture_output, text, check):
        assert cmd == ['/usr/bin/nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader']
        return SimpleNamespace(stdout='8.6\n7.5\n7.5\n', returncode=0)

    monkeypatch.setattr(subprocess, 'run', fake_run)

    flags = build.cuda_arch_flags()

    assert '-gencode=arch=compute_75,code=sm_75' in flags
    assert '-gencode=arch=compute_86,code=sm_86' in flags
    assert '-gencode=arch=compute_86,code=compute_86' in flags
    assert '-arch=native' not in flags

def test_nvcc_is_found_in_the_cuda_folder_when_not_on_path(monkeypatch, tmp_path):
    nvcc = tmp_path / 'bin' / ('nvcc.exe' if build.sys.platform == 'win32' else 'nvcc')
    nvcc.parent.mkdir()
    nvcc.write_text('')
    nvcc.chmod(0o755)
    monkeypatch.delenv('NVCC', raising=False)
    monkeypatch.setattr(build.shutil, 'which', lambda name: None)
    monkeypatch.setenv('CUDA_PATH', str(tmp_path))
    assert build.find_nvcc() == str(nvcc)
    monkeypatch.delenv('CUDA_PATH')
    monkeypatch.setattr(build, 'CUDA_DIRS', [])
    assert build.find_nvcc() is None

def fakeSmi(monkeypatch, caps):
    monkeypatch.delenv('CUDA_ARCHS', raising=False)
    monkeypatch.setattr(shutil, 'which', lambda name: '/usr/bin/nvidia-smi' if name == 'nvidia-smi' else None)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=caps, returncode=0))

def test_the_nvcc_release_is_read(monkeypatch):
    out = 'nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 13.1, V13.1.115\n'
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=out, returncode=0))
    assert build.nvcc_version('/usr/local/cuda/bin/nvcc') == (13, 1)

def test_each_toolkit_has_its_oldest_card():
    assert build.min_compute((12, 6)) == (5, 0)
    assert build.min_compute((13, 1)) == (7, 5)

def test_cards_older_than_the_toolkit_are_named_and_left_out(monkeypatch, capsys):
    fakeSmi(monkeypatch, '6.1\n8.6\n')
    flags = build.cuda_arch_flags((7, 5))
    assert flags == ['-gencode=arch=compute_86,code=sm_86', '-gencode=arch=compute_86,code=compute_86']
    assert '6.1' in capsys.readouterr().out

def test_no_card_the_toolkit_supports_means_no_cuda_build(monkeypatch, capsys):
    fakeSmi(monkeypatch, '6.1\n')
    assert build.cuda_arch_flags((7, 5)) is None

def test_the_c_and_cuda_sources_carry_the_same_abi():
    # the loader refuses a CUDA library whose ABI differs, so a bump in one source
    # without the other turns CUDA off with no error
    import re
    pkg = Path(__file__).resolve().parents[1] / 'flimkit_accelerator_plugin'
    c = re.search(r'flimkit_c_abi_version\(void\) \{ return (\d+); \}', (pkg / 'kernels.c').read_text())
    cu = re.search(r'flimkit_cu_abi_version\(void\) \{ return (\d+); \}', (pkg / 'kernels.cu').read_text())
    init = re.search(r'^ABI_VERSION = (\d+)', (pkg / '__init__.py').read_text(), re.M)
    assert c.group(1) == cu.group(1) == init.group(1)

def test_the_msvc_environment_is_read_from_set_output():
    out = 'Path=C:\\VC\\bin;C:\\Windows\nINCLUDE=C:\\VC\\include\n\nnot a variable\n'
    assert build.parse_set_output(out) == {'Path': 'C:\\VC\\bin;C:\\Windows', 'INCLUDE': 'C:\\VC\\include'}

def test_windows_without_msvc_skips_cuda_and_says_why(monkeypatch, capsys):
    monkeypatch.setattr(build.sys, 'platform', 'win32')
    monkeypatch.setattr(build, 'find_nvcc', lambda: 'nvcc.exe')
    monkeypatch.setattr(build, 'nvcc_version', lambda nvcc: (11, 2))
    monkeypatch.setattr(build, 'cuda_arch_flags', lambda minimum=(0, 0): [])
    monkeypatch.setattr(build.shutil, 'which', lambda name, path=None: None)
    monkeypatch.setattr(build, 'msvc_env', lambda: None)
    monkeypatch.setattr(build.subprocess, 'run', lambda *a, **k: (_ for _ in ()).throw(AssertionError('nvcc should not run')))
    assert build.build_cuda() is None
    out = capsys.readouterr().out
    assert 'cl.exe' in out
    assert 'Desktop development with C++' in out

def test_windows_cuda_build_uses_the_msvc_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(build.sys, 'platform', 'win32')
    monkeypatch.setattr(build, 'find_nvcc', lambda: 'nvcc.exe')
    monkeypatch.setattr(build, 'nvcc_version', lambda nvcc: (12, 4))
    monkeypatch.setattr(build, 'cuda_arch_flags', lambda minimum=(0, 0): [])
    monkeypatch.setattr(build.shutil, 'which', lambda name, path=None: None)
    monkeypatch.setattr(build, 'msvc_env', lambda: {'Path': 'C:\\VC\\bin'})
    seen = []
    def fake_run(cmd, env=None):
        seen.append(env)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(build.subprocess, 'run', fake_run)
    assert build.build_cuda() is None
    assert seen == [{'Path': 'C:\\VC\\bin'}]
