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
