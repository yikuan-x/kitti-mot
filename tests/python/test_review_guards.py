"""Regression tests for failures found during independent review; no GPU or dataset needed."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import verify_freeze as vf


def freeze_fixture(tmp_path):
    paths = ["configs/final_eval.yaml", "models/yolox_s.onnx", "models/yolox_s_fp16.engine", "build/mot_run", "src/nms.cpp"]
    rows = []
    for relative in paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()} *{relative}")
    record = tmp_path / "FREEZE.txt"
    record.write_text("\n".join(rows) + "\n")
    return record


def test_freeze_checks_all_entries(tmp_path):
    record = freeze_fixture(tmp_path)
    assert vf.verify(record, tmp_path) == 5
    (tmp_path / "models/yolox_s_fp16.engine").write_text("changed engine")
    with pytest.raises(ValueError, match="changed after freeze.*engine"):
        vf.verify(record, tmp_path)


@pytest.mark.parametrize("text", ["no hashes", "0" * 64 + " *configs/final_eval.yaml\n"])
def test_empty_or_incomplete_freeze_fails_closed(tmp_path, text):
    record = tmp_path / "FREEZE.txt"
    record.write_text(text)
    with pytest.raises(ValueError):
        vf.verify(record, tmp_path)


def test_acceptance_stops_and_returns_failed_step_status(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/run_acceptance.sh", scripts / "run_acceptance.sh")
    binary = tmp_path / "fake_bin"
    binary.mkdir()
    for name, body in {"cmake": 'if [ "$1" = --version ]; then echo stub; exit 0; fi\nexit 23',
                       "nvidia-smi": "exit 0", "trtexec": "exit 0", "g++": "exit 0"}.items():
        f = binary / name
        f.write_text("#!/bin/sh\n" + body + "\n")
        f.chmod(0o755)
    env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ["PATH"])
    # NVIDIA images source BASH_ENV even for non-interactive shells. It invokes nvidia-smi,
    # so command mocks must not inherit that unrelated image setup (or recursively source it).
    env.pop("BASH_ENV", None)
    env.pop("ENV", None)
    result = subprocess.run(["bash", str(scripts / "run_acceptance.sh"), "failure_test"], cwd=tmp_path, env=env, capture_output=True, timeout=10)
    assert result.returncode == 23
    table = (tmp_path / "outputs/acceptance/failure_test/exit_codes.tsv").read_text()
    assert "01_cmake_configure\t23\t" in table
    assert "02_cmake_build" not in table


def test_acceptance_rejects_path_traversal_run_id(tmp_path):
    result = subprocess.run(["bash", str(ROOT / "scripts/run_acceptance.sh"), "../escape"], capture_output=True, timeout=10)
    assert result.returncode == 2


def test_demo_refuses_existing_output_without_touching_it(tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "sentinel"
    marker.write_text("preserve this")
    env = dict(os.environ, MOT_RUN_BIN="/bin/true")
    engine = tmp_path / "engine"
    engine.write_bytes(b"")
    result = subprocess.run(["bash", str(ROOT / "scripts/demo.sh"), "0017", str(engine), str(out)], env=env, capture_output=True, timeout=10)
    assert result.returncode == 2
    assert marker.read_text() == "preserve this"
    assert list(out.iterdir()) == [marker]
