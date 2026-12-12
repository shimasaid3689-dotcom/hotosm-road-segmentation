"""The command line surface."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.run(
        [sys.executable, "-m", "roads", *args], capture_output=True, text=True, env=env, cwd=ROOT
    )


def test_version():
    result = run("--version")
    assert result.returncode == 0
    assert result.stdout.strip() == "roads 1.0.0"


def test_help_lists_both_commands():
    result = run("--help")
    assert result.returncode == 0
    assert "train" in result.stdout and "predict" in result.stdout


def test_train_help_documents_the_data_flags():
    result = run("train", "--help")
    assert result.returncode == 0
    for flag in ("--data-dir", "--out-dir", "--epochs", "--encoder-weights", "--no-external"):
        assert flag in result.stdout


def test_predict_without_a_checkpoint_fails_loudly():
    result = run("predict")
    assert result.returncode == 2
    assert "--checkpoint" in result.stderr
