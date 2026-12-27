"""Shared training configuration and reproduction metadata."""
import subprocess
from pathlib import Path

import yaml

from src.paths import ROOT


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_config(path: Path) -> dict:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("data", "project"):
        settings[key] = str((ROOT / settings[key]).resolve())
    return settings
