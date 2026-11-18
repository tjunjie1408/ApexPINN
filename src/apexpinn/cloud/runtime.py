"""Environment checks shared by remote execution wrappers, without initializing JAX."""

from __future__ import annotations

import os
import platform
from pathlib import Path


def require_kaggle_environment() -> None:
    """Require Kaggle's Linux notebook markers before any subprocess or fit."""
    if (
        platform.system() != "Linux"
        or not os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or not Path("/kaggle/input").is_dir()
        or not Path("/kaggle/working").is_dir()
    ):
        raise RuntimeError("Use a hosted Kaggle notebook; local execution is forbidden")


def require_remote_environment() -> str:
    """Fail before launching subprocesses outside the explicitly supported remote contexts."""
    runtime = os.environ.get("APEXPINN_REMOTE_RUNTIME")
    if runtime == "kaggle":
        require_kaggle_environment()
    elif runtime != "colab" or not Path("/content").is_dir():
        raise RuntimeError("Use an hosted Colab or Kaggle environment")
    return runtime
