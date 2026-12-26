"""Cross-cutting utilities: reproducibility, devices, paths, environment capture, timing."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

log = logging.getLogger("fscl")


def data_dir() -> Path:
    """Root for raw datasets and feature caches (``FSCL_DATA_DIR``, default ``~/fscl-data``).

    Kept outside the repository: datasets are large and Windows limits path length.
    """
    return Path(os.environ.get("FSCL_DATA_DIR", Path.home() / "fscl-data")).expanduser()


def artifacts_dir() -> Path:
    """Root for checkpoints and run artifacts (``FSCL_ARTIFACTS_DIR``, default ``./artifacts``)."""
    return Path(os.environ.get("FSCL_ARTIFACTS_DIR", "artifacts")).expanduser()


def long_path(path: Path) -> Path:
    """Return ``path`` in a form that may exceed Windows' 260-character ``MAX_PATH``.

    On Windows a path longer than ~240 characters is made absolute and given the
    extended-length prefix (backslash, backslash, question mark, backslash), which the Win32
    file API accepts without the registry ``LongPathsEnabled`` switch. Deep checkouts
    otherwise fail with a misleading ``FileNotFoundError`` on write. Elsewhere the path is
    returned unchanged.
    """
    prefix = "\\\\?\\"
    if os.name != "nt":
        return path
    full = str(path.resolve())
    if len(full) < 240 or full.startswith(prefix):
        return path
    if full.startswith("\\\\"):  # UNC share: \\server\share -> \\?\UNC\server\share
        return Path(prefix + "UNC\\" + full[2:])
    return Path(prefix + full)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) RNGs."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global RNG used by some third-party code
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(preference)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return dev


def environment_info() -> dict[str, Any]:
    """Software and hardware description recorded with every experiment run."""
    import psutil

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=props.name,
            vram_gb=round(props.total_memory / 2**30, 2),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except ImportError:  # pragma: no cover
        pass
    return info


@dataclass
class Timer:
    """Accumulating wall-clock timer that synchronises CUDA for honest GPU timings."""

    elapsed: float = 0.0
    _start: float = field(default=0.0, repr=False)

    @contextmanager
    def measure(self) -> Iterator[None]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.elapsed += time.perf_counter() - self._start


def peak_gpu_mb(reset: bool = False) -> float:
    if not torch.cuda.is_available():
        return 0.0
    val = torch.cuda.max_memory_allocated() / 2**20
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return round(val, 1)


class JsonFormatter(logging.Formatter):
    """One JSON object per line: machine-parseable structured logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO", json_logs: bool | None = None) -> None:
    if json_logs is None:
        json_logs = os.environ.get("FSCL_JSON_LOGS", "0") == "1"
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if json_logs
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
