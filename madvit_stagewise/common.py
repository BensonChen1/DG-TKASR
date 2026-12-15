from __future__ import annotations
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any
import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_from(name: str) -> torch.device:
    d = torch.device(name)
    if d.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices: cpu or cuda:N")
    if d.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the installed PyTorch/CUDA pair.")
        if (d.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"GPU {d.index} is not visible to this process")
    return d


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in (".", ".."):
        raise ValueError("Use a simple run/tag name containing letters, digits, _, - or .")
    return name


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hashes(repo: Path) -> dict[str, str]:
    paths = sorted((Path(repo) / "code").rglob("*.py"))
    if not paths:
        raise FileNotFoundError(f"No Python sources in {repo}/code")
    return {str(p.relative_to(repo)).replace("\\", "/"): sha256(p) for p in paths}


def assert_sources(repo: Path, expected: dict[str, str]) -> None:
    actual = source_hashes(repo)
    if actual != expected:
        changed = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
        raise RuntimeError(f"Source fingerprint mismatch: {changed}. Use the same original sources as prepare.")


def read_json(path: Path) -> Any:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def save_torch(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_torch(path: Path) -> Any:
    # Only load checkpoints you created or trust. No model classes are pickled by this package.
    try:
        return torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch releases before the weights_only argument.
        return torch.load(Path(path), map_location="cpu")


def fresh_dir(path: Path) -> None:
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to overwrite {path}; use a new name or --resume for training")
    path.mkdir(parents=True, exist_ok=True)


def repository_path(repo: Path, value: str | Path) -> Path:
    """Resolve data/weight paths against the explicitly selected repository.

    Output paths keep their usual current-working-directory semantics. Absolute
    paths are accepted unchanged; no existing file or directory is relocated.
    """
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(repo) / path).resolve()


def check_output_location(repo: Path, out: Path) -> None:
    repo, out = Path(repo).resolve(), Path(out).resolve()
    forbidden = [repo / "code", repo / "weights", repo / "experiments", repo / ".git"]
    if out == repo or any(out == p or p in out.parents for p in forbidden):
        raise ValueError("Outputs must be separate from the repository root, code, weights and experiments")


def cpu_state(module: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
