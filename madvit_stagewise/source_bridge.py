"""Read exact definitions from the user's original source, without editing it.

AST selection avoids executing unrelated plotting/data imports and the original
main() during unified experiments. The selected definition nodes are NOT rewritten.
The native launcher separately calls the original main() and functions.
"""
from __future__ import annotations
import ast
from pathlib import Path
import types
import torch
from torch import nn
import torch.nn.functional as F
from .common import load_torch

SOURCE = "code/train_val_VIT_Distillation.py"
DEFINITIONS = {"Teacher", "Student", "kaiming_init", "multi_layer_distillation_loss"}


def read_definitions(path: Path, names: set[str] | None, env: dict) -> dict:
    text = Path(path).read_text(encoding="utf-8-sig")
    tree = ast.parse(text, filename=str(path))
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and (names is None or n.name in names)]
    if names is not None:
        missing = names - {n.name for n in selected}
        if missing:
            raise RuntimeError(f"Incompatible source {path}; missing definitions: {sorted(missing)}")
    namespace = {"__name__": "_madvit_original_definitions", "__file__": str(path), **env}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def load_api(repo: Path, *, timm_module=None):
    if timm_module is None:
        try:
            import timm as timm_module
        except ImportError as e:
            raise RuntimeError("Install requirements_stagewise.txt in your PyTorch environment") from e
    class TimmAdapter:
        def create_model(self, name, **kwargs):
            # Some timm releases pass a fixed embed_dim and kwargs separately.
            # Removing the redundant known value preserves the requested architecture.
            requested = kwargs.pop("embed_dim", None)
            model = timm_module.create_model(name, **kwargs)
            if requested is not None and getattr(model, "embed_dim", None) != requested:
                raise ValueError("Original Student and installed timm disagree on embedding size")
            return model
    ns = read_definitions(Path(repo) / SOURCE, DEFINITIONS,
                          {"torch": torch, "nn": nn, "F": F, "init": nn.init, "timm": TimmAdapter()})
    return types.SimpleNamespace(**{name: ns[name] for name in DEFINITIONS})


def unpack_weights(obj: dict) -> dict:
    for key in ("model", "state_dict"):
        if key in obj and isinstance(obj[key], dict):
            obj = obj[key]
            break
    if not isinstance(obj, dict) or not obj:
        raise ValueError("Expected a timm state dictionary")
    result = {}
    for key, value in obj.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError("Teacher file is not a pure model state dictionary")
        if key.startswith("module."):
            key = key[7:]
        if key.startswith("vit."):
            key = key[4:]
        result[key] = value
    return result


def load_vit_weights(vit: nn.Module, path: Path) -> None:
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older user-managed PyTorch installs.
        loaded = torch.load(path, map_location="cpu")
    state = unpack_weights(loaded)
    # Original Teacher replaces head with Identity, but retains head_dist.
    own = vit.state_dict()
    allow = {"head.weight", "head.bias", "head_dist.weight", "head_dist.bias"}
    unexpected = set(state) - set(own)
    missing = set(own) - set(state)
    if unexpected - allow or missing - allow:
        raise ValueError(f"Not compatible timm DeiT weights. Missing={sorted(missing)[:8]}, "
                         f"unexpected={sorted(unexpected)[:8]}. Transformers-format weights are not supported.")
    bad_shapes = [k for k in state.keys() & own.keys() if state[k].shape != own[k].shape and k not in allow]
    if bad_shapes:
        raise ValueError(f"Teacher weight shape mismatch: {bad_shapes[:8]}")
    filtered = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    info = vit.load_state_dict(filtered, strict=False)
    if set(info.missing_keys) - allow:
        raise RuntimeError(f"Missing backbone weights: {info.missing_keys}")


class FeatureCapture:
    """Capture raw final normalized tokens BEFORE random teacher bottlenecks."""
    def __init__(self, network: nn.Module):
        self.network = network
        self.raw = None
        self.handle = network.vit.norm.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.raw = output

    def __call__(self, image: torch.Tensor) -> dict:
        self.raw = None
        try:
            features, tokens = self.network(image)
            raw = self.raw
        finally:
            # Failed forwards must not retain an old computation graph either.
            self.raw = None
        if raw is None or raw.ndim != 3 or raw.shape[1] < 3:
            raise RuntimeError("Unsupported backbone: vit.norm must emit [B, 2+patches, D]")
        return {"features": features, "tokens": tokens, "patch": raw[:, 2:], "global": raw[:, 0]}

    def close(self):
        self.raw = None
        self.handle.remove()


def spatial_loss(api, teacher: dict, student: dict) -> torch.Tensor:
    # The exact upstream loss, including its existing token-only return.
    return api.multi_layer_distillation_loss(teacher["features"], teacher["tokens"],
                                             student["features"], student["tokens"])


def target_features(result: dict) -> dict:
    return {key: F.layer_norm(result[key].float(), (result[key].shape[-1],)).detach()
            for key in ("patch", "global")}
