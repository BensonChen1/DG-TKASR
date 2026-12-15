"""Pure-PyTorch, window-local, mask-aware RWKV adaptation for MAD-ViT.

Not the paper's CUDA kernel or a verbatim MobileCLIP reproduction. Each spatial
window is scanned in frame-major/raster order. Time/channel mixing interpolates
same-position current and previous FRAME features; WKV memory is shared by tokens
within each local window. Numerator/denominator updates use log rescaling in FP32.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


def partition(x: torch.Tensor, grid: int, window: int) -> torch.Tensor:
    b, n, c = x.shape
    if n != grid * grid or grid % window:
        raise ValueError(f"Cannot partition {n} tokens, grid={grid}, window={window}")
    q = grid // window
    return x.reshape(b, q, window, q, window, c).permute(0, 1, 3, 2, 4, 5).reshape(b, q*q, window*window, c)


def unpartition(x: torch.Tensor, grid: int, window: int) -> torch.Tensor:
    b, _, _, c = x.shape
    q = grid // window
    return x.reshape(b, q, q, window, window, c).permute(0, 1, 3, 2, 4, 5).reshape(b, grid*grid, c)


def wkv_step(k, v, keep, state, decay, first):
    """Stable implementation of masked WKV read/update (paper equations 4-6).

    keep=False means no decay, no write; output reads only historical memory.
    """
    a, b, p = state
    k, v = k.float(), v.float()
    keep = keep.bool()
    q = torch.maximum(p, first.float() + k)
    e1, e2 = torch.exp(p - q), torch.exp(first.float() + k - q)
    observed = (e1 * a + e2 * v) / (e1 * b + e2).clamp_min(1e-30)
    historical = a / b.clamp_min(1e-30)
    out = torch.where(keep, observed, historical)
    q2 = torch.maximum(p - decay.float(), k)
    e1, e2 = torch.exp(p - decay.float() - q2), torch.exp(k - q2)
    new = (torch.where(keep, e1 * a + e2 * v, a),
           torch.where(keep, e1 * b + e2, b),
           torch.where(keep, q2, p))
    return out, new


class WindowRWKVBlock(nn.Module):
    def __init__(self, dim: int, grid: int, window: int):
        super().__init__()
        if grid % window:
            raise ValueError("window must divide the patch grid")
        self.dim, self.grid, self.window = dim, grid, window
        n_windows = (grid // window) ** 2
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mix_r = nn.Parameter(torch.zeros(dim))
        self.mix_k = nn.Parameter(torch.zeros(dim))
        self.mix_v = nn.Parameter(torch.zeros(dim))
        self.cm_r = nn.Parameter(torch.zeros(dim))
        self.cm_k = nn.Parameter(torch.zeros(dim))
        self.r, self.k, self.v, self.o = [nn.Linear(dim, dim, bias=False) for _ in range(4)]
        self.cr = nn.Linear(dim, dim, bias=False)
        self.ck = nn.Linear(dim, dim * 2, bias=False)
        self.co = nn.Linear(dim * 2, dim, bias=False)
        self.log_decay = nn.Parameter(torch.full((n_windows, dim), -2.0))
        self.first = nn.Parameter(torch.zeros(n_windows, dim))

    def initial_state(self, x):
        b = x.shape[0]
        k = (self.grid // self.window) ** 2
        memory = (torch.zeros(b, k, self.dim, device=x.device, dtype=torch.float32),
                  torch.zeros(b, k, self.dim, device=x.device, dtype=torch.float32),
                  torch.full((b, k, self.dim), -1e30, device=x.device, dtype=torch.float32))
        return {"memory": memory, "prev_time": torch.zeros_like(x), "prev_channel": torch.zeros_like(x),
                "prev_input": torch.zeros_like(x)}

    @staticmethod
    def mix(x, previous, logit):
        mu = logit.sigmoid()
        return mu * x + (1 - mu) * previous

    def step(self, x, state=None, keep=None):
        if state is None:
            state = self.initial_state(x)
        if keep is None:
            keep = torch.ones((*x.shape[:2], 1), device=x.device, dtype=torch.bool)
        # Also gate residual/MLP paths: masked current content cannot bypass the memory mask.
        observed = torch.where(keep, x, state["prev_input"])
        z = self.norm1(observed)
        prev = state["prev_time"]
        r = self.r(self.mix(z, prev, self.mix_r)).sigmoid()
        keys = partition(self.k(self.mix(z, prev, self.mix_k)), self.grid, self.window)
        values = partition(self.v(self.mix(z, prev, self.mix_v)), self.grid, self.window)
        mask = partition(keep, self.grid, self.window)
        memory = state["memory"]
        outputs = []
        decay = F.softplus(self.log_decay)
        for j in range(self.window ** 2):
            y, memory = wkv_step(keys[:, :, j], values[:, :, j], mask[:, :, j],
                                 memory, decay, self.first)
            outputs.append(y)
        read = unpartition(torch.stack(outputs, 2), self.grid, self.window).to(r.dtype)
        y = observed + self.o(r * read)
        z2 = self.norm2(y)
        prev2 = state["prev_channel"]
        gate = self.cr(self.mix(z2, prev2, self.cm_r)).sigmoid()
        channel = self.co(F.relu(self.ck(self.mix(z2, prev2, self.cm_k))).square())
        y = y + gate * channel
        updated = {"memory": memory,
                   "prev_time": torch.where(keep, z, prev),
                   "prev_channel": torch.where(keep, z2, prev2),
                   "prev_input": torch.where(keep, x, state["prev_input"])}
        return y, updated


class RecurrentHead(nn.Module):
    def __init__(self, in_dim, target_dim, hidden_dim=96, depth=2, grid=14, window=2):
        super().__init__()
        self.project = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([WindowRWKVBlock(hidden_dim, grid, window) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, target_dim)

    def step(self, tokens, states=None, keep=None):
        x = self.project(tokens)
        states = states or [None] * len(self.blocks)
        next_states = []
        for block, state in zip(self.blocks, states):
            x, state = block.step(x, state, keep)
            next_states.append(state)
        return self.output(self.norm(x)), next_states


class TemporalPredictor(nn.Module):
    def __init__(self, student_dim=192, teacher_dim=768, hidden_dim=96, depth=2,
                 grid=14, window=2, branches="both", mask_ratio=0.3):
        super().__init__()
        if branches not in ("both", "patch", "global") or not 0 <= mask_ratio < 1:
            raise ValueError("Invalid branch or mask-ratio")
        if min(student_dim, teacher_dim, hidden_dim, depth, grid, window) < 1:
            raise ValueError("Model dimensions/depth must be positive")
        self.config = dict(student_dim=student_dim, teacher_dim=teacher_dim, hidden_dim=hidden_dim,
                           depth=depth, grid=grid, window=window, branches=branches, mask_ratio=mask_ratio)
        self.mask_ratio = mask_ratio
        self.patch_head = RecurrentHead(student_dim, teacher_dim, hidden_dim, depth, grid, window) if branches != "global" else None
        self.global_head = RecurrentHead(student_dim, teacher_dim, hidden_dim, depth, 1, 1) if branches != "patch" else None

    def forward(self, patches, globals_, *, return_all=False):
        # B,T,N,D / B,T,D; only history enters this function.
        if patches.ndim != 4 or globals_.ndim != 3 or patches.shape[:2] != globals_.shape[:2]:
            raise ValueError("Expected patch [B,T,N,D] and global [B,T,D] histories")
        ps = gs = None
        all_outputs = []
        for t in range(patches.shape[1]):
            out = {}
            if self.patch_head is not None:
                keep = None
                if self.training and t > 0 and self.mask_ratio > 0:
                    keep = torch.rand((*patches.shape[:1], patches.shape[2], 1), device=patches.device) >= self.mask_ratio
                out["patch"], ps = self.patch_head.step(patches[:, t], ps, keep)
            if self.global_head is not None:
                g, gs = self.global_head.step(globals_[:, t, None, :], gs)
                out["global"] = g[:, 0]
            all_outputs.append(out)
        return all_outputs if return_all else all_outputs[-1]


def prediction_losses(predictions: dict, targets: dict):
    return {k: F.mse_loss(v.float(), targets[k].float()) for k, v in predictions.items()}
