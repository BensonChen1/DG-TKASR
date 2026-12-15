from __future__ import annotations
from collections import deque
import math
import numpy as np
import torch
from .source_bridge import FeatureCapture, spatial_loss, target_features


class StreamingScorer:
    """One frame in, score for THAT frame out. Never reads a future image.

    A rolling history is recurrently unrolled with a reset state, exactly matching
    training clips. This avoids silently using an unlimited recurrent history at
    inference when the model was trained on short clips. It is NOT a fused kernel.
    Input is normalized RGB [1,3,H,W]; a video change automatically resets state.
    """
    def __init__(self, api, teacher, student, temporal, settings, topk_fraction=0.1):
        if not 0 < topk_fraction <= 1:
            raise ValueError("topk-fraction must be in (0,1]")
        self.api, self.teacher, self.student, self.temporal = api, teacher, student, temporal
        self.tc, self.sc = FeatureCapture(teacher), FeatureCapture(student)
        self.settings, self.topk_fraction = settings, topk_fraction
        self.span = (settings.get("history", 1)-1)*settings.get("stride", 1)+1
        self.reset()

    def reset(self, video_id=None):
        self.video_id, self.index = video_id, -1
        self.history = deque(maxlen=self.span)
        self.pending = {}

    @torch.no_grad()
    def step(self, image, video_id, frame_index=None):
        if video_id != self.video_id:
            self.reset(video_id)
        expected = self.index + 1
        if frame_index is not None and frame_index != expected:
            raise ValueError(f"Frames must arrive consecutively from 0 within a video; expected {expected}, got {frame_index}")
        self.index = expected
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Streaming API expects one normalized frame [1,3,H,W]")
        self.teacher.eval(); self.student.eval()
        if self.temporal is not None:
            self.temporal.eval()
        t, s = self.tc(image), self.sc(image)
        out = {"spatial": float(spatial_loss(self.api, t, s)), "patch": float("nan"),
               "global": float("nan"), "patch_persistence": float("nan"),
               "global_persistence": float("nan"), "valid": False, "map": None}
        current_target = target_features(t)
        # Consume old prediction BEFORE producing a new prediction from the current frame.
        if self.index in self.pending:
            prediction, last_target = self.pending.pop(self.index)
            out["valid"] = True
            for branch, p in prediction.items():
                error = (p.float() - current_target[branch]).square().mean(-1)
                reference = (last_target[branch] - current_target[branch]).square().mean(-1)
                if branch == "patch":
                    count = max(1, math.ceil(error.shape[-1] * self.topk_fraction))
                    out[branch] = float(error.topk(count, -1).values.mean())
                    out["patch_persistence"] = float(reference.topk(count, -1).values.mean())
                    grid = math.isqrt(error.shape[-1])
                    out["map"] = error.reshape(grid, grid).cpu().numpy()
                else:
                    out[branch] = float(error.mean())
                    out["global_persistence"] = float(reference.mean())
        if self.temporal is not None:
            self.history.append((s["patch"].detach(), s["global"].detach()))
            if len(self.history) == self.span:
                selected = list(self.history)[::self.settings["stride"]]
                patches = torch.stack([x[0] for x in selected], 1)
                globals_ = torch.stack([x[1] for x in selected], 1)
                pred = self.temporal(patches, globals_)
                self.pending[self.index + self.settings["shift"]] = (pred, current_target)
        return out

    def close(self):
        self.tc.close(); self.sc.close()
