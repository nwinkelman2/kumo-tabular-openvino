"""NVIDIA's Kumo Tabular (small) on OpenVINO: NVIDIA's own package prepares the table, the network runs on an ordinary laptop's graphics chip or processor.

    from kumo_tabular_openvino import on_openvino
    model = on_openvino("classification")                       # or "regression"
    model(x_context=..., y_context=..., x_query=...)            # as NVIDIA's sdm.models.KumoTabular
"""
from __future__ import annotations

from pathlib import Path

import openvino
import torch
from sdm.models import KumoTabular

GRAPHS = Path(__file__).resolve().parent / "graphs"


class Graph(torch.nn.Module):
    """Stands where NVIDIA's network stands, and answers with the same numbers."""

    def __init__(self, path: str | Path, device: str = "", kept: str | Path = "") -> None:
        super().__init__()
        core = openvino.Core()
        if kept:
            core.set_property({"CACHE_DIR": str(kept)})          # a graphics chip compiles once, and not at every start
        device = device or ("GPU" if "GPU" in core.available_devices else "CPU")
        # In 16-bit numbers a likelihood is up to 0.003 off; in 32 bits it is not, and that is still several times faster than PyTorch on the processor.
        self.graph, self.device = core.compile_model(str(path), device, {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}), device

    def forward(self, x, y, categorical_mask, *, cache=None, offload=None):
        if cache is not None:
            raise NotImplementedError("A fitted cache is not built into this graph; pass the context with every call")
        if x.dim() > 2:
            return torch.stack([self(one, its_y, its_mask) for one, its_y, its_mask in zip(x, y, categorical_mask)])
        return torch.from_numpy(self.graph([x.numpy(), y.numpy(), categorical_mask.numpy()])[0].copy())


def on_openvino(task: str = "classification", device: str = "", graphs: str | Path = GRAPHS, kept: str | Path = "") -> KumoTabular:
    """NVIDIA's model with its network on OpenVINO. ``device``: "GPU", "CPU", or "" for the graphics chip where there is one."""
    model = KumoTabular(task=task, size="small", pretrained=False, device="meta")
    model.models[next(iter(model.models))] = Graph(Path(graphs) / f"{task}.xml", device, kept)
    return model.eval()
