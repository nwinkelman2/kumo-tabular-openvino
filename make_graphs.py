"""How the graphs in graphs/ were made from NVIDIA's weights: python make_graphs.py <folder with small/classifier.pt and small/regressor.pt>"""
import sys
from pathlib import Path

import openvino
import torch
from sdm.models import KumoTabular


def mean_of_what_is_there(self, x, *, train_size=None, cache=None):
    """``nanmean`` in steps OpenVINO knows; a column without any figure gives 0, as in NVIDIA's code."""
    seen = x[..., :train_size, :]
    there = ~seen.isnan()
    return torch.where(there, seen, torch.zeros_like(seen)).sum(-2, keepdim=True) / there.to(x.dtype).sum(-2, keepdim=True).clamp(min=1)


def graph(task: str, weights: Path) -> openvino.Model:
    model = KumoTabular(task=task, size="small", pretrained=False)
    network = next(iter(model.models.values()))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    network.load_state_dict({name.replace(".sdpa.query_scaling.", ".query_scaling."): value for name, value in state.items()}, assign=True)
    network.eval().requires_grad_(False)
    type(network.row_embedding.cell_embedding).impute_mean = mean_of_what_is_there
    x, y = torch.randn(60, 8), torch.randint(0, 2, (40,)) if task == "classification" else torch.randn(40)
    some = torch.export.Dim.AUTO                                # any number of rows, known rows and columns
    with torch.enable_grad():                                   # NVIDIA's code writes into one buffer without it, which cannot be exported
        program = torch.export.export(network, (x, y, torch.zeros(8, dtype=torch.bool)), dynamic_shapes={"x": {0: some, 1: some}, "y": {0: some}, "categorical_mask": {0: some}}, strict=False)
    for node in program.graph.nodes:
        if str(node.target) == "aten.mT.default":
            node.target, node.args = torch.ops.aten.transpose.int, (node.args[0], -2, -1)
    program.graph_module.recompile()
    return openvino.convert_model(program)


if __name__ == "__main__":
    for task, file in (("classification", "classifier.pt"), ("regression", "regressor.pt")):
        openvino.save_model(graph(task, Path(sys.argv[1]) / "small" / file), Path(__file__).parent / "graphs" / f"{task}.xml", compress_to_fp16=True)
        print(task, "is made")
