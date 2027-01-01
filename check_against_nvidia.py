"""The same table through NVIDIA's network in PyTorch and through the graph: how far apart, how fast, and how good the prediction is.

python check_against_nvidia.py <customers.parquet or .csv> <column to predict> <folder with small/classifier.pt> [GPU|CPU] [columns to leave out, with commas]
"""
import sys
import time
from pathlib import Path

import numpy
import pandas
import torch
from kumo_tabular_openvino import on_openvino
from sdm import TableTensor
from sdm.models import KumoTabular

file, target, weights = sys.argv[1:4]
table = (pandas.read_parquet if file.endswith(".parquet") else pandas.read_csv)(file)
left_out = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else set()
table = table.loc[:, [name for name in table if name == target or name not in left_out and 1 < table[name].nunique() and (table[name].dtype.kind in "if" or table[name].nunique() <= 30)]]
table = table.sample(frac=1, random_state=3).head(1_600).reset_index(drop=True)
known, truth = 600, table[target].astype(str).to_numpy()
table[target] = truth
types = {name: "categorical" if name == target or table[name].dtype.kind not in "if" else "numerical" for name in table}

nvidia = KumoTabular(task="classification", size="small", pretrained=False)
state = torch.load(Path(weights) / "small" / "classifier.pt", map_location="cpu", weights_only=True)
next(iter(nvidia.models.values())).load_state_dict({name.replace(".sdpa.query_scaling.", ".query_scaling."): value for name, value in state.items()}, assign=True)
ours = on_openvino("classification", sys.argv[4] if len(sys.argv) > 4 else "")
whole, told = TableTensor.from_pandas(df=table, stypes=types), {}
for name, model in (("warm", ours), ("graph", ours), ("nvidia", nvidia)):
    torch.manual_seed(0)
    began = time.perf_counter()
    with torch.inference_mode():
        answer = model(x_context=whole[:known].drop_columns(target), y_context=whole[:known, target], x_query=whole[known:].drop_columns(target), num_estimators=4, generator=torch.Generator().manual_seed(0)).to_pandas()
    told[name] = answer, time.perf_counter() - began
(mine, fast), (theirs, slow) = told["graph"], told["nvidia"]
apart = numpy.abs(mine.to_numpy() - theirs.to_numpy())
print(f"{len(table) - known} rows from {known} known ones, {len(table.columns) - 1} columns, 4 estimators")
print(f"NVIDIA's network in PyTorch {slow:.1f} s, the graph on the {ours.models[next(iter(ours.models))].device} {fast:.1f} s")
print(f"likelihoods at most {apart.max():.5f} apart; the same answer in {(mine.to_numpy().argmax(1) == theirs.to_numpy().argmax(1)).mean():.2%} of the rows")
print(f"right: {(mine.columns.to_numpy()[mine.to_numpy().argmax(1)] == truth[known:]).mean():.1%}; who always says the usual: {(truth[known:] == pandas.Series(truth[:known]).mode()[0]).mean():.1%}")
