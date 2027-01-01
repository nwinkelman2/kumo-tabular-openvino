# Kumo Tabular on OpenVINO

**Which customers will leave? What will it sell for? On an ordinary laptop, without training anything.** NVIDIA's [Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) reads the rows of a table whose end is known and says what the other rows are likely to do. This is its small model as a graph for Intel graphics chips and processors: the same answers, several times faster than PyTorch on the same laptop.

```
pip install structured-data-models openvino
git clone https://github.com/nwinkelman2/kumo-tabular-openvino && cd kumo-tabular-openvino
```

```python
from kumo_tabular_openvino import on_openvino

model = on_openvino("classification")          # or "regression"; the graphics chip where there is one, else the processor
model(x_context=..., y_context=..., x_query=..., num_estimators=4)
```

The same on Hugging Face: [tellivar/Kumo-Tabular-small-OpenVINO](https://huggingface.co/tellivar/Kumo-Tabular-small-OpenVINO).

It stands in the place of `sdm.models.KumoTabular(size="small")`: NVIDIA's package still prepares the table, only the network is another one. Any number of rows and columns goes through the same graph.

## What we measured

On a laptop (Intel Core i7-1355U, Iris Xe graphics, no NVIDIA card) that was busy with other work, December 31, 2026:

| One pass of the network | PyTorch, processor | this, processor | this, graphics chip |
|---|---|---|---|
| 700 rows, 8 columns | 1.1 to 1.4 s | 0.9 s | **0.22 s** |
| 900 rows, 20 columns | 1.9 to 3.0 s | 1.7 s | **0.56 s** |

A whole prediction, [customers of a telephone company](https://huggingface.co/datasets/aai510-group1/telco-customer-churn): who leaves, 809 customers judged from 600 known ones, 39 columns, 4 estimators, everything included:

| | NVIDIA's network in PyTorch | this, graphics chip |
|---|---|---|
| time | 14.9 to 22.3 s | **6.6 s** |
| right | 82.9 % | 82.9 % (always saying "stays": 72.6 %) |
| same answer | | in all 809 rows, likelihoods at most 0.0006 apart |

Check it yourself with `check_against_nvidia.py`; the command stands in its first lines. `make_graphs.py` shows how the graphs were made from NVIDIA's weights.

Good to know:
- The graph counts in 32-bit numbers. In 16 bits it is about twice as fast again, and a likelihood can be up to 0.003 off.
- A graphics chip compiles the graph at its first start, which took 34 to 84 seconds here. Give `on_openvino(..., kept="some/folder")`, and later starts take one to ten seconds.
- A fitted cache (`model.fit`) is not built in: give the known rows with every call.
- Leave out columns that were filled in after the end was known ("reason for leaving"). They make every test look wonderful and every prediction worthless.

## Licence

Our code: Apache 2.0. The graphs hold NVIDIA's weights in another form, under the [OpenMDW License 1.1](LICENSE-WEIGHTS), copyright NVIDIA CORPORATION & AFFILIATES. The network is described in [NVIDIA Kumo Tabular](https://arxiv.org/abs/2611.23001); their code is [structured-data-models](https://github.com/NVIDIA/structured-data-models).

Made by [Tellivar](https://tellivarai.com), an AI platform for everybody. We use it so that people can ask "who will leave me?" of their own spreadsheet, on their own PC. Not made or endorsed by NVIDIA.
