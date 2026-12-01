"""Training recipe chosen by experiments/bench.py (cross / fbneg):
- falls are learned ONLY from real-impact datasets (harness-caught FullBody falls showed zero transfer and
  lowered real-impact sensitivity when mixed in);
- FullBody contributes its non-fall time as extra negatives (30 people, ~22 wrist-hours);
- each (dataset, class) cell gets equal total weight."""
import numpy as np

NEGATIVE_ONLY = {"fullbody"}
WEIGHT_MODE = "dataset"


def training_items(items):
    return [dict(x, y=np.where(x["y"] == 1, -1, x["y"]).astype(np.int8)) if x["dataset"] in NEGATIVE_ONLY else x
            for x in items]
