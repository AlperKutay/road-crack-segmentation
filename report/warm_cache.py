"""Compute the Frangi channel of all Crack500 crops once, in parallel, before the training runs need it."""
import json
from multiprocessing.pool import ThreadPool

import train
from crack import data

cfg = json.loads((train.RES / "classical_best.json").read_text())["enhancers"]["frangi"]
jobs = [(s, n) for s in ("train", "val", "test") for n in data.list_items("crack500", s)]
with ThreadPool(12) as pool:
    pool.map(lambda j: train.cached_channel("crack500", j[0], j[1], data.load("crack500", j[1], j[0])[0], "frangi", cfg).shape, jobs, chunksize=16)
print("cached", len(jobs))
