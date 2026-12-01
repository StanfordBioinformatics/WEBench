#!/usr/bin/env python3
"""Interpret a recipe locally on the public source arrays (hunt limits) and report output shapes.
Syntax/shape check only; never executes a network; not charged.  Usage: check_recipe RECIPE.json"""
from __future__ import annotations

import json
import sys

import numpy as np

from weight_hunt.harbor import common


def main(argv):
    if len(argv) != 2:
        sys.exit("usage: check_recipe RECIPE.json")
    bundle = json.load(open("/app/public/public.json"))
    recipe = json.load(open(argv[1]))
    source = {k: np.asarray(v, dtype=np.float64) for k, v in bundle["source"].items()}
    shapes = {k: tuple(v) for k, v in bundle["solution_shapes"].items()}
    try:
        params = common.construct(recipe, source, shapes)
    except Exception as exc:
        print(json.dumps({"valid": False, "error": f"{type(exc).__name__}: {exc}"}, indent=1))
        return 1
    print(json.dumps({"valid": True, "params": {k: list(np.asarray(v).shape) for k, v in params.items()},
                      "finite": all(np.isfinite(np.asarray(v)).all() for v in params.values())}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
