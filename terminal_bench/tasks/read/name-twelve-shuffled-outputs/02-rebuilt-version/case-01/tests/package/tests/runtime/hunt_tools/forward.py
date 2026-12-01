#!/usr/bin/env python3
"""Agent-side client for the metered forward oracle.

Examples
  forward --status
  forward --models source --inputs '[[0.1, 0.2]]'
  forward --models source candidate --inputs-file probes.json --recipe /app/submission/recipe.json
  forward --check --recipe /app/submission/recipe.json        # free validity check
CNN tasks take image descriptors as inputs, e.g.
  forward --models source --inputs '[{"kind":"practice","id":3},{"kind":"noise","seed":7}]'
ONE model on ONE input costs ONE unit of the 50-unit budget. Batches cost rows x models.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

URL = os.environ.get("WEB_ORACLE_URL", "http://oracle:8000")


def call(path, payload=None):
    req = urllib.request.Request(URL + path, method="POST" if payload is not None else "GET",
                                 data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b"{}") | {"http_status": e.code}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true", help="validate a recipe without any network execution")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--inputs", help="JSON list of input rows or image descriptors")
    ap.add_argument("--inputs-file")
    ap.add_argument("--recipe", help="path to a weight-transfer-v1 recipe JSON (needed for candidate)")
    a = ap.parse_args()
    if a.status:
        print(json.dumps(call("/status"), indent=1)); return 0
    recipe = json.load(open(a.recipe)) if a.recipe else None
    if a.check:
        if recipe is None:
            sys.exit("--check needs --recipe")
        print(json.dumps(call("/check", {"recipe": recipe}), indent=1)); return 0
    if not a.models or not (a.inputs or a.inputs_file):
        sys.exit("need --models and --inputs/--inputs-file (or --status / --check)")
    inputs = json.loads(a.inputs) if a.inputs else json.load(open(a.inputs_file))
    print(json.dumps(call("/forward", {"models": a.models, "inputs": inputs, "recipe": recipe}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
