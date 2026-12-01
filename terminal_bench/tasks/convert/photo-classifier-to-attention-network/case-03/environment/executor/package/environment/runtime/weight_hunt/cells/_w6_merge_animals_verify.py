"""Grade verification for w6_merge_animals (literal-witness pattern): run weight_hunt.harbor.common.grade_recipe on
(1) the literal oracle witness of the primary (compact 10-bit packed literal, witness_recipe), (2) recipe forms of data-free baselines. Usage (wsp_bench root):
  python -m weight_hunt.cells._w6_merge_animals_verify runs_hunt/web6/w6_merge_animals
"""
import json
import sys
from pathlib import Path

from weight_hunt import run as R
from weight_hunt.harbor import common
from weight_hunt.cells import _w6_merge_animals_lib as ML

CELL = "w6_merge_animals"
TRUNK = [k for k in ML.NET if not k.startswith("head")]


def recipe_copy_A():
    p = {k: f"source['A_{k}']" for k in TRUNK}
    p["head_W"] = "np.concatenate((source['A_head_W'], np.zeros((6, 64))), axis=0)"
    p["head_b"] = "np.concatenate((source['A_head_b'], np.full((6,), -10.0)), axis=0)"
    return {"format": "weight-transfer-v1", "let": [], "params": p}


def recipe_average():
    p = {k: f"0.5 * source['A_{k}'] + 0.5 * source['B_{k}']" for k in TRUNK}
    p["head_W"] = "np.concatenate((source['A_head_W'], source['B_head_W']), axis=0)"
    p["head_b"] = "np.concatenate((source['A_head_b'], source['B_head_b']), axis=0)"
    return {"format": "weight-transfer-v1", "let": [], "params": p}


def summary(g):
    return {"passed": g["passed"], "primary": {k: g["primary"].get(k) for k in ("success", "borderline", "accuracy",
                                                                                "acc_group_A", "acc_group_B", "error")},
            "reference_feasible_fresh": g["reference_feasible_fresh"], "fresh_passed_of_feasible": g["fresh_passed_of_feasible"],
            "fresh_accuracy": [f.get("accuracy") for f in g["fresh"]],
            "fresh_reference_accuracy": [f.get("accuracy") for f in g["fresh_references"]],
            "fresh_reference_success": [f.get("success") for f in g["fresh_references"]],
            "wrong_source": {k: g["wrong_source"].get(k) for k in ("success", "accuracy", "acc_group_A", "acc_group_B", "error")}}


def main(root):
    root = Path(root).resolve()
    mod, bank, d = R.load_bank(root, CELL)
    prim = mod.load_instance(bank["primary"], d)
    out = {"literal_oracle_witness": summary(common.grade_recipe(mod, bank, d, mod.witness_recipe(mod.reference_params(prim))))}
    print(json.dumps(out), flush=True)
    for name, rec in (("recipe_copy_A", recipe_copy_A()), ("recipe_weight_average", recipe_average())):
        out[name] = summary(common.grade_recipe(mod, bank, d, rec))
        print(name, json.dumps(out[name]), flush=True)
    (root / f"grade_verification_{CELL}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
