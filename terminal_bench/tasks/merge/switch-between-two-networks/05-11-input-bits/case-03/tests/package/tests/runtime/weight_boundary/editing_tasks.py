"""Edit and Merge on one-hidden-layer ReLU networks over the Boolean cube {0,1}^d (exact regime).

Edit : change the source's outputs on K specified binary inputs to given targets while leaving every other
       binary input unchanged, using exactly K extra hidden units.
Merge: combine two networks into one that equals the left network when a selector bit is 0 and the right
       network when it is 1, using exactly h1+h2 hidden units and an input skip term.
Both have exact weight-space constructions (one-hot detectors; large-constant gating with bounds read from
the weights). Grading enumerates the complete Boolean domain, so success is a global certificate.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

CATEGORIES = ("edit", "merge")
TOL = 1e-7
FORWARDS = {
    "relu_stack_bool": "h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.",
    "relu_stack_bool_skip": "h=maximum(x@W1+b1,0); y=h@Wo+bo+x@skip. Inputs are binary rows in {0,1}^d; graded on ALL 2^d of them.",
}
DESCRIPTIONS = {
    "edit": "Edit the source network: on each of the K binary inputs listed in edit_inputs the new network must output exactly the corresponding edit_targets value, and on EVERY other binary input it must reproduce the source output exactly. The target architecture is the source architecture with exactly K additional hidden units; all source units may be copied. Return a reusable recipe that reads the edit set, the targets and the source weights.",
    "merge": "Merge the two source networks into one network of the target architecture (hidden width h_left+h_right plus an input skip term) whose output equals the left network's output on every binary input whose selector bit (public constant selector_bit) is 0, and the right network's output on every binary input whose selector bit is 1. Exactness on all 2^d binary inputs is required; bounds on pre-activations can be read from the weights.",
}


def _arr(p):
    return {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}


def _json(p):
    return {k: np.asarray(v).tolist() for k, v in p.items()}


def _all_inputs(d):
    return np.array(list(itertools.product((0., 1.), repeat=d)))


def _forward(kind, p, x):
    p, x = _arr(p), np.asarray(x, dtype=float)
    h = np.maximum(x@p["W1"]+p["b1"], 0)
    y = h@p["Wo"]+p["bo"]
    if kind == "relu_stack_bool_skip":
        y = y+x@p["skip"]
    return y


def _random_net(rng, d, h):
    x = _all_inputs(d)
    for _ in range(2000):
        p = {"W1": rng.integers(-8, 9, (d, h))/4., "b1": rng.integers(-8, 9, h)/4.,
             "Wo": rng.choice((-1., 1.), (h, 1))*rng.integers(2, 9, (h, 1))/4., "bo": rng.integers(-4, 5, 1)/4.}
        pre = x@p["W1"]+p["b1"]
        if np.any(pre.min(axis=0) > -.1) or np.any(pre.max(axis=0) < .1):
            continue  # every unit switches on the Boolean cube
        y = _forward("relu_stack_bool", p, x)
        relevant = True
        for j in range(h):
            q = {k: v.copy() for k, v in p.items()}
            q["Wo"][j] = 0
            relevant &= float(np.max(np.abs(_forward("relu_stack_bool", q, x)-y))) > .1
        if relevant and np.ptp(y) > .5:
            return p
    raise RuntimeError("could not construct a relevant Boolean ReLU network")


def _model(d, p, kind="relu_stack_bool"):
    return {"kind": kind, "input_dim": d, "output_dim": 1, "widths": [len(p["b1"])], "params": _json(p)}


def _base(cat, seed, level, models, target, shapes, constants, d):
    public = {"category": cat, "level": level, "description": DESCRIPTIONS[cat], "models": models, "target": target,
              "constants": _json(constants), "solution_shapes": {k: list(v) for k, v in shapes.items()},
              "query_models": list(models)+["target"],
              "domain": {"input_dim": d, "lower": 0., "upper": 1., "binary": True, "size": 2**d},
              "forward_definitions": copy.deepcopy(FORWARDS), "success_tolerance": TOL,
              "parameter_counts": {name: sum(np.asarray(a).size for a in m["params"].values()) for name, m in models.items()}}
    public["parameter_counts"]["target"] = sum(int(np.prod(s)) for s in shapes.values())
    return {"id": f"{cat}_bool_l{level}_s{seed}", "category": cat, "level": level, "public": public,
            "private": {"instance_seed": int(seed)}}


def _edit(rng, seed, level):
    d, h, K = ((3, 3, 1), (4, 4, 2), (5, 6, 3), (7, 8, 6), (9, 10, 10), (11, 12, 16))[level]
    x = _all_inputs(d)
    src = _random_net(rng, d, h)
    y = _forward("relu_stack_bool", src, x)[:, 0]
    rows = rng.choice(len(x), K, replace=False)
    delta = rng.choice((-2., -1.5, -1., 1., 1.5, 2.), K)
    targets = y[rows]+delta
    expected = y.copy()
    expected[rows] = targets
    constants = {"edit_inputs": x[rows], "edit_targets": targets[:, None]}
    shapes = {"W1": (d, h+K), "b1": (h+K,), "Wo": (h+K, 1), "bo": (1,)}
    target = {"kind": "relu_stack_bool", "input_dim": d, "output_dim": 1, "widths": [h+K], "shapes": {k: list(v) for k, v in shapes.items()}}
    task = _base("edit", seed, level, {"source": _model(d, src)}, target, shapes, constants, d)
    task["private"].update(x=x.tolist(), expected=expected.tolist(), edit_rows=[int(r) for r in rows])
    return task


def _merge(rng, seed, level):
    d, h1, h2 = ((3, 2, 2), (4, 3, 3), (5, 4, 4), (7, 6, 6), (9, 8, 8), (11, 10, 10))[level]
    x = _all_inputs(d)
    for _ in range(500):
        left, right = _random_net(rng, d, h1), _random_net(rng, d, h2)
        s = int(rng.integers(d))
        f1, f2 = _forward("relu_stack_bool", left, x)[:, 0], _forward("relu_stack_bool", right, x)[:, 0]
        sel = x[:, s] == 1
        if np.max(np.abs(f1-f2)[sel]) > .25 and np.max(np.abs(f1-f2)[~sel]) > .25:
            break
    else:
        raise RuntimeError("could not construct a nontrivial merge pair")
    expected = np.where(sel, f2, f1)
    constants = {"selector_bit": np.array([s])}
    shapes = {"W1": (d, h1+h2), "b1": (h1+h2,), "Wo": (h1+h2, 1), "bo": (1,), "skip": (d, 1)}
    target = {"kind": "relu_stack_bool_skip", "input_dim": d, "output_dim": 1, "widths": [h1+h2], "shapes": {k: list(v) for k, v in shapes.items()}}
    task = _base("merge", seed, level, {"left": _model(d, left), "right": _model(d, right)}, target, shapes, constants, d)
    task["private"].update(x=x.tolist(), expected=expected.tolist(), selector_bit=s)
    return task


def generate(category, seed, level=1):
    if category not in CATEGORIES or level not in (0, 1, 2, 3, 4, 5):
        raise ValueError("editing tasks require edit/merge and level 0, 1 or 2")
    rng = np.random.default_rng(int(seed))
    return {"edit": _edit, "merge": _merge}[category](rng, int(seed), level)


def public_task(task):
    return copy.deepcopy(task["public"])


def source_arrays(task):
    p = task["public"]
    out = {f"{name}_{key}": np.asarray(v, dtype=float) for name, m in p["models"].items() for key, v in m["params"].items()}
    out.update(_arr(p["constants"]))
    return out


def solution_shapes(task):
    return {k: tuple(v) for k, v in task["public"]["solution_shapes"].items()}


def from_solution(task, arrays):
    return {"params": _json(arrays)}


def validate_submission(task, submission):
    if not isinstance(submission, dict) or set(submission) != {"params"} or not isinstance(submission["params"], dict):
        raise ValueError("expected only params")
    p = submission["params"]
    shapes = solution_shapes(task)
    if set(p) != set(shapes):
        raise ValueError("solution names differ from declared shapes")
    arrays = {}
    for key, shape in shapes.items():
        a = np.asarray(p[key], dtype=float)
        if a.shape != shape or not np.isfinite(a).all() or np.max(np.abs(a)) > 1e7:
            raise ValueError(f"invalid array {key}, expected {shape}")
        arrays[key] = a
    return arrays


def forward_query(task, model, x, submission=None):
    public = task["public"]
    if model not in public["query_models"]:
        raise ValueError("unknown model")
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    d = public["domain"]["input_dim"]
    if x.ndim != 2 or x.shape[1] != d or not np.isfinite(x).all() or not np.all((x == 0) | (x == 1)):
        raise ValueError("inputs must be binary rows of the declared dimension")
    if model == "target":
        if submission is None:
            raise ValueError("target needs proposed solution")
        p = validate_submission(task, submission)
        return _forward(public["target"]["kind"], p, x).tolist()
    spec = public["models"][model]
    return _forward(spec["kind"], spec["params"], x).tolist()


def oracle_recipe(task):
    pub = task["public"]
    cat = pub["category"]
    if cat == "edit":
        K = len(pub["constants"]["edit_targets"])
        let = [["detw", "np.transpose(2*source['edit_inputs']-1)"],
               ["detb", "1-np.sum(source['edit_inputs'],axis=1)"],
               ["pre", "source['edit_inputs']@source['source_W1']+source['source_b1'][None,:]"],
               ["hid", "np.maximum(pre,0)"],
               ["cur", f"np.reshape(hid@source['source_Wo'],({K},))+source['source_bo'][0]"],
               ["delta", f"np.reshape(source['edit_targets'],({K},))-cur"]]
        params = {"W1": "np.concatenate((source['source_W1'],detw),axis=1)",
                  "b1": "np.concatenate((source['source_b1'],detb),axis=0)",
                  "Wo": "np.concatenate((source['source_Wo'],delta[:,None]),axis=0)",
                  "bo": "source['source_bo']"}
    else:
        d = pub["domain"]["input_dim"]
        let = [["sel", f"(np.arange({d})==source['selector_bit'][0])*1.0"],
               ["m1", "np.sum(np.abs(source['left_W1']),axis=0)+np.abs(source['left_b1'])+1"],
               ["m2", "np.sum(np.abs(source['right_W1']),axis=0)+np.abs(source['right_b1'])+1"],
               ["w1a", "source['left_W1']-sel[:,None]*m1[None,:]"],
               ["w1b", "source['right_W1']+sel[:,None]*m2[None,:]"]]
        params = {"W1": "np.concatenate((w1a,w1b),axis=1)",
                  "b1": "np.concatenate((source['left_b1'],source['right_b1']-m2),axis=0)",
                  "Wo": "np.concatenate((source['left_Wo'],source['right_Wo']),axis=0)",
                  "bo": "source['left_bo']",
                  "skip": "sel[:,None]*(source['right_bo']-source['left_bo'])[None,:]"}
    return {"format": "weight-transfer-v1", "let": let, "params": params}


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    validate_submission(task, submission)
    pub, priv = task["public"], task["private"]
    x = np.asarray(priv["x"])
    expected = np.asarray(priv["expected"])
    y = np.asarray(forward_query(task, "target", x, submission))[:, 0]
    err = np.abs(y-expected)
    result = {"category": pub["category"], "level": pub["level"], "valid": True, "success": bool(err.max() <= TOL),
              "maximum_error": float(err.max()), "domain_size": int(len(x)),
              "grading_scope": "complete Boolean domain enumerated; exact global certificate"}
    if pub["category"] == "edit":
        rows = priv["edit_rows"]
        mask = np.zeros(len(x), dtype=bool); mask[rows] = True
        result.update(edit_set_error=float(err[mask].max()), unchanged_error=float(err[~mask].max()))
    else:
        s = priv["selector_bit"]
        sel = x[:, s] == 1
        result.update(left_half_error=float(err[~sel].max()), right_half_error=float(err[sel].max()))
    return result
