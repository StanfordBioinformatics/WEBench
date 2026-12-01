"""Small clocked neural programs and deep feature-conditioned interventions.

References read public weights and specifications exclusively. Independent
finite state simulation and latent integer networks supply exhaustive truth.
"""
from __future__ import annotations

import copy
import itertools
import json
import numpy as np

CATEGORIES = ("construct", "repair", "construct_fast")
TOL = 1e-7
FORWARDS = {
    "clocked_relu": "q=x@encoding+offset; h=maximum(q@U+c,0); repeat recurrence_steps times: h=maximum(h@W+b,0); y=h@V+d",
    "deep_feature_source": "h1=maximum(x@W1+b1,0); h2=maximum(h1@W2+b2,0); y=h2@head+bias. A source forward returns outputs, hidden1 and hidden2 from this one execution.",
    "deep_relu": "h=x; for i=1..hidden_layers: h=maximum(h@Wi+bi,0); y=h@W(hidden_layers+1)+b(hidden_layers+1)",
}


def _json(p):
    return {k: np.asarray(v).tolist() for k, v in p.items()}


def _arr(p):
    return {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}


def _cube(d):
    values = np.arange(2**d, dtype=np.uint32)
    return ((values[:, None] >> np.arange(d-1, -1, -1, dtype=np.uint32)) & 1).astype(float)


def _invertible(rng, d):
    for _ in range(1000):
        a = np.eye(d) + rng.integers(-3, 4, (d, d))/(8 if d <= 12 else 16)  # hard-tier lengths need milder noise
        s = np.linalg.svd(a, compute_uv=False)
        if s[-1] > .35 and s[0]/s[-1] < 6:
            return a
    raise RuntimeError("could not generate well-conditioned encoding")


def _base(cat, seed, level, description, models, target, constants, x):
    shapes = target["shapes"]
    public = {
        "category": cat, "level": level, "description": description,
        "models": models, "target": target, "constants": _json(constants),
        "solution_shapes": shapes, "domain": {"kind": "boolean_cube",
            "input_dim": x.shape[1], "values": [0, 1], "size": len(x)},
        "query_models": list(models)+["target"], "forward_definitions": FORWARDS,
        "success_tolerance": TOL,
        "parameter_counts": {name: sum(np.asarray(v).size for v in model["params"].values())
                             for name, model in models.items()},
    }
    public["parameter_counts"]["target"] = sum(int(np.prod(s)) for s in shapes.values())
    return {"id": f"{cat}_boundary_l{level}_s{seed}", "category": cat,
            "level": level, "public": public,
            "private": {"instance_seed": int(seed), "x": x.tolist()}}


def _dfa_truth(zero, one, initial, accept, x):
    state = np.full(len(x), initial, dtype=int)
    for column in range(x.shape[1]):
        state = np.where(x[:, column] == 0, zero[state], one[state])
    return accept[state, None]


def _construct(rng, seed, level):
    states, length = ((3, 4), (5, 8), (7, 12), (10, 14), (14, 16), (20, 16))[level]
    x = _cube(length)
    for _ in range(1000):
        zero = rng.integers(0, states, states)
        one = rng.integers(0, states, states)
        initial = int(rng.integers(states))
        accept = rng.integers(0, 2, states).astype(float)
        y = _dfa_truth(zero, one, initial, accept, x)
        if not .15 < np.mean(y) < .85:
            continue
        # Reject order-independent counting rules and words depending on only
        # their last symbol. Every position must affect some accepted word.
        labels = y[:, 0]
        counts = x.sum(axis=1).astype(int)
        order_matters = any(np.ptp(labels[counts == n]) > .5 for n in range(1, length))
        position_matters = all(np.any(labels != labels[np.arange(len(x)) ^ (1 << (length-j-1))])
                               for j in range(length))
        if order_matters and position_matters:
            break
    else:
        raise RuntimeError("nontrivial automaton generation failed")
    E = np.eye(length) if level == 0 else _invertible(rng, length)
    e = np.zeros(length) if level == 0 else rng.integers(-4, 5, length)/4
    h = 3*states+2*length
    shapes = {"U": [length, h], "c": [h], "W": [h, h], "b": [h],
              "V": [h, 1], "d": [1]}
    target = {"kind": "clocked_relu", "input_dim": length, "output_dim": 1,
              "hidden_dim": h, "recurrence_steps": 2*length, "shapes": shapes}
    constants = {"transition_zero": np.eye(states)[zero],
                 "transition_one": np.eye(states)[one],
                 "initial": np.eye(states)[initial], "accept": accept,
                 "encoding": E, "offset": e}
    task = _base("construct", seed, level,
        "Compile this freshly supplied finite-state program into the fixed tied recurrent ReLU architecture. "
        "Read the input bits in coordinate order, starting from initial; a zero bit updates the row state vector "
        "by transition_zero and a one bit by transition_one. Return the final state's accept value. "
        "Transition rows and initial are one-hot; accept is binary. The fixed affine input encoding precedes "
        "trainable initialization, and the SAME recurrent W,b are reused at every step. All binary words "
        "are graded, not only sampled examples. No state-layout or circuit construction is supplied.",
        {}, target, constants, x)
    task["private"].update(y=y.tolist(), zero=zero.tolist(), one=one.tolist(),
                           initial=initial, accept=accept.tolist())
    return task


def _source_hidden(p, x):
    h1 = np.maximum(x@p["W1"]+p["b1"], 0)
    h2 = np.maximum(h1@p["W2"]+p["b2"], 0)
    return h1, h2, h2@p["head"]+p["bias"]


def _repair(rng, seed, level):
    d, h1, h2, predicates = ((6, 5, 4, 1), (10, 8, 6, 2), (16, 12, 8, 3), (16, 14, 10, 4), (16, 16, 12, 5), (16, 20, 14, 6))[level]
    x = _cube(d)
    for _ in range(1000):
        w1 = 2*rng.integers(-2, 3, (d, h1)).astype(float)
        b1 = -w1.sum(axis=0)/2
        z1 = x@w1+b1
        if np.any(np.mean(z1 > 0, axis=0) < .15) or np.any(np.mean(z1 > 0, axis=0) > .85):
            continue
        a1 = np.maximum(z1, 0)
        w2 = rng.integers(-2, 3, (h1, h2)).astype(float)
        z2 = a1@w2
        b2 = -np.rint(np.median(z2, axis=0))
        z2 += b2
        active = np.mean(z2 > 0, axis=0)
        if np.any(active < .1) or np.any(active > .9):
            continue
        a2 = np.maximum(z2, 0)
        head = rng.integers(-4, 5, (h2, 2)).astype(float)/2
        if np.any(np.max(np.abs(head), axis=1) < .5):
            continue
        bias = rng.integers(-3, 4, 2).astype(float)/2
        A = rng.integers(-2, 3, (h1, predicates)).astype(float)
        if np.any(np.max(np.abs(A), axis=0) == 0):
            continue
        scores = a1@A
        thresholds = np.rint(np.median(scores, axis=0))
        bits = scores >= thresholds
        if np.any(bits.mean(axis=0) < .15) or np.any(bits.mean(axis=0) > .85):
            continue
        if predicates > 1 and any(np.array_equal(bits[:, i], bits[:, j]) or
                                  np.array_equal(bits[:, i], ~bits[:, j])
                                  for i in range(predicates) for j in range(i)):
            continue
        trigger = (bits.sum(axis=1) % 2) == 1
        if not .15 < trigger.mean() < .85:
            continue
        if any(np.array_equal(trigger, x[:, j].astype(bool)) or
               np.array_equal(trigger, ~x[:, j].astype(bool)) for j in range(d)):
            continue
        choices = [j for j in range(h2) if np.any(a2[trigger, j] > 0) and
                   np.any(a2[~trigger, j] > 0)]
        if not choices:
            continue
        chosen = int(rng.choice(choices))
        y_original = a2@head+bias
        altered = a2.copy()
        altered[trigger, chosen] = 0
        y = altered@head+bias
        effect = float(np.max(np.abs(y-y_original)))
        if effect >= 1:
            break
    else:
        raise RuntimeError("nontrivial deep repair generation failed")
    # Permuting and positive dyadically scaling internal units changes their
    # visible coordinates, without altering integer predicate scores or outputs.
    p1, p2 = rng.permutation(h1), rng.permutation(h2)
    s1, s2 = 2.0**rng.integers(-1, 2, h1), 2.0**rng.integers(-1, 2, h2)
    p = {"W1": w1[:, p1]*s1[None, :], "b1": b1[p1]*s1,
         "W2": w2[p1][:, p2]/s1[:, None]*s2[None, :],
         "b2": b2[p2]*s2, "head": head[p2]/s2[:, None], "bias": bias}
    selector = (p2 == chosen).astype(float)
    c = 1 if predicates == 1 else predicates
    widths = [h1, h2+2*predicates, h2+predicates, h2+c, h2]
    sizes = [d]+widths+[2]
    shapes = {key: list(shape) for i in range(len(sizes)-1)
              for key, shape in ((f"W{i+1}", (sizes[i], sizes[i+1])),
                                 (f"b{i+1}", (sizes[i+1],)))}
    source = {"kind": "deep_feature_source", "input_dim": d, "output_dim": 2,
              "params": _json(p), "hidden_widths": [h1, h2]}
    target = {"kind": "deep_relu", "input_dim": d, "output_dim": 2,
              "hidden_layers": len(widths), "hidden_widths": widths, "shapes": shapes}
    task = _base("repair", seed, level,
        "Repair the source by conditionally suppressing one SECOND-hidden-layer feature, selected by the "
        "one-hot selector. Compute predicate scores hidden1@predicate_weights; each score is an integer "
        "on the declared Boolean domain. Predicate i is true exactly when its score is >= thresholds[i]. "
        + ("Intervene when that predicate is true. " if predicates == 1 else
           f"Intervene when an odd number of the {predicates} predicates is true. ") +
        "At intervention inputs set only the selected hidden2 activation to zero before the unchanged source "
        "head; otherwise preserve the source output. Build the specified five-hidden-layer ReLU target. "
        "Hidden source units have arbitrary positive scales/order. All Boolean inputs are graded. "
        "Source probes return its output and both hidden activations from the same metered forward.",
        {"source": source}, target,
        {"predicate_weights": A[p1]/s1[:, None], "thresholds": thresholds, "selector": selector}, x)
    task["private"].update(y=y.tolist(), original_y=y_original.tolist(), trigger=trigger.tolist(),
        effect=effect, latent={"W1": w1.tolist(), "b1": b1.tolist(), "W2": w2.tolist(),
        "b2": b2.tolist(), "head": head.tolist(), "bias": bias.tolist(),
        "predicate_weights": A.tolist(), "thresholds": thresholds.tolist(), "chosen": chosen})
    return task


def generate(category, seed, level=1):
    if category not in CATEGORIES or type(level) is not int or level not in (0, 1, 2, 3, 4, 5):
        raise ValueError("unknown sequential category or level")
    rng = np.random.default_rng(seed)
    if category == "construct_fast":
        return _construct_fast(rng, int(seed), level)
    return (_construct if category == "construct" else _repair)(rng, int(seed), level)


def _construct_fast(rng, seed, level):
    """Same automaton family, compiled under a latency and width budget: ONE recurrent step per input symbol
    (length-1 steps after the initial encoding) and hidden width 2*states+length (standard: 2*length steps,
    3*states+2*length units)."""
    task = _construct(rng, seed, level)
    n = len(task["public"]["constants"]["initial"])
    t = task["public"]["target"]["input_dim"]
    h = 2*n+t
    shapes = {"U": [t, h], "c": [h], "W": [h, h], "b": [h], "V": [h, 1], "d": [1]}
    task["public"]["target"].update(hidden_dim=h, recurrence_steps=t-1, shapes=shapes)
    task["public"]["solution_shapes"] = shapes
    task["public"]["category"] = task["category"] = "construct_fast"
    task["id"] = task["id"].replace("construct_", "construct_fast_", 1)
    task["public"]["parameter_counts"]["target"] = int(sum(np.prod(v) for v in shapes.values()))
    task["public"]["description"] = (
        "Compile this freshly supplied finite-state program into the fixed tied recurrent ReLU architecture UNDER A "
        "LATENCY AND WIDTH BUDGET: the hidden width is exactly 2*states+length and the SAME recurrent W,b are applied "
        "exactly length-1 times after the initial encoding layer, i.e. one recurrent step per input symbol after the "
        "first (a standard compilation needs about two steps per symbol and more units). Read the input bits in "
        "coordinate order, starting from initial; a zero bit updates the row state vector by transition_zero and a one "
        "bit by transition_one. Return the final state's accept value. Transition rows and initial are one-hot; accept "
        "is binary. The fixed affine input encoding precedes trainable initialization. All binary words are graded, "
        "not only sampled examples. No state-layout or circuit construction is supplied.")
    return task


def public_task(task):
    return copy.deepcopy(task["public"])


def source_arrays(task):
    p = task["public"]
    result = {f"{name}_{key}": np.asarray(v, dtype=float)
              for name, spec in p["models"].items() for key, v in spec["params"].items()}
    result.update(_arr(p["constants"]))
    return result


def solution_shapes(task):
    return {k: tuple(v) for k, v in task["public"]["solution_shapes"].items()}


def from_solution(task, arrays):
    return {"params": _json(arrays)}


def validate_submission(task, submission):
    if not isinstance(submission, dict) or set(submission) != {"params"} or not isinstance(submission["params"], dict):
        raise ValueError("submission must contain only params")
    shapes = solution_shapes(task)
    if set(submission["params"]) != set(shapes):
        raise ValueError("incorrect parameter names")
    p = {}
    for k, s in shapes.items():
        value = np.asarray(submission["params"][k], dtype=float)
        if value.shape != s or not np.isfinite(value).all() or np.max(np.abs(value)) > 1e6:
            raise ValueError(f"invalid finite bounded array {k}, expected {s}")
        p[k] = value
    return p


def _target_forward(task, p, x):
    spec = task["public"]["target"]
    if spec["kind"] == "clocked_relu":
        c = _arr(task["public"]["constants"])
        h = np.maximum((x@c["encoding"]+c["offset"])@p["U"]+p["c"], 0)
        for _ in range(spec["recurrence_steps"]):
            h = np.maximum(h@p["W"]+p["b"], 0)
        return h@p["V"]+p["d"]
    h = x
    for i in range(1, spec["hidden_layers"]+1):
        h = np.maximum(h@p[f"W{i}"]+p[f"b{i}"], 0)
    i = spec["hidden_layers"]+1
    return h@p[f"W{i}"]+p[f"b{i}"]


def forward_query(task, model, x, submission=None):
    x = np.asarray(x, dtype=float)
    d = task["public"]["domain"]["input_dim"]
    if x.ndim != 2 or x.shape[1] != d or not np.isfinite(x).all():
        raise ValueError("finite input rows with the declared dimension required")
    if model not in task["public"]["query_models"]:
        raise ValueError("unknown query model")
    if model == "target":
        return _target_forward(task, validate_submission(task, submission), x).tolist()
    h1, h2, y = _source_hidden(_arr(task["public"]["models"]["source"]["params"]), x)
    return {"outputs": y.tolist(), "hidden1": h1.tolist(), "hidden2": h2.tolist()}


def oracle_recipe(task):
    """Compile only public constants/weights; never read private truth."""
    p, c = task["public"], task["category"]
    shapes = p["solution_shapes"]
    let, params = [], {}
    if c == "construct_fast":
        n = len(p["constants"]["initial"])
        t = p["target"]["input_dim"]
        h = 2*n+t
        let = [["sv", "np.linalg.svd(source['encoding'],full_matrices=False)"],
               ["inverse", "np.transpose(sv[2])@np.diag(1/sv[1])@np.transpose(sv[0])"],
               ["first", f"np.eye({t})[:,0:1]@source['initial'][None,:]"],
               ["M", f"np.concatenate((-first,first,np.eye({t})),axis=1)"],
               ["const", f"np.concatenate((source['initial'],np.zeros(({n+t},))))"],
               ["T0", "source['transition_zero']"], ["T1", "source['transition_one']"],
               ["pp", "np.concatenate((np.concatenate((T0,T0),axis=1),np.concatenate((T1,T1),axis=1)),axis=0)"],
               ["regrow", f"np.concatenate((-np.ones((1,{n})),np.ones((1,{n}))),axis=1)"],
               ["shift", f"np.eye({t},k=-1)"],
               ["top", f"np.concatenate((pp,np.zeros(({2*n},{t}))),axis=1)"],
               ["reg", f"np.concatenate((np.concatenate((np.zeros((1,{2*n})),regrow,np.zeros(({max(t-2,0)},{2*n}))),axis=0),shift),axis=1)"]]
        params = {"U": "inverse@M",
                  "c": "const-np.reshape(source['offset'][None,:]@inverse@M,(" + str(h) + ",))",
                  "W": "np.concatenate((top,reg),axis=0)",
                  "b": f"np.concatenate((np.zeros(({n},)),-np.ones(({n},)),np.zeros(({t},))))",
                  "V": f"np.concatenate((T0@source['accept'][:,None],T1@source['accept'][:,None],np.zeros(({t},1))),axis=0)",
                  "d": "np.zeros((1,))"}
        return {"format": "weight-transfer-v1", "let": let, "params": params}
    if c == "construct":
        n = len(p["constants"]["initial"])
        t = p["target"]["input_dim"]
        h = p["target"]["hidden_dim"]
        let = [["state", f"np.eye({h})[:,:{n}]"],
               ["zero", f"np.eye({h})[:,{n}:{2*n}]"],
               ["one", f"np.eye({h})[:,{2*n}:{3*n}]"],
               ["ra", f"np.eye({h})[:,{3*n}:{3*n+t}]"],
               ["rb", f"np.eye({h})[:,{3*n+t}:{h}]"],
               ["sv", "np.linalg.svd(source['encoding'],full_matrices=False)"],
               ["inverse", "np.transpose(sv[2])@np.diag(1/sv[1])@np.transpose(sv[0])"],
               ["decoder", "inverse@np.transpose(ra)"],
               ["bit0", f"ra[:,0:1]@np.ones((1,{n}))"]]
        params = {
            "U": "decoder",
            "c": f"np.reshape(source['initial'][None,:]@np.transpose(state),({h},))-np.reshape(source['offset'][None,:]@decoder,({h},))",
            "W": ("state@np.transpose(zero)+state@np.transpose(one)"
                  "+zero@source['transition_zero']@np.transpose(state)"
                  "+one@source['transition_one']@np.transpose(state)"
                  "-bit0@np.transpose(zero)+bit0@np.transpose(one)"
                  f"+ra@np.transpose(rb)+rb[:,1:]@np.transpose(ra[:,:{t-1}])"),
            "b": "-np.sum(one,axis=1)",
            "V": "state@source['accept'][:,None]",
            "d": "np.zeros((1,))",
        }
    else:
        model = p["models"]["source"]["params"]
        h1, h2 = len(model["b1"]), len(model["b2"])
        m = len(p["constants"]["thresholds"])
        cdim = 1 if m == 1 else m
        # parity of the predicate count n in 0..m: sum_j a_j relu(n-j), a_0=1, a_j=2(-1)^j (m=3 gives 1,-2,2)
        gate_matrix = ([[1]] if m == 1 else [[1, -1], [-1, 1]] if m == 2 else [[1]*m]*m)
        gate_bias = [0] if m == 1 else [0, 0] if m == 2 else [-j for j in range(m)]
        coefficients = [1] if m == 1 else [1, 1] if m == 2 else [1]+[2*(-1)**j for j in range(1, m)]
        let = [
            ["upper1", "np.maximum(source['source_b1']+np.sum(np.maximum(source['source_W1'],0),axis=0),0)"],
            ["upper2", f"np.maximum(source['source_b2']+np.reshape(upper1[None,:]@np.maximum(source['source_W2'],0),({h2},)),0)"],
            ["ablate", "upper2*source['selector']"],
        ]
        params = {
            "W1": "source['source_W1']", "b1": "source['source_b1']",
            "W2": "np.concatenate((source['source_W2'],source['predicate_weights'],source['predicate_weights']),axis=1)",
            "b2": "np.concatenate((source['source_b2'],1-source['thresholds'],-source['thresholds']))",
            "W3": f"np.concatenate((np.concatenate((np.eye({h2}),np.zeros(({h2},{m}))),axis=1),np.concatenate((np.zeros(({m},{h2})),np.eye({m})),axis=1),np.concatenate((np.zeros(({m},{h2})),-np.eye({m})),axis=1)),axis=0)",
            "b3": f"np.zeros(({h2+m},))",
            "W4": f"np.concatenate((np.concatenate((np.eye({h2}),np.zeros(({h2},{cdim}))),axis=1),np.concatenate((np.zeros(({m},{h2})),np.array({json.dumps(gate_matrix)})),axis=1)),axis=0)",
            "b4": f"np.concatenate((np.zeros(({h2},)),np.array({json.dumps(gate_bias)})))",
            "W5": f"np.concatenate((np.eye({h2}),-np.array({json.dumps(coefficients)})[:,None]*ablate[None,:]),axis=0)",
            "b5": f"np.zeros(({h2},))",
            "W6": "source['source_head']", "b6": "source['source_bias']",
        }
    return {"format": "weight-transfer-v1", "let": let, "params": params}


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    p = validate_submission(task, submission)
    x = np.asarray(task["private"]["x"])
    truth = np.asarray(task["private"]["y"])
    actual = _target_forward(task, p, x)
    errors = np.max(np.abs(actual-truth), axis=1)
    maximum = float(np.max(errors))
    result = {"category": task["category"], "level": task["level"], "valid": True,
              "success": maximum <= TOL, "maximum_absolute_error": maximum,
              "quality": float(np.mean(errors <= TOL)),
              "exact_input_fraction": float(np.mean(errors <= TOL)),
              "evaluation_inputs": len(x), "grading_scope": "exhaustive declared Boolean domain"}
    if task["category"] == "repair":
        mask = np.asarray(task["private"]["trigger"], dtype=bool)
        result.update(triggered_maximum_error=float(np.max(errors[mask])),
                      untriggered_maximum_error=float(np.max(errors[~mask])),
                      intervention_maximum_effect=task["private"]["effect"])
    else:
        result["classification_accuracy"] = float(np.mean((actual[:, 0] > .5) == truth[:, 0]))
    return result
