"""Compress (domain-aware): remove hidden units that are ALWAYS ACTIVE or NEVER ACTIVE on the input box.

The source is a two-hidden-layer ReLU network with raw-input and first-hidden skips on [-1,1]^2. Besides its
genuinely nonlinear units it contains first- and second-layer units whose pre-activation never changes sign on
the box: always-active units are affine there (their effect must be folded into skip connections) and dead units
contribute nothing. The target has exactly the genuinely nonlinear widths, so every such unit must be found.
First-layer ranges follow from l1 bounds, but at least one second-layer unit's interval (IBP) bound straddles
zero although its exact range does not: certifying it needs the exact extremes of a piecewise-linear function
over the box (a Read problem), then exact folding and compaction. Grading is functional on corners, all
first-layer arrangement vertices and 8192 random inputs.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

CATEGORIES = ("compress_domain",)
TOL = 1e-7
LEVELS = {1: (3, 2, 1, 0, 1, 0), 2: (4, 3, 1, 1, 1, 1), 3: (5, 4, 1, 1, 1, 1), 4: (6, 5, 2, 1, 2, 1),
          5: (7, 6, 2, 2, 2, 2)}  # k1, k2, always-active1, dead1, always-active2, dead2
FORWARDS = {"deep_skip_relu": "h1=maximum(x@W1+b1,0); h2=maximum(h1@W2+x@R2+b2,0); y=h2@W3+h1@H3+x@R3+b3"}
DESCRIPTION = (
    "Compress the source two-hidden-layer network into the specified smaller architecture of the same form "
    "(widths k1,k2, with raw-input skip R2 into the second layer and skips H3,R3 into the output) while preserving "
    "its input-output function EXACTLY on the box [-1,1]^2. The source's extra hidden units are not duplicates: "
    "each is a unit whose pre-activation never changes sign on the box (always active, hence affine there, or "
    "never active). The target widths are exactly the number of units that genuinely switch on the box. Whether a "
    "second-layer unit switches must be decided from its exact range over the box; interval bounds can be too "
    "loose. Return a reusable recipe that reads the source weights.")


def _arr(p):
    return {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}


def _json(p):
    return {k: np.asarray(v).tolist() for k, v in p.items()}


def forward(p, x):
    p, x = _arr(p), np.asarray(x, dtype=float)
    h1 = np.maximum(x@p["W1"]+p["b1"], 0)
    h2 = np.maximum(h1@p["W2"]+x@p["R2"]+p["b2"], 0)
    return h2@p["W3"]+h1@p["H3"]+x@p["R3"]+p["b3"]


def _vertices(W1, b1):
    """Box corners and every intersection of two lines among first-layer zero lines and box edges, inside the box."""
    lines = [(W1[0, j], W1[1, j], -b1[j]) for j in range(W1.shape[1])]
    lines += [(1., 0., 1.), (1., 0., -1.), (0., 1., 1.), (0., 1., -1.)]
    pts = [np.array(c) for c in itertools.product((-1., 1.), repeat=2)]
    for (a1, c1, r1), (a2, c2, r2) in itertools.combinations(lines, 2):
        det = a1*c2-c1*a2
        if abs(det) < 1e-12:
            continue
        p = np.array([(r1*c2-c1*r2)/det, (a1*r2-r1*a2)/det])
        if np.all(np.abs(p) <= 1+1e-12):
            pts.append(np.clip(p, -1, 1))
    return np.array(pts)


def _pre2(p, x):
    h1 = np.maximum(x@p["W1"]+p["b1"], 0)
    return h1@p["W2"]+x@p["R2"]+p["b2"]


def _ibp2(p):
    s1 = np.abs(p["W1"]).sum(axis=0)
    lo1, hi1 = np.maximum(p["b1"]-s1, 0), np.maximum(p["b1"]+s1, 0)
    W2p, W2n = np.maximum(p["W2"], 0), np.minimum(p["W2"], 0)
    r = np.abs(p["R2"]).sum(axis=0)
    return lo1@W2p+hi1@W2n-r+p["b2"], hi1@W2p+lo1@W2n+r+p["b2"]


def _rnd(rng, shape, scale):
    return rng.uniform(-scale, scale, shape)


def generate(category, seed, level=3):
    if category not in CATEGORIES or level not in LEVELS:
        raise ValueError("compress_domain requires level 1-5")
    rng = np.random.default_rng(int(seed))
    k1, k2, a1, z1, a2, z2 = LEVELS[level]
    for attempt in range(4000):
        h1, h2 = k1+a1+z1, k2+a2+z2
        W1 = rng.uniform(-1.2, 1.2, (2, h1))
        s1 = np.abs(W1).sum(axis=0)
        kinds1 = ["k"]*k1+["a"]*a1+["z"]*z1
        b1 = np.array([rng.uniform(-.6, .6)*s - 0 if t == "k" else (s+rng.uniform(.05, .4) if t == "a" else -s-rng.uniform(.05, .4))
                       for t, s in zip(kinds1, s1)])
        p = {"W1": W1, "b1": b1, "W2": _rnd(rng, (h1, h2), 1.), "R2": _rnd(rng, (2, h2), .5), "b2": np.zeros(h2),
             "W3": _rnd(rng, (h2, 2), 1.), "H3": _rnd(rng, (h1, 2), .6), "R3": _rnd(rng, (2, 2), .4), "b3": _rnd(rng, (2,), .3)}
        V = _vertices(W1, b1)
        raw = _pre2(p, V)  # with b2 = 0
        lo, hi = raw.min(axis=0), raw.max(axis=0)
        kinds2 = ["k"]*k2+["a"]*a2+["z"]*z2
        b2 = np.empty(h2)
        for j, t in enumerate(kinds2):
            if t == "k":
                b2[j] = -rng.uniform(lo[j]+.25*(hi[j]-lo[j]), hi[j]-.25*(hi[j]-lo[j]))
            elif t == "a":
                b2[j] = -lo[j]+rng.uniform(.01, .08)   # barely always active: IBP cannot certify it
            else:
                b2[j] = -hi[j]-rng.uniform(.01, .08)
        p["b2"] = b2
        ilo, ihi = _ibp2(p)
        pre = _pre2(p, V)
        exact_lo, exact_hi = pre.min(axis=0), pre.max(axis=0)
        loose = [j for j, t in enumerate(kinds2) if t in "az" and ilo[j] < 0 < ihi[j]]
        crossing_ok = all(exact_lo[j] < -.05 and exact_hi[j] > .05 for j, t in enumerate(kinds2) if t == "k")
        if not (loose and crossing_ok):
            continue
        # every genuinely switching unit must matter for the function
        grid = np.concatenate((V, rng.uniform(-1, 1, (2048, 2))))
        y = forward(p, grid)
        relevant = True
        for name, idx in (("W3", [j for j, t in enumerate(kinds2) if t == "k"]),):
            for j in idx:
                q = {k: v.copy() for k, v in p.items()}
                q[name][j] = 0
                relevant &= float(np.max(np.abs(forward(q, grid)-y))) > .02
        for j in (j for j, t in enumerate(kinds1) if t == "k"):
            q = {k: v.copy() for k, v in p.items()}
            q["W2"][j] = 0; q["H3"][j] = 0
            relevant &= float(np.max(np.abs(forward(q, grid)-y))) > .02
        if relevant:
            break
    else:
        raise RuntimeError("could not construct a domain-compressible network")
    o1, o2 = rng.permutation(h1), rng.permutation(h2)
    src = {"W1": p["W1"][:, o1], "b1": p["b1"][o1], "W2": p["W2"][o1][:, o2], "R2": p["R2"][:, o2], "b2": p["b2"][o2],
           "W3": p["W3"][o2], "H3": p["H3"][o1], "R3": p["R3"], "b3": p["b3"]}
    shapes = {"W1": (2, k1), "b1": (k1,), "W2": (k1, k2), "R2": (2, k2), "b2": (k2,), "W3": (k2, 2), "H3": (k1, 2),
              "R3": (2, 2), "b3": (2,)}
    target = {"kind": "deep_skip_relu", "input_dim": 2, "output_dim": 2, "widths": [k1, k2],
              "shapes": {k: list(v) for k, v in shapes.items()}}
    V = _vertices(src["W1"], src["b1"])
    x = np.concatenate((V, rng.uniform(-1, 1, (8192, 2))))
    public = {"category": category, "level": level, "description": DESCRIPTION,
              "models": {"source": {"kind": "deep_skip_relu", "input_dim": 2, "output_dim": 2, "widths": [h1, h2],
                                    "params": _json(src)}},
              "target": target, "constants": {}, "solution_shapes": {k: list(v) for k, v in shapes.items()},
              "query_models": ["source", "target"], "domain": {"input_dim": 2, "lower": -1., "upper": 1.},
              "forward_definitions": copy.deepcopy(FORWARDS), "success_tolerance": TOL,
              "parameter_counts": {"source": int(sum(np.asarray(v).size for v in src.values())),
                                   "target": int(sum(np.prod(v) for v in shapes.values()))}}
    return {"id": f"compress_domain_l{level}_s{seed}", "category": category, "level": level, "public": public,
            "private": {"instance_seed": int(seed), "generation_attempts": attempt+1, "x": x.tolist(),
                        "y": forward(src, x).tolist(), "ibp_loose_units": len(loose)}}


def public_task(task):
    return copy.deepcopy(task["public"])


def source_arrays(task):
    return {f"source_{k}": np.asarray(v, dtype=np.float64) for k, v in task["public"]["models"]["source"]["params"].items()}


def solution_shapes(task):
    return {k: tuple(v) for k, v in task["public"]["solution_shapes"].items()}


def from_solution(task, arrays):
    return {"params": _json(arrays)}


def validate_submission(task, submission):
    if not isinstance(submission, dict) or set(submission) != {"params"} or not isinstance(submission["params"], dict):
        raise ValueError("expected only params")
    shapes = solution_shapes(task)
    if set(submission["params"]) != set(shapes):
        raise ValueError("solution names differ from declared shapes")
    out = {}
    for k, shape in shapes.items():
        a = np.asarray(submission["params"][k], dtype=float)
        if a.shape != shape or not np.isfinite(a).all() or np.max(np.abs(a), initial=0) > 1e7:
            raise ValueError(f"invalid array {k}, expected {shape}")
        out[k] = a
    return out


def forward_query(task, model, x, submission=None):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("inputs must be rows of two coordinates")
    if model == "target":
        if submission is None:
            raise ValueError("target needs proposed solution")
        return forward(validate_submission(task, submission), x).tolist()
    if model != "source":
        raise ValueError("unknown model")
    return forward(task["public"]["models"]["source"]["params"], x).tolist()


def validate_forward_inputs(task, inputs):
    x = np.asarray(inputs, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("inputs must be rows of two coordinates")
    return x


def oracle_recipe(task):
    src = task["public"]["models"]["source"]
    h1, h2 = src["widths"]
    k1, k2 = task["public"]["target"]["widths"]
    P = 2**h1
    m = h1+4
    pairs = list(itertools.combinations(range(m), 2))
    pc = len(pairs)
    let = [["s1", "np.sum(np.abs(source['source_W1']),axis=0)"],
           ["act1", "1.0*(source['source_b1']-s1>=0)"], ["dead1", "1.0*(source['source_b1']+s1<=0)"],
           ["keep1", "1.0-act1-dead1"],
           ["bits", f"(np.arange({P})[:,None]//(2**np.arange({h1})[None,:]))%2"],
           ["cx", f"np.concatenate((source['source_W1'][0:1,:]*(1-2*bits),np.tile(np.array([[1.,-1.,0.,0.]]),({P},1))),axis=1)"],
           ["cy", f"np.concatenate((source['source_W1'][1:2,:]*(1-2*bits),np.tile(np.array([[0.,0.,1.,-1.]]),({P},1))),axis=1)"],
           ["cr", f"np.concatenate((-source['source_b1'][None,:]*(1-2*bits),np.ones(({P},4))),axis=1)"],
           ["su", f"1.0*(np.array({[q[0] for q in pairs]!r})[:,None]==np.arange({m})[None,:])"],
           ["sv", f"1.0*(np.array({[q[1] for q in pairs]!r})[:,None]==np.arange({m})[None,:])"],
           ["ux", "cx@np.transpose(su)"], ["uy", "cy@np.transpose(su)"], ["ur", "cr@np.transpose(su)"],
           ["vx", "cx@np.transpose(sv)"], ["vy", "cy@np.transpose(sv)"], ["vr", "cr@np.transpose(sv)"],
           ["det", "ux*vy-uy*vx"], ["safe", "np.where(np.abs(det)>1e-12,det,1)"],
           ["px", "(ur*vy-uy*vr)/safe"], ["py", "(ux*vr-ur*vx)/safe"]]
    feas = "1.0*(np.abs(det)>1e-12)" + "".join(f"*(cx[:,{j}:{j+1}]*px+cy[:,{j}:{j+1}]*py<=cr[:,{j}:{j+1}]+1e-9)" for j in range(m))
    let.append(["feas", feas])
    for j in range(h1):
        let.append([f"h{j}", f"bits[:,{j}:{j+1}]*(px*source['source_W1'][0,{j}]+py*source['source_W1'][1,{j}]+source['source_b1'][{j}])"])
    lo, hi = [], []
    for k in range(h2):
        pre = "+".join(f"h{j}*source['source_W2'][{j},{k}]" for j in range(h1))
        pre += f"+px*source['source_R2'][0,{k}]+py*source['source_R2'][1,{k}]+source['source_b2'][{k}]"
        let += [[f"q{k}", pre]]
        lo.append(f"np.min(np.where(feas>0,q{k},1e9))")
        hi.append(f"np.max(np.where(feas>0,q{k},-1e9))")
    let += [["lo2", "np.array([" + ",".join(lo) + "])"], ["hi2", "np.array([" + ",".join(hi) + "])"],
            ["act2", "1.0*(lo2>=0)"], ["dead2", "1.0*(hi2<=0)"], ["keep2", "1.0-act2-dead2"],
            ["pos1", f"np.reshape(np.reshape(keep1,(1,{h1}))@(1.0*(np.arange({h1})[:,None]<=np.arange({h1})[None,:])),({h1},))-1"],
            ["sel1", f"keep1[:,None]*(pos1[:,None]==np.arange({k1})[None,:])"],
            ["pos2", f"np.reshape(np.reshape(keep2,(1,{h2}))@(1.0*(np.arange({h2})[:,None]<=np.arange({h2})[None,:])),({h2},))-1"],
            ["sel2", f"keep2[:,None]*(pos2[:,None]==np.arange({k2})[None,:])"],
            ["H3f", "source['source_H3']+source['source_W2']@(act2[:,None]*source['source_W3'])"],
            ["R3f", "source['source_R3']+source['source_R2']@(act2[:,None]*source['source_W3'])"],
            ["b3f", f"source['source_b3']+np.reshape(np.reshape(source['source_b2']*act2,(1,{h2}))@source['source_W3'],(2,))"],
            ["lin1", "source['source_W1']*act1[None,:]"], ["linb1", f"np.reshape(source['source_b1']*act1,(1,{h1}))"]]
    params = {"W1": "source['source_W1']@sel1", "b1": f"np.reshape(np.reshape(source['source_b1'],(1,{h1}))@sel1,({k1},))",
              "W2": "np.transpose(sel1)@source['source_W2']@sel2",
              "R2": "(source['source_R2']+lin1@source['source_W2'])@sel2",
              "b2": f"np.reshape((np.reshape(source['source_b2'],(1,{h2}))+linb1@source['source_W2'])@sel2,({k2},))",
              "W3": "np.transpose(sel2)@source['source_W3']", "H3": "np.transpose(sel1)@H3f",
              "R3": "R3f+lin1@H3f", "b3": "b3f+np.reshape(linb1@H3f,(2,))"}
    return {"format": "weight-transfer-v1", "let": let, "params": params}


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    p = validate_submission(task, submission)
    x = np.asarray(task["private"]["x"])
    y = np.asarray(task["private"]["y"])
    err = float(np.max(np.abs(forward(p, x)-y)))
    return {"category": "compress_domain", "level": task["level"], "valid": True, "success": err <= TOL,
            "maximum_error": err, "evaluation_inputs": len(x),
            "grading_scope": "corners, all first-layer arrangement vertices and 8192 random box inputs"}
