"""Read: reachable classes. Which r of the k classes can a ReLU classifier ever predict on its input box?

The source is a k-output ReLU network on [-1,1]^2; its predicted class is the argmax of the outputs. Exactly
num_reachable classes win on a region of positive area; the others are never the strict argmax anywhere.
The answer is a global property of the weights (no data distribution exists, so nothing can leak from data):
instances are shaped so that one reachable class wins only on a sliver that a dense grid misses, and one
unreachable class comes within a small margin of winning. Truth comes from exact polygon clipping of every
activation region (independent of the public certificate); the public reference recipe enumerates every
candidate vertex (activation-region lines, box edges and class-difference lines under every activation
pattern) in the participant tensor language. Instances whose certificate disagrees with exact clipping are
rejected at generation time.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

from . import geometry_tasks as G

CATEGORIES = ("reach",)
TOL = 1e-7
TIE = 1e-9
LEVELS = {0: ((2,), 4, 2), 1: ((2, 2), 6, 3), 2: ((2, 2, 2), 8, 4), 3: ((3, 3), 10, 5), 4: ((4, 4), 10, 5),
          5: ((3, 3, 3), 10, 5)}
FORWARDS = {"relu_stack_skip": "h=x; for i=1..depth: h=max(h@Wi+bi,0); y=h@Wo+bo+x@skip (y has one column per "
                               "class). The predicted class at x is argmax(y)."}
DESCRIPTION = (
    "The source network is a k-class classifier on the closed box [-1,1]^2: its prediction at x is the argmax of "
    "its k outputs. Only num_reachable of the k classes are ever predicted anywhere on the box: each of those is "
    "the argmax on a region of positive area, and every other class is never the argmax (it may come close). "
    "Return reachable (k,), with 1 for each reachable class and 0 otherwise, and witnesses (k,2): for every "
    "reachable class an input in the box at which that class attains the maximum output (ties on region "
    "boundaries are accepted); rows of unreachable classes are ignored. Some reachable classes win only on a "
    "tiny region and some unreachable classes miss by a small margin, so dense sampling does not certify the "
    "answer; read it from the weights.")


def _arr(p):
    return G._arr(p)


def _json(p):
    return G._json(p)


def _class_affines(spec):
    """Activation regions (shared by all classes) and each region's (k,3) output affine map WITHOUT output bias."""
    p = _arr(spec["params"])
    k = p["bo"].size
    per = []
    for c in range(k):
        q = dict(p)
        q["Wo"], q["skip"], q["bo"] = p["Wo"][:, [c]], p["skip"][:, [c]], np.zeros(1)
        per.append(G._regions(spec, _json(q)))
    return [{"polygon": r["polygon"], "affine": np.stack([per[c][i]["affine"] for c in range(k)])}
            for i, r in enumerate(per[0])]


def _areas(regions, bo):
    """Exact area on which each class is (weakly) the argmax for output bias bo, by clipping every region."""
    k = len(bo)
    out = np.zeros(k)
    for r in regions:
        A = r["affine"].copy()
        A[:, 2] += bo
        for c in range(k):
            poly = r["polygon"]
            for j in range(k):
                if j == c or not len(poly):
                    continue
                poly = G._clip(poly, A[j, :2]-A[c, :2], float(A[c, 2]-A[j, 2]))
            out[c] += G._area(poly)
    return out


def _with_bias(spec, bo):
    s = copy.deepcopy(spec)
    p = _arr(s["params"])
    p["bo"] = np.asarray(bo, dtype=float)
    s["params"] = _json(p)
    return s


def _margins(spec, grid):
    y = G._forward(spec, spec["params"], grid)
    k = y.shape[1]
    out = np.empty(k)
    for c in range(k):
        out[c] = float(np.max(y[:, c]-np.max(np.delete(y, c, axis=1), axis=1)))
    return out


def _random_classifier(rng, widths, k):
    for _ in range(400):
        base = G._random_model(rng, widths)
        if not G._relevant(base):
            continue
        p = _arr(base["params"])
        p["Wo"] = rng.uniform(-1.4, 1.4, (widths[-1], k))
        p["skip"] = rng.uniform(-.8, .8, (2, k))
        p["bo"] = rng.uniform(-.3, .3, k)
        spec = dict(base, output_dim=k, params=_json(p))
        return spec
    raise RuntimeError("could not construct a relevant classifier body")


def _threshold(regions, bo, c, lo, hi, iters=48):
    """Bias of class c at which its winning area becomes positive: area 0 at lo, positive at hi."""
    for _ in range(iters):
        mid = (lo+hi)/2
        b = bo.copy(); b[c] = mid
        if _areas(regions, b)[c] > 1e-12:
            hi = mid
        else:
            lo = mid
    return lo, hi


def _shape_instance(rng, widths, k, r, grid):
    spec = _random_classifier(rng, widths, k)
    regions = _class_affines(spec)
    bo = _arr(spec["params"])["bo"].copy()
    for _ in range(80):  # bias moves until exactly r classes are reachable
        reach = _areas(regions, bo) > 1e-12
        n = int(reach.sum())
        if n == r:
            break
        m = _margins(_with_bias(spec, bo), grid)
        if n > r:
            c = min(np.flatnonzero(reach), key=lambda j: m[j])
            bo[c] -= max(m[c], 0)+rng.uniform(.05, .3)
        else:
            c = max(np.flatnonzero(~reach), key=lambda j: m[j])
            bo[c] += -m[c]+rng.uniform(.05, .3)
    else:
        return None
    reach = _areas(regions, bo) > 1e-12
    # Near miss: raise one unreachable class to just below its reachability threshold.
    u = int(rng.choice(np.flatnonzero(~reach)))
    m = _margins(_with_bias(spec, bo), grid)
    hi = bo[u]-m[u]+.05
    b = bo.copy(); b[u] = hi
    if _areas(regions, b)[u] <= 1e-12:
        return None
    lo, hi = _threshold(regions, bo, u, bo[u], hi)
    bo[u] = lo-rng.uniform(.002, .01)
    # Sliver: lower one reachable class until it wins only on a tiny region.
    reach = _areas(regions, bo) > 1e-12
    t = int(rng.choice(np.flatnonzero(reach)))
    m = _margins(_with_bias(spec, bo), grid)
    lo = bo[t]-m[t]-.5
    b = bo.copy(); b[t] = lo
    if _areas(regions, b)[t] > 1e-12:
        return None
    lo, hi = _threshold(regions, bo, t, lo, bo[t])
    target = 10**rng.uniform(-7.5, -5.5)
    a_, b_ = hi, hi+.05
    for _ in range(48):
        mid = (a_+b_)/2
        bb = bo.copy(); bb[t] = mid
        if _areas(regions, bb)[t] > target:
            b_ = mid
        else:
            a_ = mid
    bo[t] = b_
    areas = _areas(regions, bo)
    reach = areas > 1e-12
    if int(reach.sum()) != r or not reach[t] or reach[u] or not 1e-8 < areas[t] < 2e-5:
        return None
    spec = _with_bias(spec, bo)
    m = _margins(spec, grid)
    if not -.012 < m[u] < 0:
        return None
    return spec, areas, t, u


def generate(category, seed, level=1):
    if category not in CATEGORIES or level not in LEVELS:
        raise ValueError("reach requires level 0-5")
    rng = np.random.default_rng(int(seed))
    widths, k, r = LEVELS[level]
    lin = np.linspace(-1, 1, 1001)
    grid = np.stack(np.meshgrid(lin, lin), axis=-1).reshape(-1, 2)  # final check: the sliver must defeat this grid
    coarse = np.stack(np.meshgrid(*(np.linspace(-1, 1, 201),)*2), axis=-1).reshape(-1, 2)  # heuristic margins only
    for attempt in range(60):
        shaped = _shape_instance(rng, widths, k, r, coarse)
        if shaped is None:
            continue
        spec, areas, t, u = shaped
        y = G._forward(spec, spec["params"], grid)
        grid_found = sorted(set(int(c) for c in np.argmax(y, axis=1)))
        if t in grid_found:
            continue  # the sliver must defeat a 1001x1001 grid
        reach = (areas > 1e-12).astype(float)
        public = {"category": category, "level": level, "description": DESCRIPTION, "models": {"source": spec},
                  "target": None, "constants": {"num_reachable": [float(r)]},
                  "solution_shapes": {"reachable": [k], "witnesses": [k, 2]}, "query_models": ["source"],
                  "domain": {"input_dim": 2, "lower": -1., "upper": 1.}, "forward_definitions": FORWARDS,
                  "success_tolerance": TOL,
                  "parameter_counts": {"source": sum(np.asarray(v).size for v in spec["params"].values()), "target": 0}}
        task = {"id": f"reach_geometry_l{level}_s{seed}", "category": category, "level": level, "public": public,
                "private": {"instance_seed": int(seed), "generation_attempts": attempt+1, "reachable": reach.tolist(),
                            "areas": areas.tolist(), "sliver_class": t, "near_miss_class": u,
                            "grid_1001_found": grid_found}}
        if _oracle_passes(task):
            return task
    raise RuntimeError("could not construct a reach instance whose public certificate is exact")


def public_task(task):
    return copy.deepcopy(task["public"])


def source_arrays(task):
    out = {f"source_{k}": np.asarray(v, dtype=np.float64) for k, v in task["public"]["models"]["source"]["params"].items()}
    out["num_reachable"] = np.asarray(task["public"]["constants"]["num_reachable"], dtype=np.float64)
    return out


def solution_shapes(task):
    return {k: tuple(v) for k, v in task["public"]["solution_shapes"].items()}


def from_solution(task, arrays):
    return _json(arrays)


def validate_submission(task, submission):
    shapes = solution_shapes(task)
    if not isinstance(submission, dict) or set(submission) != set(shapes):
        raise ValueError("submission must contain exactly reachable and witnesses")
    out = {}
    for key, shape in shapes.items():
        a = np.asarray(submission[key], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"invalid {key}, expected {shape}")
        out[key] = a
    if not np.all((out["reachable"] == 0) | (out["reachable"] == 1)):
        raise ValueError("reachable must be 0/1")
    return out


def forward_query(task, model, x, submission=None):
    if model != "source":
        raise ValueError("unknown model")
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("inputs must be rows of two coordinates")
    spec = task["public"]["models"]["source"]
    return G._forward(spec, spec["params"], x).tolist()


def validate_forward_inputs(task, inputs):
    x = np.asarray(inputs, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("inputs must be rows of two coordinates")
    return x


def oracle_recipe(task):
    pub = task["public"]
    spec = pub["models"]["source"]
    widths = spec["widths"]
    total = sum(widths)
    count = 2**total
    k = len(spec["params"]["bo"])
    cpairs = list(itertools.combinations(range(k), 2))
    P = len(cpairs)
    nl = total+4+P
    pairs = list(itertools.combinations(range(nl), 2))
    pc = len(pairs)
    let = [["bits", f"(np.arange({count})[:,None]//(2**np.arange({total})[None,:]))%2"],
           ["x0", f"np.tile(np.array([[1,0]]),({count},1))"], ["y0", f"np.tile(np.array([[0,1]]),({count},1))"],
           ["c0", f"np.zeros(({count},2))"]]
    zx, zy, zc, cur = [], [], [], 0
    for i, w in enumerate(widths, 1):
        let += [[f"z{i}x", f"x{i-1}@source['source_W{i}']"], [f"z{i}y", f"y{i-1}@source['source_W{i}']"],
                [f"z{i}c", f"c{i-1}@source['source_W{i}']+source['source_b{i}'][None,:]"]]
        for s in "xyc":
            let.append([f"{s}{i}", f"z{i}{s}*bits[:,{cur}:{cur+w}]"])
        zx.append(f"z{i}x"); zy.append(f"z{i}y"); zc.append(f"z{i}c")
        cur += w
    d = len(widths)
    D = np.zeros((k, P))
    for j, (a, b) in enumerate(cpairs):
        D[a, j], D[b, j] = 1, -1
    let += [["outx", f"x{d}@source['source_Wo']+source['source_skip'][0:1,:]"],
            ["outy", f"y{d}@source['source_Wo']+source['source_skip'][1:2,:]"],
            ["outc", f"c{d}@source['source_Wo']+source['source_bo'][None,:]"],
            ["dmat", f"np.array({D.tolist()!r})"]]
    cat = lambda xs: "np.concatenate((" + ",".join(xs) + ("," if len(xs) == 1 else "") + "),axis=1)"
    let += [["cx", f"np.concatenate(({cat(zx)}*(1-2*bits),np.tile(np.array([[1,-1,0,0]]),({count},1))),axis=1)"],
            ["cy", f"np.concatenate(({cat(zy)}*(1-2*bits),np.tile(np.array([[0,0,1,-1]]),({count},1))),axis=1)"],
            ["rhs", f"np.concatenate((-{cat(zc)}*(1-2*bits),np.ones(({count},4))),axis=1)"],
            ["lx", "np.concatenate((cx,outx@dmat),axis=1)"], ["ly", "np.concatenate((cy,outy@dmat),axis=1)"],
            ["lr", "np.concatenate((rhs,-(outc@dmat)),axis=1)"],
            ["selu", f"1.0*(np.array({[p[0] for p in pairs]!r})[:,None]==np.arange({nl})[None,:])"],
            ["selv", f"1.0*(np.array({[p[1] for p in pairs]!r})[:,None]==np.arange({nl})[None,:])"]]
    for pre, sel in (("u", "selu"), ("v", "selv")):
        for s, mat in (("x", "lx"), ("y", "ly"), ("r", "lr")):
            let.append([pre+s, f"{mat}@np.transpose({sel})"])
    let += [["det", "ux*vy-uy*vx"], ["safe", "np.where(np.abs(det)>1e-12,det,1)"],
            ["px", "(ur*vy-uy*vr)/safe"], ["py", "(ux*vr-ur*vx)/safe"]]
    feas = "1.0*(np.abs(det)>1e-12)" + "".join(
        f"*(cx[:,{j}:{j+1}]*px+cy[:,{j}:{j+1}]*py<=rhs[:,{j}:{j+1}]+1e-9)" for j in range(total+4))
    let.append(["feasible", feas])
    score = lambda c: f"(outx[:,{c}:{c+1}]*px+outy[:,{c}:{c+1}]*py+outc[:,{c}:{c+1}])"
    best = score(0)
    for c in range(1, k):
        best = f"np.maximum({best},{score(c)})"
    let.append(["top", best])
    reach, wx, wy = [], [], []
    for c in range(k):
        let += [[f"w{c}", f"feasible*({score(c)}>=top-{TIE})"],
                [f"r{c}", f"np.sum(w{c},axis=1)>0"],
                [f"ri{c}", f"np.min(np.where(r{c},np.arange({count}),{count}))"],
                [f"rp{c}", f"r{c}*(np.arange({count})==ri{c})"],
                [f"q{c}", f"np.sum(w{c}*rp{c}[:,None],axis=0)>0"],
                [f"qi{c}", f"np.min(np.where(q{c},np.arange({pc}),{pc}))"],
                [f"pk{c}", f"rp{c}[:,None]*(q{c}*(np.arange({pc})==qi{c}))[None,:]"]]
        reach.append(f"1.0*(np.sum(w{c})>0)")
        wx.append(f"np.sum(pk{c}*px)")
        wy.append(f"np.sum(pk{c}*py)")
    params = {"reachable": "np.array([" + ",".join(reach) + "])",
              "witnesses": "np.transpose(np.array([[" + ",".join(wx) + "],[" + ",".join(wy) + "]]))"}
    return {"format": "weight-transfer-v1", "let": let, "params": params}


def _oracle_passes(task):
    from .protocol import evaluate_construction
    try:
        sub = from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))
        return bool(evaluate(task, sub)["success"])
    except Exception:
        return False


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    sub = validate_submission(task, submission)
    truth = np.asarray(task["private"]["reachable"], dtype=float)
    spec = task["public"]["models"]["source"]
    decided = bool(np.array_equal(sub["reachable"], truth))
    witness_ok = []
    for c in np.flatnonzero(truth == 1):
        w = sub["witnesses"][c]
        inside = bool(np.all(np.abs(w) <= 1+1e-9))
        y = np.asarray(G._forward(spec, spec["params"], np.clip(w, -1, 1)[None, :]))[0]
        witness_ok.append(inside and bool(y[c] >= np.max(y)-TOL))
    success = decided and all(witness_ok)
    return {"category": "reach", "level": task["level"], "valid": True, "success": success,
            "reachable_correct": decided, "witnesses_correct": int(sum(witness_ok)), "reachable_true": int(truth.sum()),
            "classes": int(len(truth)), "grading_scope": "exact: reachable set vs polygon-clipping truth; witnesses checked by forward pass"}
