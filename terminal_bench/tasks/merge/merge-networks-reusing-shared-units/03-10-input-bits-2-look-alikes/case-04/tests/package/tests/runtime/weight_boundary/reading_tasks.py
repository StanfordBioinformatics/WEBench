"""Read extension on the 2-D ReLU geometry family: inversion, Lipschitz constant and monotonicity.

The source networks, relevance filter and independent polygon grader come from geometry_tasks. The public
oracle recipe reuses geometry's activation-pattern vertex enumeration (every candidate vertex of every
pattern, with a feasibility test) and appends a task-specific selection, so it is a pure weight-space
certificate in the participant tensor language. Instances whose public certificate disagrees with the
independent grader (degenerate patterns) are rejected at generation time.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

from . import geometry_tasks as G

CATEGORIES = ("invert", "lipschitz", "monotone")
TOL = 1e-7
FORWARDS = G.FORWARDS
DESCRIPTIONS = {
    "invert": "Read the complete nonlinear source function from its weights and INVERT it: return a witness input in the closed box [-1,1]^2 at which the source output equals the public constant target_value (within tolerance). The target lies strictly inside the function's range on the box, so a solution exists; sampled grids do not certify attainment, the witness output is checked exactly.",
    "lipschitz": "Read the source function from its weights and return its exact Lipschitz constant on the closed box [-1,1]^2 with respect to the Euclidean norm (the largest gradient norm over the activation regions of positive area), together with a witness input lying in a region that attains it. A sampled finite-difference estimate is not a certificate.",
    "monotone": "Read the source function from its weights and decide whether it is monotone nondecreasing in the FIRST input coordinate everywhere on the closed box [-1,1]^2. Return monotone (1 if monotone, else 0), min_slope (the exact minimum over the activation regions of positive area of the partial derivative with respect to the first coordinate) and a witness input lying in a region that attains that minimum. The decision and the minimum must hold globally, not on a sample.",
}


def _arr(p):
    return G._arr(p)


def _json(p):
    return G._json(p)


def _vertex_pairs(total):
    return list(itertools.combinations(range(total+4), 2))


def _base_lets(spec):
    """geometry's public vertex enumeration for one model, truncated after the feasibility test."""
    shim = {"public": {"models": {"source": spec}, "category": "read"}}
    let = G.oracle_recipe(shim)["let"]
    idx = next(i for i, (name, _) in enumerate(let) if name == "feasible")
    total = sum(spec["widths"])
    return let[:idx+1], 2**total, len(_vertex_pairs(total))


def _first_lets(mask, n, prefix):
    """lets selecting the first true entry of a flat boolean vector `mask` of length n."""
    return [[prefix+"idx", f"np.min(np.where({mask},np.arange({n}),{n}))"],
            [prefix+"pick", f"{mask}*(np.arange({n})=={prefix}idx)"]]


def _positive_regions(spec):
    return [r for r in G._regions(spec, spec["params"]) if G._area(r["polygon"]) > 1e-12]


def _containing(regions, x, fx):
    """Regions whose affine map reproduces the function value at x (x lies in them or on their boundary)."""
    return [r for r in regions if abs(float(x@r["affine"][:2]+r["affine"][2])-fx) <= 1e-9]


def _truth(category, spec, constants):
    regions = _positive_regions(spec)
    if category == "lipschitz":
        return max(float(np.hypot(*r["affine"][:2])) for r in regions)
    if category == "monotone":
        return all(r["affine"][0] >= -1e-9 for r in regions)
    return None


def _public(category, level, spec, constants, shapes, seed, rng, extra_private):
    public = {"category": category, "level": level, "description": DESCRIPTIONS[category],
              "models": {"source": spec}, "target": None, "constants": _json(constants),
              "solution_shapes": {k: list(v) for k, v in shapes.items()},
              "query_models": ["source"], "domain": {"input_dim": 2, "lower": -1., "upper": 1.},
              "forward_definitions": FORWARDS, "success_tolerance": TOL,
              "parameter_counts": {"source": sum(np.asarray(v).size for v in spec["params"].values()), "target": 0}}
    return {"id": f"{category}_geometry_l{level}_s{seed}", "category": category, "level": level,
            "public": public, "private": {"instance_seed": int(seed), "x": rng.uniform(-1, 1, (257, 2)).tolist(), **extra_private}}


def _oracle_passes(task):
    from .protocol import evaluate_construction
    try:
        sub = from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))
        return bool(evaluate(task, sub)["success"])
    except Exception:
        return False


def _monotone_model(rng, widths):
    """A relevant model that is monotone nondecreasing in x1 by construction (nonnegative x1 paths)."""
    for _ in range(4000):
        spec = G._random_model(rng, widths)
        p = _arr(spec["params"])
        p["W1"][0, :] = np.abs(p["W1"][0, :])
        for i in range(2, spec["depth"]+1):
            p[f"W{i}"] = np.abs(p[f"W{i}"])
        p["Wo"] = np.abs(p["Wo"])
        p["skip"][0] = abs(p["skip"][0])
        spec["params"] = _json(p)
        if G._relevant(spec):
            return spec
    raise RuntimeError("could not construct a relevant monotone model")


def generate(category, seed, level=1):
    if category not in CATEGORIES or level not in (0, 1, 2, 3, 4, 5):
        raise ValueError("reading tasks require invert/lipschitz/monotone and level 0, 1 or 2")
    rng = np.random.default_rng(int(seed))
    widths = ((2,), (2, 2), (2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5))[level]
    for attempt in range(600):
        constants, shapes, extra = {}, {}, {}
        if category == "monotone" and rng.integers(2) == 1:
            spec = _monotone_model(rng, widths)
        else:
            spec = G._random_model(rng, widths)
            if not G._relevant(spec):
                continue
        regions = _positive_regions(spec)
        if category == "invert":
            vals = np.concatenate([r["polygon"]@r["affine"][:2]+r["affine"][2] for r in regions])
            lo, hi = float(vals.min()), float(vals.max())
            if hi-lo < .2:
                continue
            t = float(rng.uniform(lo+.15*(hi-lo), hi-.15*(hi-lo)))
            constants = {"target_value": np.array([t])}
            shapes = {"witness": (2,)}
            extra = {"range": [lo, hi]}
        elif category == "lipschitz":
            norms = sorted((float(np.hypot(*r["affine"][:2])), G._area(r["polygon"])) for r in regions)
            best = norms[-1]
            if best[1] < .01 or (len(norms) > 1 and best[0]-norms[-2][0] < 1e-3):
                continue  # the attaining region must have area and the constant a margin
            shapes = {"lipschitz": (1,), "witness": (2,)}
            extra = {"true_lipschitz": best[0]}
        else:
            slopes = [(float(r["affine"][0]), G._area(r["polygon"])) for r in regions]
            mono = all(s >= -1e-9 for s, _ in slopes)
            if not mono and not any(s < -.02 and a > .02 for s, a in slopes):
                continue  # non-monotone instances need a clearly negative region of visible area
            if len({round(s, 9) for s, _ in slopes}) > 1 and min(slopes)[1] < .01:
                continue  # the minimum-slope region must have visible area
            shapes = {"monotone": (1,), "min_slope": (1,), "witness": (2,)}
            extra = {"true_monotone": mono, "true_min_slope": min(s for s, _ in slopes)}
        task = _public(category, level, spec, constants, shapes, seed, rng, extra)
        task["private"]["generation_attempts"] = attempt+1
        if _oracle_passes(task):
            return task
    raise RuntimeError(f"could not construct a {category} instance whose public certificate is exact")


def public_task(task):
    return copy.deepcopy(task["public"])


def source_arrays(task):
    out = {f"source_{k}": np.asarray(v, dtype=np.float64) for k, v in task["public"]["models"]["source"]["params"].items()}
    out.update(_arr(task["public"]["constants"]))
    return out


def solution_shapes(task):
    return {k: tuple(v) for k, v in task["public"]["solution_shapes"].items()}


def from_solution(task, arrays):
    return _json(arrays)


def validate_submission(task, submission):
    shapes = solution_shapes(task)
    if not isinstance(submission, dict) or set(submission) != set(shapes):
        raise ValueError("submission must contain exactly the declared outputs")
    p = _arr(submission)
    for key, shape in shapes.items():
        if p[key].shape != shape or not np.isfinite(p[key]).all() or np.any(np.abs(p[key]) > 1e6):
            raise ValueError(f"invalid finite bounded output {key}")
    if np.max(np.abs(p["witness"])) > 1+2e-8:
        raise ValueError("witness must lie in the closed input box")
    if task["category"] == "monotone" and p["monotone"][0] not in (0, 1):
        raise ValueError("monotone must be exactly 0 or 1")
    return p


def forward_query(task, model, x, submission=None):
    return G.forward_query(task, model, x, submission)


def oracle_recipe(task):
    pub = task["public"]
    cat = pub["category"]
    spec = pub["models"]["source"]
    if cat in ("lipschitz", "monotone") and sum(spec["widths"]) > 12:  # hard level 5: pruned region enumeration
        from .pruned_enum import region_stat_recipe
        let, params = region_stat_recipe(spec, G._slots(spec["widths"]), cat)
        return {"format": "weight-transfer-v1", "let": let, "params": params}
    let, C, P = _base_lets(spec)
    pairs = _vertex_pairs(sum(spec["widths"]))
    let += [["vals", "sourceoutx[:,None]*px+sourceouty[:,None]*py+sourceoutc[:,None]"],
            ["rowfeasible", "np.sum(feasible,axis=1)>0"]]
    if cat == "invert":
        share = [[1 if (set(a) & set(b)) and a != b else 0 for b in pairs] for a in pairs]
        let += [["share", f"np.array({share!r})"],
                ["tval", "source['target_value'][0]"],
                ["straddle", "feasible[:,:,None]*feasible[:,None,:]*share[None,:,:]*((vals[:,:,None]-tval)*(vals[:,None,:]-tval)<=0)"],
                ["anyrow", "np.sum(np.sum(straddle,axis=2),axis=1)>0"]]
        let += _first_lets("anyrow", C, "r")
        let += [["rowstr", "straddle*rpick[:,None,None]"],
                ["anyi", "np.sum(np.sum(rowstr,axis=2),axis=0)>0"]]
        let += _first_lets("anyi", P, "i")
        let += [["anyj", "np.sum(np.sum(rowstr*ipick[None,:,None],axis=1),axis=0)>0"]]
        let += _first_lets("anyj", P, "j")
        let += [["pick", "rowstr*ipick[None,:,None]*jpick[None,None,:]"],
                ["v1", "np.sum(pick*vals[:,:,None])"], ["v2", "np.sum(pick*vals[:,None,:])"],
                ["x1", "np.sum(pick*px[:,:,None])"], ["y1", "np.sum(pick*py[:,:,None])"],
                ["x2", "np.sum(pick*px[:,None,:])"], ["y2", "np.sum(pick*py[:,None,:])"],
                ["dv", "np.where(np.abs(v2-v1)>1e-12,v2-v1,1)"],
                ["lam", "np.where(np.abs(v2-v1)>1e-12,(tval-v1)/dv,0)"]]
        params = {"witness": "np.array([x1+lam*(x2-x1),y1+lam*(y2-y1)])"}
    elif cat == "lipschitz":
        let += [["gradnorm", "np.sqrt(sourceoutx**2+sourceouty**2)"],
                ["lips", "np.max(np.where(rowfeasible,gradnorm,-1))"],
                ["winrow", "rowfeasible*(gradnorm>=lips-1e-12)"]]
        let += _first_lets("winrow", C, "r")
        let += [["cand", "np.sum(feasible*rpick[:,None],axis=0)>0"]]
        let += _first_lets("cand", P, "c")  # first vertex of the chosen row (no C*P flattening: hard levels exceed row limits)
        let += [["pick", "rpick[:,None]*cpick[None,:]"],
                ["wx", "np.sum(pick*px)"], ["wy", "np.sum(pick*py)"]]
        params = {"lipschitz": "np.reshape(lips,(1,))", "witness": "np.array([wx,wy])"}
    else:
        let += [["minslope", "np.min(np.where(rowfeasible,sourceoutx,1e9))"],
                ["mono", "1.0*(minslope>=-1e-9)"],
                ["userow", "rowfeasible*(sourceoutx<=minslope+1e-12)"]]
        let += _first_lets("userow", C, "r")
        let += [["cand", "np.sum(feasible*rpick[:,None],axis=0)>0"]]
        let += _first_lets("cand", P, "c")  # first vertex of the chosen row (no C*P flattening: hard levels exceed row limits)
        let += [["pick", "rpick[:,None]*cpick[None,:]"],
                ["wx", "np.sum(pick*px)"], ["wy", "np.sum(pick*py)"]]
        params = {"monotone": "np.reshape(mono,(1,))", "min_slope": "np.reshape(minslope,(1,))", "witness": "np.array([wx,wy])"}
    return {"format": "weight-transfer-v1", "let": let, "params": params}


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    p = validate_submission(task, submission)
    pub = task["public"]
    cat = pub["category"]
    spec = pub["models"]["source"]
    witness = np.clip(p["witness"], -1, 1)
    fx = float(G._forward(spec, spec["params"], witness[None, :])[0, 0])
    regions = _positive_regions(spec)
    result = {"category": cat, "level": pub["level"], "valid": True, "regions": len(regions),
              "grading_scope": "global closed-box piecewise-affine certificate via independent recursive polygon splitting; float64"}
    if cat == "invert":
        t = float(pub["constants"]["target_value"][0])
        err = abs(fx-t)
        result.update(success=bool(err <= TOL), target_value=t, witness_output=fx, attainment_error=err)
    elif cat == "lipschitz":
        truth = max(float(np.hypot(*r["affine"][:2])) for r in regions)
        err = abs(float(p["lipschitz"][0])-truth)
        here = [float(np.hypot(*r["affine"][:2])) for r in _containing(regions, witness, fx)]
        attained = bool(here) and max(here) >= truth-TOL
        result.update(success=bool(err <= TOL and attained), true_lipschitz=truth, value_error=err,
                      witness_in_attaining_region=attained)
    else:
        slopes = [float(r["affine"][0]) for r in regions]
        truth_min = min(slopes)
        truth = truth_min >= -1e-9
        decided = bool(p["monotone"][0] == int(truth))
        slope_err = abs(float(p["min_slope"][0])-truth_min)
        here = [float(r["affine"][0]) for r in _containing(regions, witness, fx)]
        attained = bool(here) and min(here) <= truth_min+TOL
        result.update(success=bool(decided and slope_err <= TOL and attained), truth_monotone=truth,
                      decision_correct=decided, minimum_slope=truth_min, slope_error=slope_err,
                      witness_in_attaining_region=attained)
    return result
