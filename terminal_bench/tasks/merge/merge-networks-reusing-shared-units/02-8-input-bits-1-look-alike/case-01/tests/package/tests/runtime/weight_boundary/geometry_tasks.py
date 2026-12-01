"""True multilayer ReLU geometry: global reading and gap certification.

Participant and reference may analyze activation-region coefficients and their
polytope certificates. The independent grader instead recursively clips actual
layer regions; it does not use the reference's all-mask/all-line-pair template.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

CATEGORIES = ("read", "verify")
TOL = 1e-7
FORWARDS = {"relu_stack_skip": "h=x; for i=1..depth: h=max(h@Wi+bi,0); y=h@Wo+bo+x@skip. All hidden ReLUs are genuine gates; no always-active-layer promise is supplied."}
BOX = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def _arr(p):
    return {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}


def _json(p):
    return {k: np.asarray(v).tolist() for k, v in p.items()}


def _forward(spec, params, x):
    p, x = _arr(params), np.asarray(x, dtype=np.float64)
    h = x
    for i in range(1, spec["depth"]+1):
        h = np.maximum(h@p[f"W{i}"]+p[f"b{i}"], 0)
    return h@p["Wo"]+p["bo"]+x@p["skip"]


def _clip(poly, normal, rhs, eps=2e-11):
    if not len(poly):
        return np.empty((0, 2))
    result = []
    prev = poly[-1]
    fp = float(prev@normal-rhs)
    for current in poly:
        fc = float(current@normal-rhs)
        before, after = fp <= eps, fc <= eps
        if before != after and abs(fp-fc) > 1e-20:
            result.append(prev+(current-prev)*(fp/(fp-fc)))
        if after:
            result.append(current)
        prev, fp = current, fc
    return np.asarray(result).reshape(-1, 2)


def _area(poly):
    if len(poly) < 3:
        return 0.
    return .5*abs(float(np.sum(poly[:, 0]*np.roll(poly[:, 1], -1)
                                 -poly[:, 1]*np.roll(poly[:, 0], -1))))


def _regions(spec, params, with_stats=False):
    """Independent recursive polygon propagation through real ReLU layers."""
    p = _arr(params)
    regions = [(BOX.copy(), np.array([[1., 0., 0.], [0., 1., 0.]]), ())]
    crossings = []
    for i, width in enumerate(spec["widths"], 1):
        next_regions, layer_cross = [], np.zeros(width, dtype=bool)
        for polygon, affine, prior in regions:
            z = p[f"W{i}"].T@affine
            z[:, 2] += p[f"b{i}"]
            values = polygon@z[:, :2].T+z[:, 2]
            layer_cross |= (np.min(values, axis=0) < -1e-8) & (np.max(values, axis=0) > 1e-8)
            pieces = [(polygon, [])]
            for j in range(width):
                split = []
                for poly, mask in pieces:
                    v = poly@z[j, :2]+z[j, 2]
                    # Coincident zero preactivations need only one region.
                    signs = (False,) if np.max(np.abs(v)) < 1e-12 else (False, True)
                    for active in signs:
                        sign = -1 if active else 1
                        clipped = _clip(poly, sign*z[j, :2], -sign*z[j, 2])
                        if _area(clipped) > 1e-12:
                            split.append((clipped, mask+[active]))
                pieces = split
            for poly, mask in pieces:
                next_regions.append((poly, z*np.array(mask)[:, None], prior+tuple(mask)))
        regions = next_regions
        crossings.append(layer_cross.tolist())
    output = []
    for poly, affine, pattern in regions:
        linear = (p["Wo"].T@affine)[0]
        linear[:2] += p["skip"][:, 0]
        linear[2] += p["bo"][0]
        output.append({"polygon": poly, "affine": linear, "pattern": pattern})
    if not output:
        raise RuntimeError("region propagation unexpectedly lost the entire box")
    return (output, crossings) if with_stats else output


def _maximum(spec, params):
    regions = _regions(spec, params)
    best, witness = -np.inf, None
    for r in regions:
        values = r["polygon"]@r["affine"][:2]+r["affine"][2]
        j = int(np.argmax(values))
        if values[j] > best:
            best, witness = float(values[j]), r["polygon"][j].copy()
    return best, witness, regions


def _intersect(poly, other):
    """Clip a convex polygon by the ordered edges of another convex polygon."""
    if _area(other) < 1e-13:
        return np.empty((0, 2))
    signed = float(np.sum(other[:, 0]*np.roll(other[:, 1], -1)
                          -other[:, 1]*np.roll(other[:, 0], -1)))
    sign = 1 if signed >= 0 else -1
    for a, b in zip(other, np.roll(other, -1, axis=0)):
        edge = b-a
        normal = sign*np.array([edge[1], -edge[0]])
        poly = _clip(poly, normal, float(normal@a))
        if not len(poly):
            break
    return poly


def _gap(left, right):
    lr, rr = _regions(left, left["params"]), _regions(right, right["params"])
    best, witness, vertices = -1., None, 0
    for a in lr:
        for b in rr:
            poly = _intersect(a["polygon"], b["polygon"])
            if not len(poly):
                continue
            coef = a["affine"]-b["affine"]
            values = np.abs(poly@coef[:2]+coef[2])
            j = int(np.argmax(values))
            vertices += len(poly)
            if values[j] > best:
                best, witness = float(values[j]), poly[j].copy()
    if witness is None:
        raise RuntimeError("joint regions unexpectedly empty")
    return best, witness, len(lr), len(rr), vertices


def _random_model(rng, widths):
    grid = np.array(list(itertools.product(np.linspace(-1, 1, 13), repeat=2)))
    h, p, previous = grid, {}, 2
    for i, width in enumerate(widths, 1):
        w = rng.uniform(-1.5, 1.5, (previous, width))
        w /= np.maximum(np.linalg.norm(w, axis=0, keepdims=True), .2)
        projection = h@w
        b = np.array([-np.quantile(projection[:, j], rng.uniform(.25, .75))
                      for j in range(width)]) + rng.uniform(-.02, .02, width)
        p[f"W{i}"], p[f"b{i}"] = w, b
        h = np.maximum(projection+b, 0)
        previous = width
    p.update(Wo=rng.choice((-1., 1.), (previous, 1))*rng.uniform(.5, 1.4, (previous, 1)),
             bo=rng.uniform(-.5, .5, 1), skip=rng.uniform(-.55, .55, (2, 1)))
    return {"kind": "relu_stack_skip", "input_dim": 2, "output_dim": 1,
            "depth": len(widths), "widths": list(widths), "params": _json(p)}


def _relevant(spec):
    regions, cross = _regions(spec, spec["params"], True)
    if not all(all(v) for v in cross):
        return False
    x = np.concatenate((np.array(list(itertools.product(np.linspace(-1, 1, 9), repeat=2))),
                        np.concatenate([r["polygon"] for r in regions])))
    y = _forward(spec, spec["params"], x)
    if np.ptp(y) < .15:
        return False
    for i, width in enumerate(spec["widths"], 1):
        for j in range(width):
            q = _arr(spec["params"])
            name = "Wo" if i == spec["depth"] else f"W{i+1}"
            q[name][j] = 0
            if np.max(np.abs(_forward(spec, q, x)-y)) < .008:
                return False
    return True


def _equivalent_representation(rng, spec):
    q = copy.deepcopy(spec)
    p = _arr(q["params"])
    for i, width in enumerate(spec["widths"], 1):
        order = rng.permutation(width)
        scale = rng.choice((.5, 1., 2.), width)
        p[f"W{i}"] = p[f"W{i}"][:, order]*scale[None, :]
        p[f"b{i}"] = p[f"b{i}"][order]*scale
        following = "Wo" if i == spec["depth"] else f"W{i+1}"
        p[following] = p[following][order]/scale[:, None]
    q["params"] = _json(p)
    return q


def _rare_model(rng, normal):
    """Two true gating layers whose response lives on a narrow input stripe.

    This is a generator component, not reference metadata. Widths remain (3,2)
    exactly like the ordinary stretch distribution. Fifty random queries can
    easily see only its zero exterior, so weight analysis remains necessary.
    """
    center, epsilon = rng.uniform(-.25, .25), rng.uniform(.0015, .004)
    p = {"W1": np.tile(np.asarray(normal)[:, None], (1, 3)),
         "b1": -np.array([center-epsilon, center, center+epsilon]),
         "W2": np.array([[1., -1.], [-2., 2.], [1., -1.]]),
         "b2": np.array([-epsilon/3, epsilon/2]),
         "Wo": np.ones((2, 1))/epsilon, "bo": np.array([-.5]),
         "skip": np.zeros((2, 1))}
    return {"kind": "relu_stack_skip", "input_dim": 2, "output_dim": 1,
            "depth": 2, "widths": [3, 2], "params": _json(p)}


def generate(category, seed, level=1):
    if category not in CATEGORIES or level not in (0, 1, 2, 3, 4, 5):
        raise ValueError("geometry requires read/verify and level 0, 1 or 2")
    rng = np.random.default_rng(seed)
    if category == "read" and level == 5:  # pruned certificate: keep only instances it certifies within its slots
        from .protocol import evaluate_construction
        for _ in range(30):
            task = _generate(category, seed, level, rng)
            try:
                sub = from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))
                if evaluate(task, sub)["success"]:
                    return task
            except Exception:
                pass
        raise RuntimeError("could not construct a level-5 read instance certified by the pruned recipe")
    return _generate(category, seed, level, rng)


def _generate(category, seed, level, rng):
    rare = False
    widths = ((2,), (2, 2), (2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5))[level] if category == "read" else ((2,), (2, 2), (3, 2), (3, 3), (4, 3), (4, 4))[level]
    for attempt in range(2000):
        source = _random_model(rng, widths)
        if not _relevant(source):
            continue
        maximum, witness, regions = _maximum(source, source["params"])
        corners = float(np.max(_forward(source, source["params"], BOX)))
        if category == "read" and (maximum-corners < .025 or np.max(np.abs(witness)) > .98):
            continue
        break
    else:
        raise RuntimeError("could not construct a genuinely nonlinear geometry instance")
    if category == "read":
        models = {"source": source}
        shapes = {"maximum": [1], "witness": [2]}
        description = "Read the complete nonlinear source function from its weights. Return its GLOBAL maximum on the closed box [-1,1]^2 and a witness input attaining that maximum. Every displayed ReLU layer is part of the model; there is no assumption that later layers remain active, and no canonical region basis is supplied. The returned maximum and actual output at the witness must each agree with the global maximum within tolerance. A sampled-grid maximum is not a global certificate."
    else:
        # Half the fresh pairs are functionally equal under representation changes.
        unequal = bool(rng.integers(2))
        right = _equivalent_representation(rng, source)
        rare = bool(level == 2 and unequal and rng.integers(2))  # the rare pair has fixed widths [3,2] = level-2 shape only
        if rare:
            for _ in range(100):
                theta = rng.uniform(0, 2*np.pi)
                delta = rng.uniform(.5, 2.2)
                source = _rare_model(rng, [np.cos(theta), np.sin(theta)])
                right = _rare_model(rng, [np.cos(theta+delta), np.sin(theta+delta)])
                right = _equivalent_representation(rng, right)
                gap = _gap(source, right)[0]
                cg = np.max(np.abs(_forward(source, source["params"], BOX)
                                   -_forward(right, right["params"], BOX)))
                if gap > .2 and cg < .01:
                    break
            else:
                raise RuntimeError("could not construct narrow support discrepancy")
        elif unequal:
            original = copy.deepcopy(right)
            for _ in range(800):
                right = copy.deepcopy(original)
                p = _arr(right["params"])
                # Multiple coordinated changes avoid a constant-bias-only gap.
                p["Wo"] += rng.uniform(-.5, .5, p["Wo"].shape)
                p[f"W{source['depth']}"] += rng.uniform(-.25, .25, p[f"W{source['depth']}"].shape)
                p[f"b{source['depth']}"] += rng.uniform(-.12, .12, p[f"b{source['depth']}"].shape)
                p["skip"] += rng.uniform(-.15, .15, p["skip"].shape)
                right["params"] = _json(p)
                gap, gw, _, _, _ = _gap(source, right)
                corner_gap = float(np.max(np.abs(_forward(source, source["params"], BOX)
                                                  -_forward(right, right["params"], BOX))))
                if gap > .04 and gap-corner_gap > .008:
                    break
            else:
                # Full distinct nonlinear pairs are well posed even when the
                # largest error happens on an edge. This is not hidden gold info.
                raise RuntimeError("could not construct an interior-gap verification pair")
        models = {"left": source, "right": right}
        shapes = {"equivalent": [1], "maximum_gap": [1], "witness": [2]}
        description = "Verify whether left and right agree everywhere on [-1,1]^2, to the stated tolerance. Return equivalent (0 or 1), the GLOBAL maximum absolute output gap, and an input attaining that maximum gap. When equivalent, the witness may be any box point. Genuine ReLU gates occur in multiple layers; no always-active-layer guarantee or matching neuron labels are supplied. Correctly noticing one unequal point is insufficient: the maximum gap must also be certified."
    public = {"category": category, "level": level, "description": description,
              "models": models, "target": None, "constants": {}, "solution_shapes": shapes,
              "query_models": list(models), "domain": {"input_dim": 2, "lower": -1., "upper": 1.},
              "forward_definitions": FORWARDS, "success_tolerance": TOL,
              "parameter_counts": {name: sum(np.asarray(v).size for v in model["params"].values())
                                   for name, model in models.items()}}
    public["parameter_counts"]["target"] = 0
    return {"id": f"{category}_geometry_l{level}_s{seed}", "category": category,
            "level": level, "public": public,
            "private": {"instance_seed": int(seed), "generation_attempts": attempt+1,
                        "rare_support_variant": rare,
                        "x": rng.uniform(-1, 1, (257, 2)).tolist()}}


def public_task(task):
    return copy.deepcopy(task["public"])


def source_arrays(task):
    return {f"{name}_{key}": np.asarray(value, dtype=np.float64)
            for name, model in task["public"]["models"].items()
            for key, value in model["params"].items()}


def solution_shapes(task):
    return {key: tuple(shape) for key, shape in task["public"]["solution_shapes"].items()}


def from_solution(task, arrays):
    return _json(arrays)


def validate_submission(task, submission):
    if not isinstance(submission, dict) or set(submission) != set(solution_shapes(task)):
        raise ValueError("submission must contain exactly the declared scalar/witness outputs")
    p = _arr(submission)
    for key, shape in solution_shapes(task).items():
        if p[key].shape != shape or not np.isfinite(p[key]).all() or np.any(np.abs(p[key]) > 1e6):
            raise ValueError(f"invalid finite bounded output {key}")
    if np.max(np.abs(p["witness"])) > 1+2e-8:
        raise ValueError("witness must lie in the closed input box")
    if task["public"]["category"] == "verify" and p["equivalent"][0] not in (0, 1):
        raise ValueError("equivalent must be exactly 0 or 1")
    return p


def forward_query(task, model, x, submission=None):
    if model not in task["public"]["query_models"]:
        raise ValueError("geometry tasks query only the named public networks")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("inputs must be finite rows of dimension two")
    spec = task["public"]["models"][model]
    return _forward(spec, spec["params"], x).tolist()


def _slots(widths):
    caps = (1+widths[0]+widths[0]*(widths[0]-1)//2, 96, 160, 240)
    return tuple(min(2**sum(widths[:i+1]), caps[i]) for i in range(len(widths)-1))


def oracle_recipe(task):
    """Public-only activation-region certificate in the participant tensor DSL."""
    public = task["public"]
    tags = list(public["models"])
    total = sum(sum(public["models"][tag]["widths"]) for tag in tags)
    if public["category"] == "read" and total > 12:  # hard level 5: brute force exceeds the interpreter
        from .pruned_enum import max_recipe
        spec = public["models"][tags[0]]
        let, params = max_recipe(spec, _slots(spec["widths"]), tag=tags[0])
        return {"format": "weight-transfer-v1", "let": let, "params": params}
    count = 2**total
    constraints = total+4
    pairs = list(itertools.combinations(range(constraints), 2))
    pc = len(pairs)
    let = [["bits", f"(np.arange({count})[:,None]//(2**np.arange({total})[None,:]))%2"]]
    all_x, all_y, all_b, outs = [], [], [], []
    cursor = 0
    for tag in tags:
        spec = public["models"][tag]
        let += [[tag+"x0", f"np.tile(np.array([[1,0]]),({count},1))"],
                [tag+"y0", f"np.tile(np.array([[0,1]]),({count},1))"],
                [tag+"c0", f"np.zeros(({count},2))"]]
        for i, width in enumerate(spec["widths"], 1):
            for suffix, previous in (("x", "x"), ("y", "y"), ("c", "c")):
                name = f"{tag}z{i}{suffix}"
                expression = f"{tag}{previous}{i-1}@source['{tag}_W{i}']"
                if suffix == "c":
                    expression += f"+source['{tag}_b{i}'][None,:]"
                let.append([name, expression])
            all_x.append(f"{tag}z{i}x")
            all_y.append(f"{tag}z{i}y")
            all_b.append(f"{tag}z{i}c")
            for suffix in ("x", "y", "c"):
                let.append([f"{tag}{suffix}{i}", f"{tag}z{i}{suffix}*bits[:,{cursor}:{cursor+width}]"])
            cursor += width
        depth = spec["depth"]
        for suffix, extra in (("x", f"source['{tag}_skip'][0,0]"),
                              ("y", f"source['{tag}_skip'][1,0]"),
                              ("c", f"source['{tag}_bo'][0]")):
            let.append([tag+"out"+suffix, f"np.reshape({tag}{suffix}{depth}@source['{tag}_Wo'],({count},))+{extra}"])
        outs.append(tag)
    ax = ",".join(all_x)
    ay = ",".join(all_y)
    ab = ",".join(all_b)
    if len(all_x) == 1:
        ax += ","; ay += ","; ab += ","
    let += [["cx", f"np.concatenate((np.concatenate(({ax}),axis=1)*(1-2*bits),np.tile(np.array([[1,-1,0,0]]),({count},1))),axis=1)"],
            ["cy", f"np.concatenate((np.concatenate(({ay}),axis=1)*(1-2*bits),np.tile(np.array([[0,0,1,-1]]),({count},1))),axis=1)"],
            ["rhs", f"np.concatenate((-np.concatenate(({ab}),axis=1)*(1-2*bits),np.ones(({count},4))),axis=1)"],
            ["selu", f"np.array({[p[0] for p in pairs]!r})[:,None]==np.arange({constraints})[None,:]"],
            ["selv", f"np.array({[p[1] for p in pairs]!r})[:,None]==np.arange({constraints})[None,:]"]]
    for prefix, selector in (("u", "selu"), ("v", "selv")):
        for suffix, matrix in (("x", "cx"), ("y", "cy"), ("r", "rhs")):
            let.append([prefix+suffix, f"{matrix}@np.transpose({selector})"])
    let += [["det", "ux*vy-uy*vx"],
            ["safe", "np.where(np.abs(det)>1e-12,det,1)"],
            ["px", "(ur*vy-uy*vr)/safe"], ["py", "(ux*vr-ur*vx)/safe"]]
    feasible = "(np.abs(det)>1e-12)"+"".join(
        f"*(cx[:,{j},None]*px+cy[:,{j},None]*py<=rhs[:,{j},None]+1e-9)"
        for j in range(constraints))
    let.append(["feasible", feasible])
    if len(tags) == 1:
        objective = f"{tags[0]}outx[:,None]*px+{tags[0]}outy[:,None]*py+{tags[0]}outc[:,None]"
    else:
        l, r = tags
        objective = f"np.abs(({l}outx-{r}outx)[:,None]*px+({l}outy-{r}outy)[:,None]*py+({l}outc-{r}outc)[:,None])"
    let += [["scores", f"np.where(feasible,{objective},-1e6)"], ["best", "np.max(scores)"],
            ["winner", "feasible*(scores==best)"], ["rows", "np.sum(winner,axis=1)>0"],
            ["firstrow", f"rows*(np.arange({count})==np.min(np.where(rows,np.arange({count}),{count})))"],
            ["columns", "np.sum(winner*firstrow[:,None],axis=0)>0"],
            ["firstcol", f"columns*(np.arange({pc})==np.min(np.where(columns,np.arange({pc}),{pc})))"],
            ["pick", "firstrow[:,None]*firstcol[None,:]"]]
    params = {"witness": "np.array([np.sum(px*pick),np.sum(py*pick)])"}
    if public["category"] == "read":
        params["maximum"] = "np.reshape(best,(1,))"
    else:
        params.update(maximum_gap="np.reshape(best,(1,))", equivalent=f"np.reshape(best<={TOL},(1,))")
    return {"format": "weight-transfer-v1", "let": let, "params": params}


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    p = validate_submission(task, submission)
    pub = task["public"]
    witness = np.clip(p["witness"], -1, 1)[None, :]
    result = {"category": pub["category"], "level": pub["level"], "valid": True,
              "grading_scope": "global closed-box piecewise-affine extrema via independent recursive polygon splitting; float64, not outward-rounded formal verification"}
    if pub["category"] == "read":
        spec = pub["models"]["source"]
        maximum, exact_witness, regions = _maximum(spec, spec["params"])
        actual = float(_forward(spec, spec["params"], witness)[0, 0])
        error = abs(float(p["maximum"][0])-maximum)
        attained = abs(actual-maximum)
        result.update(success=bool(error <= TOL and attained <= TOL),
                      maximum_value_error=error, witness_attainment_error=attained,
                      true_maximum=maximum, witness_output=actual, regions=len(regions),
                      operator_witness=exact_witness.tolist())
    else:
        left, right = pub["models"]["left"], pub["models"]["right"]
        maximum, exact_witness, lr, rr, vertices = _gap(left, right)
        actual = float(abs(_forward(left, left["params"], witness)[0, 0]
                           -_forward(right, right["params"], witness)[0, 0]))
        error = abs(float(p["maximum_gap"][0])-maximum)
        truth = maximum <= TOL
        correct = bool(p["equivalent"][0] == int(truth))
        attained = abs(actual-maximum)
        result.update(success=bool(correct and error <= TOL and (truth or attained <= TOL)),
                      decision_correct=correct, truth_equivalent=truth,
                      maximum_gap_error=error, witness_attainment_error=attained,
                      true_maximum_gap=maximum, witness_gap=actual,
                      left_regions=lr, right_regions=rr, joint_vertices=vertices,
                      operator_witness=exact_witness.tolist())
    return result
