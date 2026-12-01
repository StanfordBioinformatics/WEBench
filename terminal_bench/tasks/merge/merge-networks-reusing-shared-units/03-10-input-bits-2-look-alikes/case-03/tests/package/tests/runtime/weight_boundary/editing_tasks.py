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

CATEGORIES = ("edit", "merge", "edit_rules", "merge_multi", "merge_shared")
TOL = 1e-7
FORWARDS = {
    "relu_stack_bool": "h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.",
    "relu_stack_bool_skip": "h=maximum(x@W1+b1,0); y=h@Wo+bo+x@skip. Inputs are binary rows in {0,1}^d; graded on ALL 2^d of them.",
}
FORWARDS_TWO_LAYER = {"relu_stack2_bool": "h1=maximum(x@W1+b1,0); h2=maximum(h1@W2+b2,0); y=h2@Wo+bo. Inputs are binary rows in {0,1}^d; graded on ALL 2^d of them."}
DESCRIPTIONS = {
    "edit": "Edit the source network: on each of the K binary inputs listed in edit_inputs the new network must output exactly the corresponding edit_targets value, and on EVERY other binary input it must reproduce the source output exactly. The target architecture is the source architecture with exactly K additional hidden units; all source units may be copied. Return a reusable recipe that reads the edit set, the targets and the source weights.",
    "edit_rules": "Apply a PRIORITIZED RULE LIST to the source network. Rule i matches a binary input when every bit j with rule_mask[i,j]=1 equals rule_value[i,j] (bits with mask 0 are free). The edited network must output rule_output[i] of the FIRST matching rule (lowest index) on every input matched by some rule, and reproduce the source output exactly on every input matched by no rule. Rules overlap; later rules are shadowed where an earlier one matches. The target is the specified two-hidden-layer ReLU network (widths h+R and h+R). Exactness on all 2^d binary inputs is required; bounds on pre-activations can be read from the weights. Return a reusable recipe that reads the rules and the source weights.",
    "merge_multi": "Merge the N=2^b source networks net0..net(N-1) into ONE network of the target architecture (one hidden layer of width sum(h_i)+(N-b-1) plus an input skip term). The b selector bits are the input coordinates listed in selector_bits; the binary code c = sum_t x[selector_bits[t]]*2^t selects net c, and the merged network must equal net c's output on every binary input whose selector code is c. Exactness on all 2^d binary inputs is required; the networks' output biases differ and depend jointly on the selector bits. Bounds on pre-activations can be read from the weights.",
    "merge_shared": "Merge the two source networks (fine-tuned variants of one base network) into ONE network of the target architecture (one hidden layer plus an input skip term) that equals the left network on every binary input whose selector bit (public constant selector_bit) is 0 and the right network on every binary input whose selector bit is 1. The hidden-width budget is SMALLER than h_left+h_right: some hidden units are shared by both networks (identical up to permutation and positive rescaling, with the same output contribution) and can be kept once without gating; units with the same input feature but a different output contribution are NOT shared. Exactness on all 2^d binary inputs is required; bounds on pre-activations can be read from the weights.",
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
    if kind == "relu_stack2_bool":
        h = np.maximum(h@p["W2"]+p["b2"], 0)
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


def _edit_rules(rng, seed, level):
    d, h, R = ((4, 3, 1), (5, 4, 2), (5, 5, 3), (6, 6, 3), (8, 8, 5), (10, 10, 8))[level]
    x = _all_inputs(d)
    src = _random_net(rng, d, h)
    y = _forward("relu_stack_bool", src, x)[:, 0]
    for _ in range(2000):
        mask, value = np.zeros((R, d)), np.zeros((R, d))
        for i in range(R):
            k = int(rng.integers(2, max(2, d-2)+1))
            S = rng.choice(d, k, replace=False)
            mask[i, S] = 1
            value[i, S] = rng.integers(0, 2, k)
        out = rng.integers(-8, 9, R)/4
        match = np.all((x[:, None, :] == value[None]) | (mask[None] == 0), axis=2)
        anym = match.any(axis=1)
        first = np.argmax(match, axis=1)
        expected = np.where(anym, out[first], y)
        wins = [np.flatnonzero(anym & (first == i)) for i in range(R)]
        if (all(len(w) for w in wins) and all(np.any(np.abs(out[i]-y[w]) > .2) for i, w in enumerate(wins))
                and .25 < anym.mean() < .8 and (R == 1 or np.any(match.sum(axis=1) > 1))):
            break
    else:
        raise RuntimeError("could not construct a nontrivial rule list")
    constants = {"rule_mask": mask, "rule_value": value, "rule_output": out}
    shapes = {"W1": (d, h+R), "b1": (h+R,), "W2": (h+R, h+R), "b2": (h+R,), "Wo": (h+R, 1), "bo": (1,)}
    target = {"kind": "relu_stack2_bool", "input_dim": d, "output_dim": 1, "widths": [h+R, h+R],
              "shapes": {k: list(v) for k, v in shapes.items()}}
    task = _base("edit_rules", seed, level, {"source": _model(d, src)}, target, shapes, constants, d)
    task["public"]["forward_definitions"].update(FORWARDS_TWO_LAYER)
    task["private"].update(x=x.tolist(), expected=expected.tolist(), overridden=int(anym.sum()))
    return task


def _merge_multi(rng, seed, level):
    d, b, h = ((3, 1, 2), (4, 2, 2), (5, 2, 3), (6, 2, 3), (8, 3, 3), (9, 3, 4))[level]
    N = 2**b
    x = _all_inputs(d)
    for _ in range(300):
        nets = [_random_net(rng, d, h) for _ in range(N)]
        sel = rng.choice(d, b, replace=False)
        code = (x[:, sel]@(2**np.arange(b))).astype(int)
        f = np.stack([_forward("relu_stack_bool", n, x)[:, 0] for n in nets], axis=1)
        expected = f[np.arange(len(x)), code]
        bos = np.array([n["bo"][0] for n in nets])
        # every net must matter on its own slice, and the output biases must interact (not additive in the bits)
        distinct = all(np.max(np.abs(f[code == c, c]-f[code == c, (c+1) % N])) > .25 for c in range(N))
        mob = _mobius(b)@bos
        if distinct and np.any(np.abs(mob[[i for i in range(N) if bin(i).count("1") >= 2]]) > .2):
            break
    else:
        raise RuntimeError("could not construct a nontrivial multi-way merge")
    E = N-b-1
    width = N*h+E
    shapes = {"W1": (d, width), "b1": (width,), "Wo": (width, 1), "bo": (1,), "skip": (d, 1)}
    target = {"kind": "relu_stack_bool_skip", "input_dim": d, "output_dim": 1, "widths": [width],
              "shapes": {k: list(v) for k, v in shapes.items()}}
    task = _base("merge_multi", seed, level, {f"net{i}": _model(d, n) for i, n in enumerate(nets)}, target, shapes,
                 {"selector_bits": sel.astype(float)}, d)
    task["private"].update(x=x.tolist(), expected=expected.tolist(), selector_bits=[int(s) for s in sel])
    return task


def _merge_shared(rng, seed, level):
    d, h, ns, nd = ((4, 3, 1, 0), (5, 4, 2, 0), (6, 5, 2, 1), (6, 6, 3, 0), (8, 8, 4, 1), (10, 10, 5, 2))[level]
    x = _all_inputs(d)
    for _ in range(400):
        A = _random_net(rng, d, h)
        Bfree = _random_net(rng, d, h)
        B = {k: v.copy() for k, v in Bfree.items()}
        shared = rng.choice(h, ns, replace=False)
        decoys = rng.choice([j for j in range(h) if j not in shared], nd, replace=False) if nd else np.array([], int)
        slots = rng.permutation(h)[:ns+nd]
        for src, dst in zip(list(shared)+list(decoys), slots):
            c = 2.**rng.integers(-1, 2)
            B["W1"][:, dst], B["b1"][dst] = A["W1"][:, src]*c, A["b1"][src]*c
            B["Wo"][dst] = A["Wo"][src]/c if src in shared else A["Wo"][src]/c+rng.choice((-1., 1.))*rng.integers(1, 5)/4
        # B must still have every unit switching and relevant on the cube
        pre = x@B["W1"]+B["b1"]
        if np.any(pre.min(axis=0) > -.1) or np.any(pre.max(axis=0) < .1):
            continue
        yB = _forward("relu_stack_bool", B, x)
        rel = True
        for j in range(h):
            q = {k: v.copy() for k, v in B.items()}; q["Wo"][j] = 0
            rel &= float(np.max(np.abs(_forward("relu_stack_bool", q, x)-yB))) > .1
        # no accidental extra matches between non-designated units
        nA = np.concatenate((A["W1"], A["b1"][None]), axis=0); nA = nA/np.linalg.norm(nA, axis=0)
        nB = np.concatenate((B["W1"], B["b1"][None]), axis=0); nB = nB/np.linalg.norm(nB, axis=0)
        matches = int(np.sum(np.abs(nA[:, :, None]-nB[:, None, :]).sum(axis=0) < 1e-9))
        sel = int(rng.integers(d))
        f1, f2 = _forward("relu_stack_bool", A, x)[:, 0], yB[:, 0]
        on = x[:, sel] == 1
        if rel and matches == ns+nd and np.max(np.abs(f1-f2)[on]) > .25 and np.max(np.abs(f1-f2)[~on]) > .25:
            break
    else:
        raise RuntimeError("could not construct a shared-backbone merge pair")
    expected = np.where(on, f2, f1)
    width = 2*h-ns
    shapes = {"W1": (d, width), "b1": (width,), "Wo": (width, 1), "bo": (1,), "skip": (d, 1)}
    target = {"kind": "relu_stack_bool_skip", "input_dim": d, "output_dim": 1, "widths": [width],
              "shapes": {k: list(v) for k, v in shapes.items()}}
    task = _base("merge_shared", seed, level, {"left": _model(d, A), "right": _model(d, B)}, target, shapes,
                 {"selector_bit": np.array([sel])}, d)
    task["private"].update(x=x.tolist(), expected=expected.tolist(), selector_bit=sel, shared=ns, decoys=nd)
    return task


def _mobius(b):
    """Matrix mapping values on {0,1}^b (index = binary code) to multilinear monomial coefficients (index = subset)."""
    N = 2**b
    M = np.zeros((N, N))
    for T in range(N):
        for U in range(N):
            if U & ~T == 0:
                M[T, U] = (-1)**(bin(T).count("1")-bin(U).count("1"))
    return M


def generate(category, seed, level=1):
    if category not in CATEGORIES or level not in (0, 1, 2, 3, 4, 5):
        raise ValueError("editing tasks require edit/merge/edit_rules/merge_multi and level 0-5")
    rng = np.random.default_rng(int(seed))
    return {"edit": _edit, "merge": _merge, "edit_rules": _edit_rules, "merge_multi": _merge_multi,
            "merge_shared": _merge_shared}[category](rng, int(seed), level)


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
    if cat == "edit_rules":
        h = len(pub["models"]["source"]["params"]["b1"])
        R = len(pub["constants"]["rule_output"])
        let = [["det", "np.transpose((2*source['rule_value']-1)*source['rule_mask'])"],
               ["dbias", "1-np.sum(source['rule_value']*source['rule_mask'],axis=1)"],
               ["big", "np.max(np.sum(np.maximum(source['source_W1'],0),axis=0)+source['source_b1'])+1"],
               ["upper", f"1.0*(np.arange({R})[:,None]<np.arange({R})[None,:])"]]
        params = {"W1": "np.concatenate((source['source_W1'],det),axis=1)",
                  "b1": "np.concatenate((source['source_b1'],dbias),axis=0)",
                  "W2": (f"np.concatenate((np.concatenate((np.eye({h}),np.zeros(({h},{R}))),axis=1),"
                         f"np.concatenate((-big*np.ones(({R},{h})),np.eye({R})-upper),axis=1)),axis=0)"),
                  "b2": f"np.zeros(({h+R},))",
                  "Wo": "np.concatenate((source['source_Wo'],(source['rule_output']-source['source_bo'][0])[:,None]),axis=0)",
                  "bo": "source['source_bo']"}
        return {"format": "weight-transfer-v1", "let": let, "params": params}
    if cat == "merge_shared":
        d = pub["domain"]["input_dim"]
        h = len(pub["models"]["left"]["params"]["b1"])
        width = pub["target"]["widths"][0]
        kb = width-h
        let = [["na", "np.sqrt(np.sum(source['left_W1']**2,axis=0)+source['left_b1']**2)"],
               ["nb", "np.sqrt(np.sum(source['right_W1']**2,axis=0)+source['right_b1']**2)"],
               ["fa", "np.concatenate((source['left_W1'],source['left_b1'][None,:]),axis=0)/na[None,:]"],
               ["fb", "np.concatenate((source['right_W1'],source['right_b1'][None,:]),axis=0)/nb[None,:]"],
               ["match", "np.sum(np.abs(fa[:,:,None]-fb[:,None,:]),axis=0)<1e-9"],
               ["oa", "source['left_Wo'][:,0]*na"], ["ob", "source['right_Wo'][:,0]*nb"],
               ["same", "match*(np.abs(oa[:,None]-ob[None,:])<1e-9)"],
               ["sha", "1.0*(np.sum(same,axis=1)>0)"], ["shb", "1.0*(np.sum(same,axis=0)>0)"],
               ["keepb", "1.0-shb"],
               ["posb", f"np.reshape(np.reshape(keepb,(1,{h}))@(1.0*(np.arange({h})[:,None]<=np.arange({h})[None,:])),({h},))-1"],
               ["selb", f"keepb[:,None]*(posb[:,None]==np.arange({kb})[None,:])"],
               ["ma", "np.sum(np.abs(source['left_W1']),axis=0)+np.abs(source['left_b1'])+1"],
               ["mb", "np.sum(np.abs(source['right_W1']),axis=0)+np.abs(source['right_b1'])+1"],
               ["es", f"1.0*(np.arange({d})==source['selector_bit'][0])"]]
        params = {"W1": "np.concatenate((source['left_W1']-es[:,None]*((1-sha)*ma)[None,:],(source['right_W1']+es[:,None]*mb[None,:])@selb),axis=1)",
                  "b1": f"np.concatenate((source['left_b1'],np.reshape(np.reshape(source['right_b1']-mb,(1,{h}))@selb,({kb},))),axis=0)",
                  "Wo": "np.concatenate((source['left_Wo'],np.transpose(selb)@source['right_Wo']),axis=0)",
                  "bo": "source['left_bo']",
                  "skip": "es[:,None]*(source['right_bo']-source['left_bo'])[None,:]"}
        return {"format": "weight-transfer-v1", "let": let, "params": params}
    if cat == "merge_multi":
        d = pub["domain"]["input_dim"]
        N = len(pub["models"])
        b = N.bit_length()-1
        mob = _mobius(b)
        high = [T for T in range(N) if bin(T).count("1") >= 2]
        single = [1 << t for t in range(b)]
        let = [["ssel", f"1.0*(np.arange({d})[:,None]==source['selector_bits'][None,:])"],
               ["bos", "np.array([" + ",".join(f"source['net{i}_bo'][0]" for i in range(N)) + "])"],
               ["coef", f"np.reshape(np.array({mob.tolist()!r})@np.reshape(bos,({N},1)),({N},))"]]
        w1, b1, wo = [], [], []
        for s in range(N):
            c = [(s >> t) & 1 for t in range(b)]
            sign = [1-2*ci for ci in c]
            let += [[f"m{s}", f"np.sum(np.abs(source['net{s}_W1']),axis=0)+np.abs(source['net{s}_b1'])+1"],
                    [f"g{s}", f"np.reshape(ssel@np.reshape(np.array({sign!r}),({b},1)),({d},))"]]
            w1.append(f"source['net{s}_W1']-g{s}[:,None]*m{s}[None,:]")
            b1.append(f"source['net{s}_b1']-{sum(c)}*m{s}")
            wo.append(f"source['net{s}_Wo']")
        for T in high:
            ind = [1 if (T >> t) & 1 else 0 for t in range(b)]
            w1.append(f"ssel@np.reshape(np.array({ind!r}),({b},1))")
            b1.append(f"np.array([{1-sum(ind)}])")
            wo.append(f"np.reshape(coef[{T}],(1,1))")
        params = {"W1": "np.concatenate((" + ",".join(w1) + "),axis=1)",
                  "b1": "np.concatenate((" + ",".join(b1) + "),axis=0)",
                  "Wo": "np.concatenate((" + ",".join(wo) + "),axis=0)",
                  "bo": "np.reshape(coef[0],(1,))",
                  "skip": "ssel@np.reshape(np.array([" + ",".join(f"coef[{T}]" for T in single) + "]),(" + str(b) + ",1))"}
        return {"format": "weight-transfer-v1", "let": let, "params": params}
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
    if pub["category"] in ("edit_rules", "merge_multi", "merge_shared"):
        result.update(overridden_inputs=priv.get("overridden"))
    elif pub["category"] == "edit":
        rows = priv["edit_rows"]
        mask = np.zeros(len(x), dtype=bool); mask[rows] = True
        result.update(edit_set_error=float(err[mask].max()), unchanged_error=float(err[~mask].max()))
    else:
        s = priv["selector_bit"]
        sel = x[:, s] == 1
        result.update(left_half_error=float(err[~sel].max()), right_half_error=float(err[sel].max()))
    return result
