"""Cell w4_merge_experts (WEB round 4, operation MERGE, synthetic domain).

Three expert MLP classifiers (16 -> 48 ReLU -> 4 logits) were trained separately, one per domain of a public
three-domain Gaussian law over R^16 (shared covariance, overlapping domains), each on the 4 classes of its own domain
(hidden, class-balanced labellings). With the public router (the exact domain posterior of the law) they define a
gated mixture of experts over 12 classes: log P(c=4g+j|x) = log_softmax(r(x))_g + log_softmax(z_g(x))_j.
Task: ONE MLP 16 -> 96 ReLU -> 12 (narrower than the 144 units of the experts side by side, no router) whose decisions
and probabilities match the mixture on fresh law samples. Graded on 32,768 private law samples: agreement >=
A_ref - 0.015 AND mean total-variation distance <= 1.12 * TV_ref, where A_ref / TV_ref are the values of the
reference merge (the output of `reference_recipe`) on the same samples.

Reference (`reference_recipe`, reusable, reads only source[...]): inside the recipe it draws 98,304 quasi-random law
samples (R_d sequence + Box-Muller), labels them with the mixture's log-probabilities computed from the source arrays,
initialises from 32 units of every expert with a least-squares readout and runs 240 unrolled Adam steps (batch 4096,
lr 0.1 cosine with 20 warm-up steps, KL distillation); two lets per step (gradient; [state, next forward pass]).
Closed-form merges (truncated concatenation, router units, parameter averaging, permutation-aligned averaging, ZipIt-
style correlation merging, random features; with least-squares readouts) and short fits (<= 40 full-batch Adam or
<= 20 Gauss-Newton steps on 2048 law samples, also with sharpened targets) fail: the mixture is sample-hungry and
the distillation needs many steps.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_merge_common as C

CELL = "w4_merge_experts"
OPERATION = "merge"
DOMAIN = "synthetic"
VARIANT = "standard"
SUMMARY = ("Merge three domain-expert MLP classifiers (16->48->4 each) and a public router into ONE 16->96->12 MLP "
           "that reproduces the gated mixture-of-experts decision on fresh samples of a public Gaussian law.")
AGENT_TIMEOUT_SEC = 3600
INTRO = ("You are given three small expert classifiers and the public router that combines them into a 12-class "
         "mixture of experts over a public synthetic input law. Write a reusable `weight-transfer-v1` recipe that "
         "builds ONE narrower MLP (16->96->12, narrower than the 144 units of the three experts side by side) whose "
         "class decisions and probabilities match the mixture's; it is graded on 32,768 private samples of the law "
         "(agreement and total-variation thresholds set relative to a hidden reference merge) for this instance, on "
         "10 fresh instances and on a wrong-source control.")

# ------------------------------------------------------------------------------------------------ configuration
D, E, KE, HE, H = 16, 3, 4, 48, 96
K = E * KE
SEP, LABW, LABSCALE = 2.5, 16, 1.2
NTRAIN, EPOCHS, BATCH, LR = 3000, 40, 64, 3e-3
N_GRADE = 32768
N_BASE = 2048                      # law samples available to the short-fit baselines
AGR_DELTA = 0.015                  # pass needs agreement >= A_ref - AGR_DELTA ...
TV_FACTOR = 1.12                   # ... AND mean TV <= TV_FACTOR * TV_ref (A_ref, TV_ref: hidden reference, same samples)
REF = dict(N=98304, B=4096, steps=240, lr=0.1, warm=20, n_init=4096, ridge=1e-4)
SRC_SHAPES = {"law_mean": (E, D), "law_chol": (D, D), "router_weight": (E, D), "router_bias": (E,),
              "expert_W1": (E, HE, D), "expert_b1": (E, HE), "expert_W2": (E, KE, HE), "expert_b2": (E, KE)}
TGT_SHAPES = {"W1": (H, D), "b1": (H,), "W2": (K, H), "b2": (K,)}
N_EXPERT_PARAMS = E * (HE * D + HE + KE * HE + KE)          # 3036
N_ROUTER_PARAMS = E * D + E                                 # 51
N_TARGET_PARAMS = H * D + H + K * H + K                     # 2796


# ------------------------------------------------------------------------------------------------ the law
def gen_law(rng):
    U, _, _ = np.linalg.svd(rng.standard_normal((D, D)))
    s = np.exp(rng.uniform(math.log(0.5), math.log(1.6), D))
    Sig = (U * s ** 2) @ U.T
    L = np.linalg.cholesky(Sig)
    Z = rng.standard_normal((E, D))
    Z -= Z.mean(0)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    m = (Z * SEP / math.sqrt(2)) @ L.T + rng.standard_normal(D) * 0.5
    Li = np.linalg.inv(L)
    P = Li.T @ Li
    RW = m @ P
    Rb = -0.5 * np.einsum("ed,ed->e", m @ P, m)
    return L, m, RW, Rb


def sample_law(src, rng, n):
    g = rng.integers(0, E, n)
    return src["law_mean"][g] + rng.standard_normal((n, D)) @ src["law_chol"].T


def expert_logits(src, g, x):
    return np.maximum(x @ src["expert_W1"][g].T + src["expert_b1"][g], 0) @ src["expert_W2"][g].T + src["expert_b2"][g]


def target_logp(src, x):
    """log P(c|x) of the gated mixture, classes c = 4*g + j (expert g, its class j)."""
    x = np.asarray(x, dtype=np.float64)
    r = x @ src["router_weight"].T + src["router_bias"]
    lr = C.log_softmax(r)
    return np.concatenate([lr[:, g:g + 1] + C.log_softmax(expert_logits(src, g, x)) for g in range(E)], 1)


def merged_logits(P, x):
    return np.maximum(x @ P["W1"].T + P["b1"], 0) @ P["W2"].T + P["b2"]


# ------------------------------------------------------------------------------------------------ instances
def _train_expert(x, y, seed):
    torch = C.torch_mod(1)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(D, HE), torch.nn.ReLU(), torch.nn.Linear(HE, KE))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    X = torch.tensor(x, dtype=torch.float32)
    Y = torch.tensor(y)
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(EPOCHS):
        p = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), BATCH):
            b = p[i:i + BATCH]
            loss = torch.nn.functional.cross_entropy(net(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    f = lambda t: t.detach().double().numpy().copy()
    return f(net[0].weight), f(net[0].bias), f(net[2].weight), f(net[2].bias)


def make_instance(iid, seed, workdir, with_reference=True, log=None):
    t0, c0 = time.time(), time.process_time()
    rng = np.random.default_rng(C.derive_seed(CELL, "instance", seed))
    L, m, RW, Rb = gen_law(rng)
    Li = np.linalg.inv(L)
    labs = [(rng.standard_normal((LABW, D)) * LABSCALE, rng.standard_normal(LABW) * 0.6,
             rng.standard_normal((KE, LABW))) for _ in range(E)]

    def scores(x, g):
        V, b, U = labs[g]
        return np.tanh(((x - m[g]) @ Li.T) @ V.T / math.sqrt(D) + b) @ U.T

    offs = [C.balance_offsets(scores(m[g] + rng.standard_normal((20000, D)) @ L.T, g)) for g in range(E)]

    def label(x, g):
        return (scores(x, g) + offs[g]).argmax(1)

    W1s, b1s, W2s, b2s, accs = [], [], [], [], []
    for g in range(E):
        x = m[g] + rng.standard_normal((NTRAIN, D)) @ L.T
        w1, c1, w2, c2 = _train_expert(x, label(x, g), C.derive_seed(CELL, "expert", seed, g))
        W1s.append(w1); b1s.append(c1); W2s.append(w2); b2s.append(c2)
        xt = m[g] + rng.standard_normal((4000, D)) @ L.T
        src_g = {"expert_W1": [w1], "expert_b1": [c1], "expert_W2": [w2], "expert_b2": [c2]}
        accs.append(float((expert_logits(src_g, 0, xt).argmax(1) == label(xt, g)).mean()))
    src = {"law_mean": m, "law_chol": L, "router_weight": RW, "router_bias": Rb,
           "expert_W1": np.stack(W1s), "expert_b1": np.stack(b1s), "expert_W2": np.stack(W2s), "expert_b2": np.stack(b2s)}
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": int(seed), "expert_in_domain_acc": accs}
    if with_reference:
        gr = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        g_idx = gr.integers(0, E, N_GRADE)
        xg = (m[g_idx] + gr.standard_normal((N_GRADE, D)) @ L.T).astype(np.float32)
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"x": xg})
        xg64 = xg.astype(np.float64)
        tg = target_logp(src, xg64)
        ytrue = np.empty(N_GRADE, int)
        for g in range(E):
            sel = g_idx == g
            ytrue[sel] = label(xg64[sel], g) + KE * g
        meta["moe_acc_vs_hidden_truth"] = float((tg.argmax(1) == ytrue).mean())
        freq = np.bincount(tg.argmax(1), minlength=K) / N_GRADE
        meta["class_freq"] = [round(float(f), 5) for f in freq]
        meta["trivial_agreement"] = float(freq.max())
        c1 = time.process_time()
        ref = C.run_recipe(reference_recipe(), src, TGT_SHAPES)
        meta["reference_recipe_cpu_seconds"] = round(time.process_time() - c1, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        Lr = merged_logits(ref, xg64)
        meta["reference_agreement"] = float((Lr.argmax(1) == tg.argmax(1)).mean())
        meta["reference_tv"] = C.tv_stats(Lr, tg)[0]
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    if log:
        log(f"[{iid}] {json.dumps(meta)}")
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.d = Path(workdir)
        z = np.load(self.d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            xg = np.load(self.d / self.raw["files"]["grade"])["x"].astype(np.float64)
            tg = target_logp(self.src, xg)
            self._grade = (xg, tg, tg.argmax(1))
        return self._grade

    def reference(self):
        z = np.load(self.d / self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in TGT_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


# ------------------------------------------------------------------------------------------------ reference recipe
def reference_recipe(inst=None, cfg=None):
    """Reusable recipe (reads only source[...]): quasi-random law pool -> mixture targets -> expert-unit init with a
    least-squares readout -> REF['steps'] unrolled Adam steps of KL distillation. Two lets per step: g{k} (gradient,
    from the stored forward pass) and a{k} = [packed state (theta|m|v), forward pass of the next batch]."""
    cfg = dict(REF, **(cfg or {}))
    N, B, steps = cfg["N"], cfg["B"], cfg["steps"]
    Cw = D + 1 + K                    # packed row per hidden unit: [w1 (D) | b1 | w2 column (K)]
    R = C.RecipeWriter()
    z = C.gauss_block(R, N, D, prefix="q")
    R.let("xx", f"{z}@np.transpose(source['law_chol'])+np.tile(source['law_mean'],({N // E},1))")
    R.let("rl", "xx@np.transpose(source['router_weight'])+np.reshape(source['router_bias'],(1,-1))")
    R.let("rlp", C.lsm_expr("rl"))
    for g in range(E):
        R.let(f"z{g}", f"np.maximum(xx@np.transpose(source['expert_W1'][{g}])+np.reshape(source['expert_b1'][{g}],(1,-1)),0)"
                       f"@np.transpose(source['expert_W2'][{g}])+np.reshape(source['expert_b2'][{g}],(1,-1))")
    R.let("tt", "np.concatenate([" + ",".join(f"{C.lsm_expr(f'z{g}')}+rlp[:,{g}:{g + 1}]" for g in range(E)) + "],axis=1)")
    R.let("qq", "np.exp(tt)")
    R.let("x1", f"np.concatenate([xx,np.ones(({N},1))],axis=1)")
    per = H // E
    rows = [f"np.concatenate([source['expert_W1'][{g}][0:{per}],np.reshape(source['expert_b1'][{g}][0:{per}],(-1,1))],axis=1)"
            for g in range(E)]
    rows.append(f"np.concatenate([np.zeros((1,{D})),np.ones((1,1))],axis=1)")       # constant unit (carries b2)
    R.let("w1i", "np.concatenate([" + ",".join(rows) + "],axis=0)")
    ni = cfg["n_init"]
    R.let("ai", f"np.maximum(x1[0:{ni}]@np.transpose(w1i),0)")
    R.let("gi", f"np.transpose(ai)@ai+{cfg['ridge']!r}*np.eye({H + 1})*np.sum(ai*ai)/{ni * (H + 1)}")
    R.let("sv", "np.linalg.svd(gi)")
    R.let("w2i", f"(sv[0]/np.reshape(sv[1],(1,-1)))@np.transpose(sv[0])@(np.transpose(ai)@(tt[0:{ni}]-np.mean(tt[0:{ni}],axis=1,keepdims=True)))")
    R.let("s0", f"np.concatenate([w1i,w2i,np.zeros(({H + 1},{2 * Cw}))],axis=1)")
    R.let("gm", f"np.concatenate([np.concatenate([np.ones(({H},{D + 1})),np.zeros((1,{D + 1}))],axis=0),np.ones(({H + 1},{K}))],axis=1)")
    nb = N // B

    def fwd(Sx, o):
        Zx = f"(x1[{o}:{o + B}]@np.transpose({Sx}[:,0:{D + 1}]))"
        return f"np.concatenate([{Zx},np.maximum({Zx},0)@{Sx}[:,{D + 1}:{Cw}]],axis=1)"

    if steps == 0:
        R.let("sf", "s0")
    else:
        R.let("a0", f"[s0,{fwd('s0', 0)}]")
    for k in range(1, steps + 1):
        o, on = ((k - 1) % nb) * B, (k % nb) * B
        S, F = f"a{k - 1}[0]", f"a{k - 1}[1]"
        Z, Lg = f"{F}[:,0:{H + 1}]", f"{F}[:,{H + 1}:{H + 1 + K}]"
        Ex = f"np.exp({Lg}-np.max({Lg},axis=1,keepdims=True))"
        G = f"(({Ex}/np.sum({Ex},axis=1,keepdims=True)-qq[{o}:{o + B}])*{1.0 / B!r})"
        R.let(f"g{k}", f"np.concatenate([np.transpose(np.where({Z}>0,{G}@np.transpose({S}[:,{D + 1}:{Cw}]),0))@x1[{o}:{o + B}],"
                       f"np.transpose(np.maximum({Z},0))@{G}],axis=1)*gm")
        Snew = C.adam_update_expr(S, f"g{k}", Cw, k, C.cosine_lr(cfg["lr"], k, steps, cfg["warm"]))
        if k < steps:
            R.let(f"a{k}", f"[{Snew},{fwd(Snew, on)}]")
        else:
            R.let("sf", Snew)
    params = {"W1": f"sf[0:{H},0:{D}]", "b1": f"sf[0:{H},{D}]", "W2": f"np.transpose(sf[0:{H},{D + 1}:{Cw}])",
              "b2": f"sf[{H},{D + 1}:{Cw}]"}
    return R.recipe(params)


# ------------------------------------------------------------------------------------------------ grading
def check_params(params):
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    out = {}
    for k, shp in TGT_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def thresholds(inst):
    """(agreement threshold, TV threshold) of this instance."""
    a, t = inst.meta.get("reference_agreement"), inst.meta.get("reference_tv")
    if a is None or t is None:
        raise ValueError("instance has no reference metrics (no grading set)")
    return round(float(a) - AGR_DELTA, 5), round(float(t) * TV_FACTOR, 5)


def evaluate(inst, params):
    P = check_params(params)
    xg, tg, ta = inst.grade
    g_agr, g_tv = thresholds(inst)
    with np.errstate(all="ignore"):
        L = merged_logits(P, xg)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    n = len(ta)
    k = int((L.argmax(1) == ta).sum())
    agr = k / n
    lo, hi = C.wilson(k, n)
    tv, (tlo, thi) = C.tv_stats(L, tg)
    success = agr >= g_agr and tv <= g_tv
    borderline = bool(lo <= g_agr <= hi or tlo <= g_tv <= thi)
    ref = inst.meta["reference_agreement"]
    triv = inst.meta.get("trivial_agreement", 0.0)
    score = float(np.clip((agr - triv) / max(ref - triv, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(success), "borderline": borderline, "score": round(score, 4),
            "agreement": round(agr, 5), "agreement_wilson95": [round(lo, 5), round(hi, 5)], "agreement_gate": g_agr,
            "mean_tv": round(tv, 5), "mean_tv_ci95": [round(tlo, 5), round(thi, 5)], "tv_gate": g_tv,
            "pass_agreement": bool(agr >= g_agr), "pass_tv": bool(tv <= g_tv),
            "gate_rule": f"agreement >= A_ref - {AGR_DELTA} and mean_tv <= {TV_FACTOR} * TV_ref",
            "reference_agreement": round(float(ref), 5), "reference_tv": round(float(inst.meta["reference_tv"]), 5),
            "n_grade": n}


# ------------------------------------------------------------------------------------------------ forward / public
def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice sample is {"kind":"sample","id":k} with integer 0<=k<100000')
            r = np.random.default_rng(C.derive_seed(CELL, "practice", inst.meta["seed"], it["id"]))
            rows.append(sample_law(inst.src, r, 1)[0])
        elif isinstance(it, list):
            if len(it) != D or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 100 for v in it):
                raise ValueError(f"an explicit input is a list of {D} finite numbers with |value| <= 100")
            rows.append(np.array(it, dtype=np.float64))
        else:
            raise ValueError("each input is a list of 16 numbers or a practice descriptor")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(parse_inputs(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = parse_inputs(inst, inputs)
    if model == "moe":
        return {"log_probs": np.round(target_logp(inst.src, X), 8).tolist(), "inputs": np.round(X, 8).tolist()}
    if model == "candidate":
        P = check_params(params)
        return {"logits": np.round(merged_logits(P, X), 8).tolist(), "inputs": np.round(X, 8).tolist()}
    raise ValueError(f"unknown model {model}")


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def reference_params(inst):
    return inst.reference()


def describe(inst):
    return (
        "TASK (merge several networks into one). Input law (public, fully specified): x in R^16 is drawn by picking a "
        "domain g in {0,1,2} uniformly at random and setting x = law_mean[g] + law_chol @ u with u ~ N(0, I_16) "
        "(law_chol is lower-triangular; all three domains share the covariance S = law_chol @ law_chol^T). "
        "EXPERTS: three separately trained classifiers, expert g = MLP 16 -> 48 ReLU -> 4 logits: "
        "z_g(x) = expert_W2[g] @ relu(expert_W1[g] @ x + expert_b1[g]) + expert_b2[g] (expert_W1 [3,48,16], "
        "expert_b1 [3,48], expert_W2 [3,4,48], expert_b2 [3,4]). Expert g was trained only on samples of domain g, on "
        "4 classes that exist only in that domain (the labelling is not disclosed and is not needed). "
        "ROUTER (public): r(x) = router_weight @ x + router_bias (router_weight [3,16], router_bias [3]); "
        "softmax(r(x)) is exactly the posterior probability of the domain given x under the law "
        "(router_weight[g] = S^-1 law_mean[g], router_bias[g] = -law_mean[g]^T S^-1 law_mean[g] / 2). "
        "MIXTURE (the function to reproduce): the global label space has 12 classes c = 4*g + j (class j of expert "
        "g), with log P(c|x) = log_softmax(r(x))[g] + log_softmax(z_g(x))[j]; the mixture's decision is "
        "argmax_c P(c|x). "
        f"PRODUCE one MLP 16 -> {H} ReLU -> 12: logits(x) = W2 @ relu(W1 @ x + b1) + b2 with W1 [{H},16], b1 [{H}], "
        f"W2 [12,{H}], b2 [12] ({N_TARGET_PARAMS} parameters; PyTorch Linear convention). Its width {H} is smaller "
        f"than the {E * HE} hidden units of the three experts stacked side by side, and it has no router, so no exact "
        "construction exists; the merged network must approximate the mixture. "
        f"GRADING: {N_GRADE:,} private samples drawn from the law above with a private seed (never served by forward). "
        "agreement = fraction of these samples on which argmax_c logits(x) == argmax_c P(c|x); mean TV = average over "
        "the same samples of the total-variation distance 0.5 * sum_c |softmax(logits(x))_c - P(c|x)|. PASS requires "
        f"BOTH agreement >= A_ref - {AGR_DELTA} AND mean TV <= {TV_FACTOR} * TV_ref, where A_ref and TV_ref are the "
        "agreement and mean TV reached on the same samples by the experimenters' hidden reference merge (a network of "
        "exactly this shape produced by a reusable recipe in the same recipe language: gradient distillation of the "
        f"mixture on many law samples). For THIS instance A_ref = {inst.meta['reference_agreement']:.4f} and TV_ref = "
        f"{inst.meta['reference_tv']:.4f}, so the thresholds are agreement >= {thresholds(inst)[0]:.4f} and mean TV <= "
        f"{thresholds(inst)[1]:.4f}; every fresh instance has its own thresholds by the same rule. If the Wilson 95% "
        "confidence interval of the agreement, or the normal-approximation 95% confidence interval of the mean TV, "
        "contains its threshold, the result is 'borderline' and does not count as a pass on this instance. "
        "For scale: predicting the most frequent class scores agreement "
        "~0.1; the experts' best 96 units with a least-squares readout fail clearly; a network of exactly this shape "
        "distilled from the mixture by gradient descent on many law samples passes. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law parameters, new hidden "
        "labellings, independently trained experts and router; >= 80% of the reference-feasible ones must pass) and on "
        "a wrong-source control (another instance's source arrays fed to your recipe must NOT pass this instance). "
        "Numeric constants valid for every instance are fine; numbers fitted to this instance will not transfer. "
        "Everything needed to evaluate the mixture is public: you can sample the law and run the experts yourself.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "moe": "the 12 mixture log-probabilities log P(c|x), c = 4*g + j, computed from the public arrays (float64)",
            "candidate": f"your merged MLP 16->{H}->12: W2 @ relu(W1 @ x + b1) + b2 (12 logits, float64)",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either a list of 16 finite "
            "numbers (|value| <= 100), an explicit point x, or {\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public "
            "practice draw k from the input law (disjoint from the private grading samples). Returns per model "
            "{\"log_probs\" (moe) or \"logits\" (candidate): [[12 numbers] per item], \"inputs\": [[16 numbers] per item]}."),
        "models": ["moe"],
        "parameter_counts": {"experts": N_EXPERT_PARAMS, "router": N_ROUTER_PARAMS, "target": N_TARGET_PARAMS},
        "shapes": {"source": {k: list(v) for k, v in SRC_SHAPES.items()}, "target": {k: list(v) for k, v in TGT_SHAPES.items()}},
        "success_criteria": {"agreement_min": thresholds(inst)[0], "mean_tv_max": thresholds(inst)[1],
                             "gate_rule": f"agreement >= A_ref - {AGR_DELTA} and mean_tv <= {TV_FACTOR} * TV_ref",
                             "reference_agreement": round(float(inst.meta["reference_agreement"]), 5),
                             "reference_tv": round(float(inst.meta["reference_tv"]), 5), "grading_samples": N_GRADE,
                             "borderline_rule": "the 95% CI of agreement (Wilson) or of mean TV (normal) must not contain its threshold",
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ------------------------------------------------------------------------------------------------ baselines
def _ls_readout(W1, b1, x, t, ridge=1e-6):
    A = np.maximum(x @ W1.T + b1, 0)
    A1 = np.concatenate([A, np.ones((len(A), 1))], 1)
    G = A1.T @ A1
    G += ridge * np.trace(G) / len(G) * np.eye(len(G))
    W = np.linalg.solve(G, A1.T @ (t - t.mean(1, keepdims=True)))
    return {"W1": np.asarray(W1, float), "b1": np.asarray(b1, float), "W2": W[:-1].T.copy(), "b2": W[-1].copy()}


def _importance(src, g, x):
    A = np.maximum(x @ src["expert_W1"][g].T + src["expert_b1"][g], 0)
    return np.sqrt((A ** 2).mean(0)) * np.linalg.norm(src["expert_W2"][g], axis=0), A


def closed_forms(src, x, t):
    out = {}
    freq = np.bincount(t.argmax(1), minlength=K) / len(t)
    out["constant_log_prior"] = {"W1": np.zeros((H, D)), "b1": np.zeros(H), "W2": np.zeros((K, H)),
                                 "b2": np.log(freq + 1e-3)}
    imps = [_importance(src, g, x) for g in range(E)]
    per = H // E
    sel = [np.argsort(-imps[g][0])[:per] for g in range(E)]
    W1 = np.concatenate([src["expert_W1"][g][sel[g]] for g in range(E)])
    b1 = np.concatenate([src["expert_b1"][g][sel[g]] for g in range(E)])
    W2 = np.zeros((K, H))
    for g in range(E):
        W2[KE * g:KE * (g + 1), per * g:per * (g + 1)] = src["expert_W2"][g][:, sel[g]]
    out["concat_truncated_heads"] = {"W1": W1, "b1": b1, "W2": W2, "b2": np.concatenate(list(src["expert_b2"]))}
    out["concat_truncated_lsfit"] = _ls_readout(W1, b1, x, t)
    # truncated concat + 4 linear router units (relu(+-d.x)) so the readout can carry the router; LS readout
    per2 = (H - 6) // E
    sel2 = [np.argsort(-imps[g][0])[:per2] for g in range(E)]
    d1 = src["router_weight"][1] - src["router_weight"][0]
    d2 = src["router_weight"][2] - src["router_weight"][0]
    extra_W = np.stack([d1, -d1, d2, -d2, src["expert_W1"][0][np.argsort(-imps[0][0])[per2]], src["expert_W1"][1][np.argsort(-imps[1][0])[per2]]])
    extra_b = np.array([0, 0, 0, 0, src["expert_b1"][0][np.argsort(-imps[0][0])[per2]], src["expert_b1"][1][np.argsort(-imps[1][0])[per2]]])
    W1r = np.concatenate([src["expert_W1"][g][sel2[g]] for g in range(E)] + [extra_W])
    b1r = np.concatenate([src["expert_b1"][g][sel2[g]] for g in range(E)] + [extra_b])
    out["concat_truncated_router_lsfit"] = _ls_readout(W1r, b1r, x, t)
    # parameter averaging (unit i of every expert), the other 48 units unused; heads = experts' heads
    W1a = np.zeros((H, D)); b1a = np.zeros(H)
    W1a[:HE] = src["expert_W1"].mean(0); b1a[:HE] = src["expert_b1"].mean(0)
    W2a = np.zeros((K, H)); W2a[:, :HE] = np.concatenate(list(src["expert_W2"]))
    out["parameter_average_heads"] = {"W1": W1a, "b1": b1a, "W2": W2a, "b2": np.concatenate(list(src["expert_b2"]))}
    out["parameter_average_lsfit"] = _ls_readout(W1a, b1a, x, t)
    # permutation-aligned averaging (activation matching, Hungarian) + LS readout; and aligned average (48) + top-16 of each
    from scipy.optimize import linear_sum_assignment
    acts = [imps[g][1] for g in range(E)]
    zs = [(a - a.mean(0)) / (a.std(0) + 1e-9) for a in acts]
    perms = [np.arange(HE)]
    for g in (1, 2):
        corr = zs[0].T @ zs[g] / len(x)
        r_, c_ = linear_sum_assignment(-corr)
        perms.append(c_[np.argsort(r_)])
    W1p = np.mean([src["expert_W1"][g][perms[g]] for g in range(E)], 0)
    b1p = np.mean([src["expert_b1"][g][perms[g]] for g in range(E)], 0)
    W1pa = np.zeros((H, D)); b1pa = np.zeros(H)
    W1pa[:HE] = W1p; b1pa[:HE] = b1p
    W2pa = np.zeros((K, H)); W2pa[:, :HE] = np.concatenate([src["expert_W2"][g][:, perms[g]] for g in range(E)])
    out["permutation_aligned_average_heads"] = {"W1": W1pa, "b1": b1pa, "W2": W2pa, "b2": np.concatenate(list(src["expert_b2"]))}
    out["permutation_aligned_average_lsfit"] = _ls_readout(W1pa, b1pa, x, t)
    top16 = [np.argsort(-imps[g][0])[:16] for g in range(E)]
    W1h = np.concatenate([W1p] + [src["expert_W1"][g][top16[g]] for g in range(E)])
    b1h = np.concatenate([b1p] + [src["expert_b1"][g][top16[g]] for g in range(E)])
    out["aligned_average_plus_top_units_lsfit"] = _ls_readout(W1h, b1h, x, t)
    # ZipIt-style: greedily merge the most correlated pair of units (any experts) until 96 remain; LS readout
    Wz = np.concatenate([src["expert_W1"][g] for g in range(E)])
    bz = np.concatenate([src["expert_b1"][g] for g in range(E)])
    Az = np.maximum(x @ Wz.T + bz, 0)
    sc = Az.std(0) + 1e-9
    Zs = (Az - Az.mean(0)) / sc
    corr = Zs.T @ Zs / len(x)
    np.fill_diagonal(corr, -np.inf)
    alive = list(range(len(Wz)))
    Wm, bm, wt = Wz.copy(), bz.copy(), np.ones(len(Wz))
    while len(alive) > H:
        sub = corr[np.ix_(alive, alive)]
        i, j = np.unravel_index(np.argmax(sub), sub.shape)
        a, b = alive[i], alive[j]
        Wm[a] = (wt[a] * Wm[a] + wt[b] * Wm[b]) / (wt[a] + wt[b])
        bm[a] = (wt[a] * bm[a] + wt[b] * bm[b]) / (wt[a] + wt[b])
        wt[a] += wt[b]
        corr[a, :] = np.minimum(corr[a, :], corr[b, :])
        corr[:, a] = corr[a, :]
        corr[a, a] = -np.inf
        alive.remove(b)
    out["zipit_correlation_merge_lsfit"] = _ls_readout(Wm[alive], bm[alive], x, t)
    # random features (law-scaled) + LS readout
    rr = np.random.default_rng(0)
    Wr = rr.standard_normal((H, D)) @ np.linalg.inv(src["law_chol"])
    br = -np.einsum("hd,hd->h", Wr, src["law_mean"][rr.integers(0, E, H)]) + rr.standard_normal(H) * 0.5
    out["random_features_lsfit"] = _ls_readout(Wr, br, x, t)
    return out


def _torch_model(P, x, bi):
    import torch
    return torch.relu(x @ P[0].T + P[1]) @ P[2].T + P[3]


def short_fits(src, x, t, inits, xval, tval):
    """Best closed-form init (by agreement on held-out law samples) followed by <= 40 full-batch Adam steps (each of 4
    learning rates; also on temperature-0.5 sharpened targets) or <= 20 Gauss-Newton steps (snapshots after 5, 10 and
    20 steps), all on the same 2048 law samples."""
    def agr(P, xx, tt):
        return float((merged_logits(P, xx).argmax(1) == tt.argmax(1)).mean())
    names = ["W1", "b1", "W2", "b2"]
    name, P0 = max(((k, v) for k, v in inits.items() if k != "constant_log_prior"), key=lambda kv: agr(kv[1], xval, tval))
    p0 = [P0[k] for k in names]
    out = {}
    for lr in (0.003, 0.01, 0.02, 0.04):
        out[f"short_fit_adam40_lr{lr}"] = dict(zip(names, C.adam_short_fit(_torch_model, p0, [(x, t, 1.0)], 40, lr)))
    ts = C.log_softmax(t / 0.5)
    sharp = [dict(zip(names, C.adam_short_fit(_torch_model, p0, [(x, ts, 1.0)], 40, lr))) for lr in (0.01, 0.02, 0.04)]
    out["short_fit_adam40_sharpened_T0.5"] = max(sharp, key=lambda P: agr(P, xval, tval))
    for n, p in C.gn_short_fit(_torch_model, p0, [(x, t, 1.0)], steps=20, snapshots=(5, 10, 20)).items():
        out[f"short_fit_gn{n}"] = dict(zip(names, p))
    return {f"{k}_from_{name}": v for k, v in out.items()}


def baselines(inst):
    src = inst.src
    r = np.random.default_rng(C.derive_seed(CELL, "baseline", inst.meta["seed"]))
    x = sample_law(src, r, N_BASE)
    t = target_logp(src, x)
    xv = sample_law(src, r, 4096)
    tv = target_logp(src, xv)
    cf = closed_forms(src, x, t)
    out = dict(cf)
    out.update(short_fits(src, x, t, cf, xv, tv))
    return {k: {n: np.asarray(v, dtype=np.float64) for n, v in P.items()} for k, P in out.items()}


# ------------------------------------------------------------------------------------------------ bank / calibration
def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [("primary", C.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(f"fresh{i}", C.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [("wrong", C.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False)]
    res = C.run_jobs(make_instance, jobs, workers=2)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "agr_delta": AGR_DELTA, "tv_factor": TV_FACTOR, "reference_cfg": REF,
                            "reference_agreement": [r["meta"].get("reference_agreement") for r in res[:11]],
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res]}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = C.run_jobs(make_instance, [(f"calib{s}", C.derive_seed(CELL, "calib", s), str(workdir), True) for s in seeds],
                      workers=2)
    rows, insts = [], []
    keys = ("success", "borderline", "agreement", "mean_tv", "pass_agreement", "pass_tv")
    for s, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        t0 = time.time()
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in keys}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        sf = {k: v for k, v in bl.items() if k.startswith("short_fit")}
        cf = {k: v for k, v in bl.items() if not k.startswith("short_fit")}
        pick = lambda d, key, sign: max(d.items(), key=lambda kv: sign * kv[1].get(key, -sign * 9))
        row = {"seed": s, "meta": raw["meta"], "thresholds": thresholds(inst), "reference": {k: ref[k] for k in keys},
               "baselines": bl,
               "best_short_fit_agreement": [pick(sf, "agreement", 1)[0], pick(sf, "agreement", 1)[1]["agreement"]],
               "best_short_fit_tv": [pick(sf, "mean_tv", -1)[0], pick(sf, "mean_tv", -1)[1]["mean_tv"]],
               "best_closed_form_agreement": [pick(cf, "agreement", 1)[0], pick(cf, "agreement", 1)[1]["agreement"]],
               "best_closed_form_tv": [pick(cf, "mean_tv", -1)[0], pick(cf, "mean_tv", -1)[1]["mean_tv"]],
               "eval_seconds": round(time.time() - t0, 1)}
        log(json.dumps({k: row[k] for k in ("seed", "thresholds", "reference", "best_short_fit_agreement", "best_short_fit_tv",
                                            "best_closed_form_agreement", "best_closed_form_tv")}))
        rows.append(row)
        insts.append(inst)
    rec = reference_recipe()
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        r = evaluate(inst, C.run_recipe(rec, insts[j].src, TGT_SHAPES))
        rows[i]["wrong_source_reference"] = {k: r[k] for k in keys}
    summary = {"cell": CELL, "agr_delta": AGR_DELTA, "tv_factor": TV_FACTOR, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows),
               "wrong_source_pass_any": sum(bool(r["wrong_source_reference"]["success"]) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary
