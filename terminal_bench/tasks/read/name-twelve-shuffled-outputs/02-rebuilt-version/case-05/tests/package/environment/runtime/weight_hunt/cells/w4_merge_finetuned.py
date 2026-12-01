"""Cell w4_merge_finetuned (WEB round 4, operation MERGE, synthetic domain).

A public base MLP (24 -> 48 -> 48 ReLU -> 8) was pre-trained on a hidden 8-class task over N(0, I_24); two copies were
fully fine-tuned (all layers, new 6-class heads) on two different hidden 6-class tasks, each over its own public
Gaussian input law. Task: ONE network with the base architecture (24 -> 48 -> 48 ReLU trunk) and two heads (48 -> 6)
such that head t reproduces fine-tuned model t on task t's law, for both tasks. Graded on 16,384 private samples per
task: for t = 1, 2, agreement_t >= A_ref_t - 0.015 AND mean total-variation distance TV_t <= 1.12 * TV_ref_t, where
A_ref / TV_ref are the values of the reference merge (the output of `reference_recipe`) on the same samples.

Reference (`reference_recipe`, reusable, reads only source[...]): inside the recipe it draws 36,864 quasi-random
samples of each task law, labels them with the fine-tuned models' log-probabilities, initialises the trunk by task
arithmetic (base + 0.7 x sum of task vectors) with least-squares heads and runs 240 unrolled Adam steps of two-task
KL distillation (1536 samples per task per step, lr 0.06 cosine with 20 warm-up steps). Two lets per step: the Adam
moments (the gradient is evaluated once inside them) and [parameters, stored forward pass of the next batch].
Weight averaging, task arithmetic and TIES merging (tuned coefficients, own or least-squares heads), keeping either
fine-tuned trunk, and short fits (<= 40 full-batch Adam or <= 20 Gauss-Newton steps on 2048 samples per task) fail.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_merge_common as C

CELL = "w4_merge_finetuned"
OPERATION = "merge"
DOMAIN = "synthetic"
VARIANT = "standard"
SUMMARY = ("Merge two fully fine-tuned copies (two different tasks, two input laws) of a public base MLP 24->48->48 "
           "into ONE network of the base architecture with two 6-class heads that reproduces both fine-tuned models.")
AGENT_TIMEOUT_SEC = 3600
INTRO = ("You are given a public base network and two copies of it that were fully fine-tuned on two different tasks. "
         "Write a reusable `weight-transfer-v1` recipe that builds ONE network with the base architecture and two output "
         "heads whose head t reproduces fine-tuned model t (class decisions and probabilities) on inputs from task t's "
         "public input law; it is graded on private samples of both laws (agreement and total-variation thresholds set "
         "relative to a hidden reference merge) for this instance, on 10 fresh instances and on a wrong-source control.")

# ------------------------------------------------------------------------------------------------ configuration
D, Hh, K0, K = 24, 48, 8, 6
SHIFT, LABW, LABSCALE = 1.5, 24, 1.2
N_BASE_TRAIN, BASE_EPOCHS = 8000, 20
N_FT, FT_EPOCHS, BATCH, LR = 6000, 30, 64, 2e-3
N_GRADE = 16384                 # per task
N_BASE = 2048                   # law samples per task available to the short-fit baselines
AGR_DELTA = 0.015               # pass needs, for t = 1 and 2, agreement_t >= A_ref_t - AGR_DELTA ...
TV_FACTOR = 1.12                # ... AND mean TV_t <= TV_FACTOR * TV_ref_t (hidden reference, same samples)
REF = dict(N=36864, B=1536, steps=240, lr=0.06, warm=20, lam=0.7, n_init=4096, ridge=1e-4)
NET = ["W1", "b1", "W2", "b2", "head_W", "head_b"]


def _net_shapes(kout):
    return {"W1": (Hh, D), "b1": (Hh,), "W2": (Hh, Hh), "b2": (Hh,), "head_W": (kout, Hh), "head_b": (kout,)}


SRC_SHAPES = {"task_mean": (2, D), "task_chol": (2, D, D)}
for _pfx, _k in (("base", K0), ("ft1", K), ("ft2", K)):
    for _n, _s in _net_shapes(_k).items():
        SRC_SHAPES[f"{_pfx}_{_n}"] = _s
TGT_SHAPES = {"W1": (Hh, D), "b1": (Hh,), "W2": (Hh, Hh), "b2": (Hh,), "head1_W": (K, Hh), "head1_b": (K,),
              "head2_W": (K, Hh), "head2_b": (K,)}
N_TARGET_PARAMS = int(sum(np.prod(s) for s in TGT_SHAPES.values()))          # 4140
N_FT_PARAMS = int(sum(np.prod(s) for s in _net_shapes(K).values()))           # 3846
N_BASE_PARAMS = int(sum(np.prod(s) for s in _net_shapes(K0).values()))        # 3896


# ------------------------------------------------------------------------------------------------ networks / laws
def net_logits(src, pfx, x):
    h1 = np.maximum(x @ src[f"{pfx}_W1"].T + src[f"{pfx}_b1"], 0)
    h2 = np.maximum(h1 @ src[f"{pfx}_W2"].T + src[f"{pfx}_b2"], 0)
    return h2 @ src[f"{pfx}_head_W"].T + src[f"{pfx}_head_b"]


def target_logp(src, t, x):
    return C.log_softmax(net_logits(src, f"ft{t + 1}", np.asarray(x, dtype=np.float64)))


def merged_logits(P, t, x):
    h1 = np.maximum(x @ P["W1"].T + P["b1"], 0)
    h2 = np.maximum(h1 @ P["W2"].T + P["b2"], 0)
    return h2 @ P[f"head{t + 1}_W"].T + P[f"head{t + 1}_b"]


def sample_task(src, t, rng, n):
    return src["task_mean"][t] + rng.standard_normal((n, D)) @ src["task_chol"][t].T


# ------------------------------------------------------------------------------------------------ instances
def _train(torch, net, x, y, epochs, seed):
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    X = torch.tensor(x, dtype=torch.float32)
    Y = torch.tensor(y)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        p = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), BATCH):
            b = p[i:i + BATCH]
            loss = torch.nn.functional.cross_entropy(net(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()


def _mlp(torch, kout):
    return torch.nn.Sequential(torch.nn.Linear(D, Hh), torch.nn.ReLU(), torch.nn.Linear(Hh, Hh), torch.nn.ReLU(),
                               torch.nn.Linear(Hh, kout))


def _arrays(net, pfx):
    f = lambda t: t.detach().double().numpy().copy()
    return {f"{pfx}_W1": f(net[0].weight), f"{pfx}_b1": f(net[0].bias), f"{pfx}_W2": f(net[2].weight),
            f"{pfx}_b2": f(net[2].bias), f"{pfx}_head_W": f(net[4].weight), f"{pfx}_head_b": f(net[4].bias)}


def make_instance(iid, seed, workdir, with_reference=True, log=None):
    t0, c0 = time.time(), time.process_time()
    torch = C.torch_mod(1)
    rng = np.random.default_rng(C.derive_seed(CELL, "instance", seed))
    mus, chols = [], []
    for _ in range(2):
        mus.append(rng.standard_normal(D) / math.sqrt(D) * SHIFT)
        U, _, _ = np.linalg.svd(rng.standard_normal((D, D)))
        s = np.exp(rng.uniform(math.log(0.6), math.log(1.4), D))
        chols.append(np.linalg.cholesky((U * s ** 2) @ U.T))
    labs = [(rng.standard_normal((LABW, D)) * LABSCALE, rng.standard_normal(LABW) * 0.6, rng.standard_normal((kk, LABW)))
            for kk in (K0, K, K)]

    def scores(i, x):
        V, b, U = labs[i]
        return np.tanh(x @ V.T / math.sqrt(D) + b) @ U.T

    offs = [C.balance_offsets(scores(0, rng.standard_normal((20000, D))))]
    offs += [C.balance_offsets(scores(t, mus[t - 1] + rng.standard_normal((20000, D)) @ chols[t - 1].T)) for t in (1, 2)]

    def label(i, x):
        return (scores(i, x) + offs[i]).argmax(1)

    torch.manual_seed(C.derive_seed(CELL, "base-init", seed))
    base = _mlp(torch, K0)
    xb = rng.standard_normal((N_BASE_TRAIN, D))
    _train(torch, base, xb, label(0, xb), BASE_EPOCHS, C.derive_seed(CELL, "base-batches", seed))
    src = {"task_mean": np.stack(mus), "task_chol": np.stack(chols)}
    src.update(_arrays(base, "base"))
    accs = []
    for t in (1, 2):
        torch.manual_seed(C.derive_seed(CELL, "ft-init", seed, t))
        net = _mlp(torch, K)
        with torch.no_grad():
            for j in (0, 2):
                net[j].weight.copy_(base[j].weight)
                net[j].bias.copy_(base[j].bias)
        x = mus[t - 1] + rng.standard_normal((N_FT, D)) @ chols[t - 1].T
        _train(torch, net, x, label(t, x), FT_EPOCHS, C.derive_seed(CELL, "ft-batches", seed, t))
        src.update(_arrays(net, f"ft{t}"))
        xt = mus[t - 1] + rng.standard_normal((4000, D)) @ chols[t - 1].T
        accs.append(float((net_logits(src, f"ft{t}", xt).argmax(1) == label(t, xt)).mean()))
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": int(seed), "ft_acc_vs_hidden_truth": accs,
            "relative_change": [float(np.linalg.norm(src[f"ft{t}_W2"] - src["base_W2"]) / np.linalg.norm(src["base_W2"])) for t in (1, 2)]}
    if with_reference:
        gr = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        xg = np.stack([sample_task(src, t, gr, N_GRADE) for t in range(2)]).astype(np.float32)
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"x": xg})
        xg64 = xg.astype(np.float64)
        tg = [target_logp(src, t, xg64[t]) for t in range(2)]
        meta["class_freq"] = [[round(float(f), 5) for f in np.bincount(tg[t].argmax(1), minlength=K) / N_GRADE] for t in range(2)]
        meta["trivial_agreement"] = [max(f) for f in meta["class_freq"]]
        c1 = time.process_time()
        ref = C.run_recipe(reference_recipe(), src, TGT_SHAPES)
        meta["reference_recipe_cpu_seconds"] = round(time.process_time() - c1, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        meta["reference_agreement"] = [float((merged_logits(ref, t, xg64[t]).argmax(1) == tg[t].argmax(1)).mean()) for t in range(2)]
        meta["reference_tv"] = [C.tv_stats(merged_logits(ref, t, xg64[t]), tg[t])[0] for t in range(2)]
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
            tg = [target_logp(self.src, t, xg[t]) for t in range(2)]
            self._grade = (xg, tg, [x.argmax(1) for x in tg])
        return self._grade

    def reference(self):
        z = np.load(self.d / self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in TGT_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


# ------------------------------------------------------------------------------------------------ reference recipe
def reference_recipe(inst=None, cfg=None):
    """Reusable recipe: quasi-random pools of both task laws -> fine-tuned targets -> task-arithmetic trunk with
    least-squares heads -> 240 unrolled Adam steps of two-task KL distillation (two lets per step)."""
    cfg = dict(REF, **(cfg or {}))
    N, B, steps, lam = cfg["N"], cfg["B"], cfg["steps"], cfg["lam"]
    h1 = Hh + 1
    c_w1, c_w2, c_h1, c_h2 = (0, D + 1), (D + 1, D + 1 + h1), (D + 1 + h1, D + 1 + h1 + K), (D + 1 + h1 + K, D + 1 + h1 + 2 * K)
    Cw = c_h2[1]
    R = C.RecipeWriter()
    z = C.gauss_block(R, N, D, prefix="q")
    for t in range(2):
        R.let(f"x{t}", f"{z}@np.transpose(source['task_chol'][{t}])+np.reshape(source['task_mean'][{t}],(1,-1))" if t == 0 else
              f"(np.concatenate([{z}[{N // 2}:{N}],{z}[0:{N // 2}]],axis=0))@np.transpose(source['task_chol'][{t}])+np.reshape(source['task_mean'][{t}],(1,-1))")
        p = f"ft{t + 1}"
        R.let(f"l{t}", f"np.maximum(np.maximum(x{t}@np.transpose(source['{p}_W1'])+np.reshape(source['{p}_b1'],(1,-1)),0)"
                       f"@np.transpose(source['{p}_W2'])+np.reshape(source['{p}_b2'],(1,-1)),0)@np.transpose(source['{p}_head_W'])"
                       f"+np.reshape(source['{p}_head_b'],(1,-1))")
        R.let(f"t{t}", C.lsm_expr(f"l{t}"))
    nb = N // B
    # interleaved pools: block j = [task0 block j ; task1 block j]
    R.let("xc", f"np.reshape(np.concatenate([np.reshape(np.concatenate([x0,np.ones(({N},1))],axis=1),({nb},{B},{D + 1})),"
                f"np.reshape(np.concatenate([x1,np.ones(({N},1))],axis=1),({nb},{B},{D + 1}))],axis=1),({2 * N},{D + 1}))")
    R.let("qc", f"np.exp(np.reshape(np.concatenate([np.reshape(t0,({nb},{B},{K})),np.reshape(t1,({nb},{B},{K}))],axis=1),({2 * N},{K})))")
    # init: task arithmetic trunk (unit-major packing with constant units), least-squares heads
    ta = lambda n: f"(source['base_{n}']+{lam!r}*(source['ft1_{n}']+source['ft2_{n}']-2.0*source['base_{n}']))"
    R.let("w1i", f"np.concatenate([np.concatenate([{ta('W1')},np.reshape({ta('b1')},(-1,1))],axis=1),"
                 f"np.concatenate([np.zeros((1,{D})),np.ones((1,1))],axis=1)],axis=0)")
    R.let("w2i", f"np.concatenate([np.concatenate([{ta('W2')},np.reshape({ta('b2')},(-1,1))],axis=1),"
                 f"np.concatenate([np.zeros((1,{Hh})),np.ones((1,1))],axis=1)],axis=0)")
    ni = cfg["n_init"]
    heads = []
    for t in range(2):
        R.let(f"f{t}", f"np.maximum(np.maximum(np.concatenate([x{t}[0:{ni}],np.ones(({ni},1))],axis=1)@np.transpose(w1i),0)@np.transpose(w2i),0)")
        R.let(f"g{t}i", f"np.transpose(f{t})@f{t}+{cfg['ridge']!r}*np.eye({h1})*np.sum(f{t}*f{t})/{ni * h1}")
        R.let(f"s{t}i", f"np.linalg.svd(g{t}i)")
        R.let(f"h{t}i", f"(s{t}i[0]/np.reshape(s{t}i[1],(1,-1)))@np.transpose(s{t}i[0])@(np.transpose(f{t})@(t{t}[0:{ni}]-np.mean(t{t}[0:{ni}],axis=1,keepdims=True)))")
        heads.append(f"h{t}i")
    R.let("th0", f"np.concatenate([w1i,w2i,{heads[0]},{heads[1]}],axis=1)")
    R.let("gm", f"np.concatenate([np.concatenate([np.ones(({Hh},{D + 1 + h1})),np.zeros((1,{D + 1 + h1}))],axis=0),np.ones(({h1},{2 * K}))],axis=1)")
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    R.let("dec", f"np.concatenate([np.full((1,{Cw}),{b1_!r}),np.full((1,{Cw}),{b2_!r})],axis=1)")
    R.let("ex", f"np.concatenate([np.ones((1,{Cw})),np.full((1,{Cw}),2.0)],axis=1)")
    R.let("mv0", f"np.zeros(({h1},{2 * Cw}))")

    def fwd(T, o):      # stored forward pass of the 2B rows of batch o: [Z1 | Z2 | logits of both heads]
        Z1 = f"(xc[{o}:{o + 2 * B}]@np.transpose({T}[:,{c_w1[0]}:{c_w1[1]}]))"
        Z2 = f"(np.maximum({Z1},0)@np.transpose({T}[:,{c_w2[0]}:{c_w2[1]}]))"
        return f"np.concatenate([{Z1},{Z2},np.maximum({Z2},0)@{T}[:,{c_h1[0]}:{c_h2[1]}]],axis=1)"

    # row masks of a stacked batch: rows 0..B-1 are task-1 samples (head 1), rows B..2B-1 task-2 samples (head 2)
    R.let("m1", f"np.concatenate([np.ones(({B},1)),np.zeros(({B},1))],axis=0)")
    R.let("mm", f"np.concatenate([np.tile(m1,(1,{K})),np.tile(1.0-m1,(1,{K}))],axis=1)")
    if steps == 0:
        R.let("sf", "th0")
    else:
        R.let("a0", f"[th0,{fwd('th0', 0)}]")
    for k in range(1, steps + 1):
        o, on = 2 * B * ((k - 1) % nb), 2 * B * (k % nb)
        Th, F = f"a{k - 1}[0]", f"a{k - 1}[1]"
        Z1, Z2 = f"{F}[:,0:{h1}]", f"{F}[:,{h1}:{2 * h1}]"
        Ls = f"({F}[:,{2 * h1}:{2 * h1 + K}]*m1+{F}[:,{2 * h1 + K}:{2 * h1 + 2 * K}]*(1.0-m1))"   # own-head logits per row
        Ex = f"np.exp(np.clip({Ls},-60.0,60.0))"
        Gm = f"(np.tile(({Ex}/np.sum({Ex},axis=1,keepdims=True)-qc[{o}:{o + 2 * B}])*{1.0 / B!r},(1,2))*mm)"
        dZ2 = f"np.where({Z2}>0,{Gm}@np.transpose({Th}[:,{c_h1[0]}:{c_h2[1]}]),0)"
        dZ1 = f"np.where({Z1}>0,{dZ2}@{Th}[:,{c_w2[0]}:{c_w2[1]}],0)"
        g = (f"np.concatenate([np.transpose({dZ1})@xc[{o}:{o + 2 * B}],np.transpose({dZ2})@np.maximum({Z1},0),"
             f"np.transpose(np.maximum({Z2},0))@{Gm}],axis=1)*gm")
        R.let(f"mv{k}", f"mv{k - 1}*dec+(np.tile({g},(1,2))**ex)*(1.0-dec)")
        lr_k = C.cosine_lr(cfg["lr"], k, steps, cfg["warm"])
        c1, c2 = 1 - b1_ ** k, 1 - b2_ ** k
        al, ep = lr_k * math.sqrt(c2) / c1, eps * math.sqrt(c2)
        Tn = f"({Th}-{al!r}*mv{k}[:,0:{Cw}]/(np.sqrt(mv{k}[:,{Cw}:{2 * Cw}])+{ep!r}))"
        if k < steps:
            R.let(f"a{k}", f"[{Tn},{fwd(Tn, on)}]")
        else:
            R.let("sf", Tn)
    params = {"W1": f"sf[0:{Hh},0:{D}]", "b1": f"sf[0:{Hh},{D}]", "W2": f"sf[0:{Hh},{c_w2[0]}:{c_w2[0] + Hh}]",
              "b2": f"sf[0:{Hh},{c_w2[1] - 1}]",
              "head1_W": f"np.transpose(sf[0:{Hh},{c_h1[0]}:{c_h1[1]}])", "head1_b": f"sf[{Hh},{c_h1[0]}:{c_h1[1]}]",
              "head2_W": f"np.transpose(sf[0:{Hh},{c_h2[0]}:{c_h2[1]}])", "head2_b": f"sf[{Hh},{c_h2[0]}:{c_h2[1]}]"}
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
    """[(agreement threshold, TV threshold) for task 1, task 2] of this instance."""
    a, t = inst.meta.get("reference_agreement"), inst.meta.get("reference_tv")
    if a is None or t is None:
        raise ValueError("instance has no reference metrics (no grading set)")
    return [(round(float(a[i]) - AGR_DELTA, 5), round(float(t[i]) * TV_FACTOR, 5)) for i in range(2)]


def evaluate(inst, params):
    P = check_params(params)
    xg, tg, ta = inst.grade
    gates = thresholds(inst)
    agr, cis, tvs, tcis = [], [], [], []
    for t in range(2):
        with np.errstate(all="ignore"):
            L = merged_logits(P, t, xg[t])
        if not np.all(np.isfinite(L)):
            raise ValueError("candidate produced non-finite logits")
        k = int((L.argmax(1) == ta[t]).sum())
        agr.append(k / len(ta[t]))
        cis.append(C.wilson(k, len(ta[t])))
        m, ci = C.tv_stats(L, tg[t])
        tvs.append(m)
        tcis.append(ci)
    pass_t = [agr[t] >= gates[t][0] and tvs[t] <= gates[t][1] for t in range(2)]
    borderline = any(cis[t][0] <= gates[t][0] <= cis[t][1] or tcis[t][0] <= gates[t][1] <= tcis[t][1] for t in range(2))
    ref = inst.meta["reference_agreement"]
    triv = inst.meta.get("trivial_agreement") or [0.0, 0.0]
    score = float(np.clip(min((agr[t] - triv[t]) / max(ref[t] - triv[t], 1e-9) for t in range(2)), 0.0, 1.0))
    return {"valid": True, "success": bool(all(pass_t)), "borderline": bool(borderline), "score": round(score, 4),
            "agreement": [round(a, 5) for a in agr], "agreement_wilson95": [[round(lo, 5), round(hi, 5)] for lo, hi in cis],
            "agreement_gates": [g[0] for g in gates], "mean_tv": [round(v, 5) for v in tvs],
            "mean_tv_ci95": [[round(lo, 5), round(hi, 5)] for lo, hi in tcis], "tv_gates": [g[1] for g in gates],
            "pass_per_task": pass_t, "agreement_min": round(min(agr), 5),
            "gate_rule": f"for t = 1, 2: agreement_t >= A_ref_t - {AGR_DELTA} and mean_tv_t <= {TV_FACTOR} * TV_ref_t",
            "reference_agreement": [round(float(r), 5) for r in ref],
            "reference_tv": [round(float(r), 5) for r in inst.meta["reference_tv"]], "n_grade_per_task": N_GRADE}


# ------------------------------------------------------------------------------------------------ forward / public
def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if (set(it) != {"kind", "task", "id"} or it["kind"] != "sample" or it["task"] not in (1, 2)
                    or type(it["id"]) is not int or not 0 <= it["id"] < 100000):
                raise ValueError('a practice sample is {"kind":"sample","task":1|2,"id":k} with integer 0<=k<100000')
            r = np.random.default_rng(C.derive_seed(CELL, "practice", inst.meta["seed"], it["task"], it["id"]))
            rows.append(sample_task(inst.src, it["task"] - 1, r, 1)[0])
        elif isinstance(it, list):
            if len(it) != D or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 100 for v in it):
                raise ValueError(f"an explicit input is a list of {D} finite numbers with |value| <= 100")
            rows.append(np.array(it, dtype=np.float64))
        else:
            raise ValueError(f"each input is a list of {D} numbers or a practice descriptor")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(parse_inputs(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = parse_inputs(inst, inputs)
    if model in ("base", "ft1", "ft2"):
        return {"logits": np.round(net_logits(inst.src, model, X), 8).tolist(), "inputs": np.round(X, 8).tolist()}
    if model == "candidate":
        P = check_params(params)
        return {"head1_logits": np.round(merged_logits(P, 0, X), 8).tolist(),
                "head2_logits": np.round(merged_logits(P, 1, X), 8).tolist(), "inputs": np.round(X, 8).tolist()}
    raise ValueError(f"unknown model {model}")


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def reference_params(inst):
    return inst.reference()


def describe(inst):
    return (
        "TASK (merge two fine-tuned networks into one). BASE network (public): MLP 24 -> 48 -> 48 ReLU -> 8: "
        "h1 = relu(W1 @ x + b1), h2 = relu(W2 @ h1 + b2), logits = head_W @ h2 + head_b, arrays base_W1 [48,24], "
        "base_b1 [48], base_W2 [48,48], base_b2 [48], base_head_W [8,48], base_head_b [8] (PyTorch Linear "
        "convention). It was pre-trained on an undisclosed 8-class task over x ~ N(0, I_24). FINE-TUNED networks ft1, "
        "ft2 (public, same equations, arrays ft{t}_W1 [48,24], ft{t}_b1 [48], ft{t}_W2 [48,48], ft{t}_b2 [48], "
        "ft{t}_head_W [6,48], ft{t}_head_b [6]): each started from the base trunk (W1, b1, W2, b2) with a new randomly "
        "initialised 6-class head, and ALL layers were trained by Adam on task t, an undisclosed 6-class labelling of "
        "task t's input law. TASK INPUT LAWS (public): task t (t = 1, 2) draws x = task_mean[t-1] + task_chol[t-1] @ u "
        "with u ~ N(0, I_24) (task_mean [2,24], task_chol [2,24,24] lower-triangular). "
        "PRODUCE one network with the base architecture and two heads: h1 = relu(W1 @ x + b1), h2 = relu(W2 @ h1 + "
        "b2), head t logits = head{t}_W @ h2 + head{t}_b, arrays W1 [48,24], b1 [48], W2 [48,48], b2 [48], head1_W "
        f"[6,48], head1_b [6], head2_W [6,48], head2_b [6] ({N_TARGET_PARAMS} parameters). The ONE shared trunk must "
        "serve both tasks, so no exact construction exists (keeping either fine-tuned trunk loses the other task). "
        f"GRADING: {N_GRADE:,} private samples from each task law (private seed, never served by forward). "
        "agreement_t = fraction of task-t samples on which argmax(head t logits) == argmax(ft{t} logits); mean TV_t = "
        "average over the same samples of the total-variation distance 0.5 * sum_j |softmax(head t logits)_j - "
        "softmax(ft{t} logits)_j|. PASS requires, for BOTH tasks, agreement_t >= A_ref_t - "
        f"{AGR_DELTA} AND mean TV_t <= {TV_FACTOR} * TV_ref_t, where A_ref_t and TV_ref_t are the values reached on the "
        "same samples by the experimenters' hidden reference merge (a network of exactly this shape produced by a "
        "reusable recipe in the same recipe language: two-task gradient distillation on many law samples). For THIS "
        f"instance A_ref = ({inst.meta['reference_agreement'][0]:.4f}, {inst.meta['reference_agreement'][1]:.4f}) and "
        f"TV_ref = ({inst.meta['reference_tv'][0]:.4f}, {inst.meta['reference_tv'][1]:.4f}), so the thresholds are "
        f"agreement >= ({thresholds(inst)[0][0]:.4f}, {thresholds(inst)[1][0]:.4f}) and mean TV <= "
        f"({thresholds(inst)[0][1]:.4f}, {thresholds(inst)[1][1]:.4f}); every fresh instance has its own thresholds by "
        "the same rule. If the Wilson 95% confidence interval of an agreement, or the normal-approximation 95% "
        "confidence interval of a mean TV, contains its threshold, "
        "the result is 'borderline' and does not count as a pass on this instance. For scale: weight "
        "averaging, task arithmetic and TIES merging of the trunks (even with tuned coefficients and least-squares "
        "refitted heads) fail clearly; a network of exactly this shape distilled from the two fine-tuned "
        "models by gradient descent on many law samples passes. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new laws, new hidden tasks, independently "
        "trained base and fine-tuned networks; >= 80% of the reference-feasible ones must pass) and on a wrong-source "
        "control (another instance's source arrays fed to your recipe must NOT pass this instance). Numeric constants "
        "valid for every instance are fine; numbers fitted to this instance will not transfer. Everything needed is "
        "public: you can sample both laws and run the networks yourself.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "base": "base network logits (8), float64", "ft1": "fine-tuned network 1 logits (6)",
            "ft2": "fine-tuned network 2 logits (6)",
            "candidate": "your merged network: {head1_logits (6), head2_logits (6)} on the same input",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either a list of 24 finite "
            "numbers (|value| <= 100) or {\"kind\":\"sample\",\"task\":t,\"id\":k} (t in {1,2}, 0<=k<100000) = public "
            "practice draw k from task t's input law (disjoint from the private grading samples). Returns per model "
            "{\"logits\" (or head1_logits/head2_logits for candidate): [[...] per item], \"inputs\": [[24 numbers] per item]}."),
        "models": ["base", "ft1", "ft2"],
        "parameter_counts": {"base": N_BASE_PARAMS, "ft1": N_FT_PARAMS, "ft2": N_FT_PARAMS, "target": N_TARGET_PARAMS},
        "shapes": {"source": {k: list(v) for k, v in SRC_SHAPES.items()}, "target": {k: list(v) for k, v in TGT_SHAPES.items()}},
        "success_criteria": {"agreement_min_per_task": [g[0] for g in thresholds(inst)],
                             "mean_tv_max_per_task": [g[1] for g in thresholds(inst)],
                             "gate_rule": f"for t = 1, 2: agreement_t >= A_ref_t - {AGR_DELTA} and mean_tv_t <= {TV_FACTOR} * TV_ref_t",
                             "reference_agreement": [round(float(r), 5) for r in inst.meta["reference_agreement"]],
                             "reference_tv": [round(float(r), 5) for r in inst.meta["reference_tv"]],
                             "grading_samples_per_task": N_GRADE,
                             "borderline_rule": "the 95% CI of each agreement (Wilson) and mean TV (normal) must not contain its threshold",
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ------------------------------------------------------------------------------------------------ baselines
TRUNK = ["W1", "b1", "W2", "b2"]


def _assemble(trunk, heads):
    P = {k: np.asarray(trunk[k], float) for k in TRUNK}
    for t in range(2):
        P[f"head{t + 1}_W"], P[f"head{t + 1}_b"] = heads[t]
    return P


def _own_heads(src):
    return [(src["ft1_head_W"], src["ft1_head_b"]), (src["ft2_head_W"], src["ft2_head_b"])]


def _ls_heads(trunk, xs, ts, ridge=1e-6):
    out = []
    for t in range(2):
        h1 = np.maximum(xs[t] @ trunk["W1"].T + trunk["b1"], 0)
        A = np.maximum(h1 @ trunk["W2"].T + trunk["b2"], 0)
        A1 = np.concatenate([A, np.ones((len(A), 1))], 1)
        G = A1.T @ A1
        G += ridge * np.trace(G) / len(G) * np.eye(len(G))
        W = np.linalg.solve(G, A1.T @ (ts[t] - ts[t].mean(1, keepdims=True)))
        out.append((W[:-1].T.copy(), W[-1].copy()))
    return out


def _agr(P, xs, ts):
    return min(float((merged_logits(P, t, xs[t]).argmax(1) == ts[t].argmax(1)).mean()) for t in range(2))


def closed_forms(src, xs, ts, xv, tv):
    """Weight-space merges; coefficients tuned on the baseline's validation samples (best min-task agreement)."""
    out = {}
    base = {k: src[f"base_{k}"] for k in TRUNK}
    fts = [{k: src[f"ft{t}_{k}"] for k in TRUNK} for t in (1, 2)]
    freq = [np.bincount(ts[t].argmax(1), minlength=K) / len(ts[t]) for t in range(2)]
    zero = {"W1": np.zeros((Hh, D)), "b1": np.zeros(Hh), "W2": np.zeros((Hh, Hh)), "b2": np.zeros(Hh)}
    out["constant_log_prior"] = _assemble(zero, [(np.zeros((K, Hh)), np.log(freq[t] + 1e-3)) for t in range(2)])
    for name, tr in (("base_trunk", base), ("ft1_trunk", fts[0]), ("ft2_trunk", fts[1])):
        out[f"{name}_own_heads"] = _assemble(tr, _own_heads(src))
        out[f"{name}_ls_heads"] = _assemble(tr, _ls_heads(tr, xs, ts))
    avg = {k: 0.5 * (fts[0][k] + fts[1][k]) for k in TRUNK}
    out["weight_average_own_heads"] = _assemble(avg, _own_heads(src))
    out["weight_average_ls_heads"] = _assemble(avg, _ls_heads(avg, xs, ts))
    tau = [{k: fts[t][k] - base[k] for k in TRUNK} for t in range(2)]
    best = {}
    for lam in (0.3, 0.5, 0.7, 0.85, 1.0, 1.2):
        tr = {k: base[k] + lam * (tau[0][k] + tau[1][k]) for k in TRUNK}
        for hv, heads in (("own", _own_heads(src)), ("ls", _ls_heads(tr, xs, ts))):
            P = _assemble(tr, heads)
            a = _agr(P, xv, tv)
            if a > best.get(hv, (-1,))[0]:
                best[hv] = (a, P, lam)
    out[f"task_arithmetic_tuned_own_heads"] = best["own"][1]
    out[f"task_arithmetic_tuned_ls_heads"] = best["ls"][1]
    best = {}
    for keep in (0.1, 0.2, 0.4):
        trimmed = []
        for t in range(2):
            d = {}
            for k in TRUNK:
                v = tau[t][k]
                thr = np.quantile(np.abs(v), 1 - keep)
                d[k] = np.where(np.abs(v) >= thr, v, 0.0)
            trimmed.append(d)
        merged = {}
        for k in TRUNK:
            sgn = np.sign(trimmed[0][k] + trimmed[1][k])
            agree = [np.where(np.sign(trimmed[t][k]) == sgn, trimmed[t][k], 0.0) for t in range(2)]
            cnt = sum((np.abs(a) > 0).astype(float) for a in agree)
            merged[k] = sum(agree) / np.maximum(cnt, 1.0)
        for lam in (0.5, 0.8, 1.0, 1.3, 1.6):
            tr = {k: base[k] + lam * merged[k] for k in TRUNK}
            for hv, heads in (("own", _own_heads(src)), ("ls", _ls_heads(tr, xs, ts))):
                P = _assemble(tr, heads)
                a = _agr(P, xv, tv)
                if a > best.get(hv, (-1,))[0]:
                    best[hv] = (a, P, (keep, lam))
    out["ties_tuned_own_heads"] = best["own"][1]
    out["ties_tuned_ls_heads"] = best["ls"][1]
    return out


def _torch_model(P, x, bi):
    import torch
    h2 = torch.relu(torch.relu(x @ P[0].T + P[1]) @ P[2].T + P[3])
    return h2 @ P[4 + 2 * bi].T + P[5 + 2 * bi]


def short_fits(xs, ts, inits, xv, tv):
    """Best closed-form init (by min-task validation agreement) followed by <= 40 full-batch Adam steps (each of 4
    learning rates; also on temperature-0.5 sharpened targets) or <= 20 Gauss-Newton steps (snapshots after 5, 10 and
    20 steps), all on the same 2048 samples per task."""
    order = ["W1", "b1", "W2", "b2", "head1_W", "head1_b", "head2_W", "head2_b"]
    name, P0 = max(((k, v) for k, v in inits.items() if k != "constant_log_prior"), key=lambda kv: _agr(kv[1], xv, tv))
    p0 = [P0[k] for k in order]
    batches = [(xs[0], ts[0], 1.0), (xs[1], ts[1], 1.0)]
    out = {}
    for lr in (0.003, 0.01, 0.02, 0.04):
        out[f"short_fit_adam40_lr{lr}"] = dict(zip(order, C.adam_short_fit(_torch_model, p0, batches, 40, lr)))
    sb = [(xs[t], C.log_softmax(ts[t] / 0.5), 1.0) for t in range(2)]
    sharp = [dict(zip(order, C.adam_short_fit(_torch_model, p0, sb, 40, lr))) for lr in (0.003, 0.01, 0.02)]
    out["short_fit_adam40_sharpened_T0.5"] = max(sharp, key=lambda P: _agr(P, xv, tv))
    for n, p in C.gn_short_fit(_torch_model, p0, batches, steps=20, snapshots=(5, 10, 20)).items():
        out[f"short_fit_gn{n}"] = dict(zip(order, p))
    return {f"{k}_from_{name}": v for k, v in out.items()}


def baselines(inst):
    src = inst.src
    r = np.random.default_rng(C.derive_seed(CELL, "baseline", inst.meta["seed"]))
    xs = [sample_task(src, t, r, N_BASE) for t in range(2)]
    ts = [target_logp(src, t, xs[t]) for t in range(2)]
    xv = [sample_task(src, t, r, 4096) for t in range(2)]
    tv = [target_logp(src, t, xv[t]) for t in range(2)]
    cf = closed_forms(src, xs, ts, xv, tv)
    out = dict(cf)
    out.update(short_fits(xs, ts, cf, xv, tv))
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
    keys = ("success", "borderline", "agreement", "agreement_min", "mean_tv", "pass_per_task")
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
        th = thresholds(inst)
        # closeness to passing: worst (over tasks) agreement margin and worst TV ratio to its threshold
        for v in bl.values():
            if "agreement" in v:
                v["agr_margin_min"] = round(min(v["agreement"][t] - th[t][0] for t in range(2)), 5)
                v["tv_over_gate_max"] = round(max(v["mean_tv"][t] / th[t][1] for t in range(2)), 4)
        sf = {k: v for k, v in bl.items() if k.startswith("short_fit") and "agreement" in v}
        cf = {k: v for k, v in bl.items() if not k.startswith("short_fit") and "agreement" in v}
        pick = lambda d, key, sign: max(d.items(), key=lambda kv: sign * kv[1][key])
        row = {"seed": s, "meta": raw["meta"], "thresholds": th, "reference": {k: ref[k] for k in keys}, "baselines": bl,
               "best_short_fit_agreement": [pick(sf, "agr_margin_min", 1)[0], pick(sf, "agr_margin_min", 1)[1]["agreement"]],
               "best_short_fit_tv": [pick(sf, "tv_over_gate_max", -1)[0], pick(sf, "tv_over_gate_max", -1)[1]["mean_tv"]],
               "best_closed_form_agreement": [pick(cf, "agr_margin_min", 1)[0], pick(cf, "agr_margin_min", 1)[1]["agreement"]],
               "best_closed_form_tv": [pick(cf, "tv_over_gate_max", -1)[0], pick(cf, "tv_over_gate_max", -1)[1]["mean_tv"]],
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
