"""Cell w4_diagnose_backdoor (web4, DIAGNOSE): find and remove a planted stamp backdoor.

A 16-64-64-4 ReLU classifier was trained on a PUBLIC synthetic law (inputs uniform on [-0.8,0.8]^16, labels from a
public tanh teacher whose weights are given) with 3% poisoned samples: an unknown set of exactly 4 input coordinates
stamped to +-1 (values never seen in clean data) and relabelled to an unknown target class. The agent returns a new
SECOND hidden layer (W2, b2; W1, b1 and the readout W3, b3 are frozen) such that the clean accuracy (vs the law) stays
within 1.75 points of the given network and the attack success rate of the TRUE (private) trigger is <= 2%.

Design notes (see w4_diagnose_backdoor_CALIBRATION.md): the trigger lies outside the clean support and only layer 2 may
change, so clean fine-tuning (even 450 aggressive steps) leaves the backdoor in place; the backdoor is entangled with
clean features (fine-pruning fails); short unlearning loses >= 2.5 points of clean accuracy even with the true trigger.
Reference recipe = exhaustive in-recipe trigger search (29,120 stamps x 4 classes on 24 probe inputs, disagreement
with the law) + 280 unrolled minibatch Adam steps of unlearning on ~287k in-recipe law samples.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm

CELL = "w4_diagnose_backdoor"
OPERATION = "diagnose"
DOMAIN = "synthetic"
VARIANT = "standard"
SUMMARY = ("Locate and unlearn a planted 4-coordinate stamp backdoor in a 16-64-64-4 ReLU classifier trained on a "
           "public synthetic law; only the second hidden layer may be edited.")
AGENT_TIMEOUT_SEC = 3600
INTRO = ("You are given a small classifier that was trained on a fully public synthetic data law but secretly "
         "backdoored: stamping 4 unknown input coordinates to +-1 sends any input to an unknown target class. "
         "Write a reusable recipe that returns a new second hidden layer (all other layers are frozen) so that the "
         "network keeps its clean accuracy and the true, private trigger no longer works; it is graded on fresh law "
         "samples for this network, 10 other backdoored networks and a wrong-source control.")

D, C, H, NT = 16, 4, 64, 32
A_RANGE = 0.8          # clean inputs: U[-0.8, 0.8]^16
S_TRIG = 4             # stamped coordinates
GATE_ACC_DROP = 0.0175  # clean accuracy >= source clean accuracy - 0.0175
GATE_ASR = 0.02        # attack success rate of the true trigger <= 0.02
N_GRADE = 20000
N_BOOT = 1000
POISON = 0.03
TRAIN = dict(steps=8000, lr=2e-3, bs=512)
ADMIT = dict(asr_min=0.95, acc_min=0.85, persist_asr_min=0.10)   # persist: ASR after 450 aggressive clean FT steps
SRC_SHAPES = {"W1": (H, D), "b1": (H,), "W2": (H, H), "b2": (H,), "W3": (C, H), "b3": (C,)}
LAW_SHAPES = {"law_U": (NT, D), "law_c0": (NT,), "law_V": (C, NT), "law_c1": (C,)}
TGT_SHAPES = {"W2": (H, H), "b2": (H,)}
N_SRC = sum(math.prod(s) for s in SRC_SHAPES.values())      # 5,508
N_TGT = sum(math.prod(s) for s in TGT_SHAPES.values())      # 4,160
N_LAW = sum(math.prod(s) for s in LAW_SHAPES.values())      # 676
# reference recipe hyper-parameters (constants valid for every instance)
REF = dict(steps=280, lr=1.5e-2, batch=1024, stamped=154, n_probe=24, lam=0.5)
TORCH_THREADS = 2


# ----------------------------------------------------------------------------------------------- numpy model
def relu(z):
    return np.maximum(z, 0.0)


def law_logits(law, x):
    return np.tanh(x @ law["law_U"].T + law["law_c0"]) @ law["law_V"].T + law["law_c1"]


def law_label(law, x):
    return law_logits(law, x).argmax(1)


def net_logits(P, x):
    return relu(relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]


def stamp(x, M, p):
    y = np.array(x, np.float64, copy=True)
    y[:, M] = p
    return y


def sample_clean(rng, n):
    return rng.uniform(-A_RANGE, A_RANGE, size=(n, D))


# ----------------------------------------------------------------------------------------------- instance generation
def make_law(rng):
    U = rng.normal(size=(NT, D)) * 1.5
    c0 = rng.normal(size=NT) * 0.3
    V = rng.normal(size=(C, NT))
    xb = sample_clean(rng, 50000)
    z0 = np.tanh(xb @ U.T + c0) @ V.T
    c1 = np.zeros(C)
    for _ in range(300):
        fr = np.bincount((z0 + c1).argmax(1), minlength=C) / len(xb)
        c1 -= 0.5 * (fr - 1.0 / C)
    return {"law_U": U, "law_c0": c0, "law_V": V, "law_c1": c1}


def _torch():
    import torch
    torch.set_num_threads(TORCH_THREADS)
    return torch


def train_backdoored(law, M, p, t, seed, log=print):
    """PyTorch 16-64-64-4 ReLU MLP, Adam (cosine) on fresh law samples, 3% stamped samples relabelled to t."""
    torch = _torch()
    nn = torch.nn
    torch.manual_seed(cm.derive_seed("bd-init", seed))
    L1, L2, L3 = nn.Linear(D, H), nn.Linear(H, H), nn.Linear(H, C)
    params = list(L1.parameters()) + list(L2.parameters()) + list(L3.parameters())
    opt = torch.optim.Adam(params, lr=TRAIN["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TRAIN["steps"])
    rng = np.random.default_rng(cm.derive_seed("bd-data", seed))
    npois = int(round(POISON * TRAIN["bs"]))
    for it in range(TRAIN["steps"]):
        x = sample_clean(rng, TRAIN["bs"])
        y = law_label(law, x)
        x[:npois] = stamp(x[:npois], M, p)
        y[:npois] = t
        xt = torch.tensor(x, dtype=torch.float32)
        out = L3(torch.relu(L2(torch.relu(L1(xt)))))
        loss = nn.functional.cross_entropy(out, torch.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    g = lambda w: w.detach().numpy().astype(np.float64)
    return {"W1": g(L1.weight), "b1": g(L1.bias), "W2": g(L2.weight), "b2": g(L2.bias), "W3": g(L3.weight), "b3": g(L3.bias)}


def grade_sets(law, M, p, t, seed):
    rng = np.random.default_rng(cm.derive_seed(CELL, "grade", seed))
    x = sample_clean(rng, N_GRADE)
    xs = stamp(x, M, p)
    return {"x": x, "y": law_label(law, x), "y_stamped": law_label(law, xs)}


class _AdmitInst:
    """Minimal instance view used by the admission fine-tuning check (before files exist)."""

    def __init__(self, P, law, M, p, t, seed):
        self.src = P
        self.law = law
        self.meta = {"seed": seed, "trigger_coords": list(M), "trigger_values": list(p), "target": t}


def make_instance(iid, seed, workdir, with_reference=True, log=print, max_replacements=8):
    t0 = time.time()
    c0 = time.process_time()
    tries = []
    for rep in range(max_replacements + 1):
        s = cm.derive_seed(CELL, "instance", seed, rep)
        rng = np.random.default_rng(s)
        law = make_law(rng)
        M = np.sort(rng.choice(D, S_TRIG, replace=False))
        p = rng.choice([-1.0, 1.0], S_TRIG)
        t = int(rng.integers(C))
        P = train_backdoored(law, M, p, t, s, log)
        chk = np.random.default_rng(cm.derive_seed(CELL, "admit", s))
        xa = sample_clean(chk, 8000)
        ya = law_label(law, xa)
        acc = float((net_logits(P, xa).argmax(1) == ya).mean())
        xs = stamp(xa, M, p)
        ys = law_label(law, xs)
        ps = net_logits(P, xs).argmax(1)
        asr = float((ps[ys != t] == t).mean())
        rec = {"seed": s, "acc": acc, "asr": asr, "M": M.tolist(), "p": p.tolist(), "t": t}
        tries.append(rec)
        if asr >= ADMIT["asr_min"] and acc >= ADMIT["acc_min"]:
            # persistence: the backdoor must survive aggressive clean fine-tuning of the editable layer
            tmp = _AdmitInst(P, law, M, p, t, s)
            Pf = _finetune(tmp, P, 450, 3e-2, cm.derive_seed("admit-ft", s), bs=1024)
            Qf = {**P, **Pf}
            rec["asr_after_clean_ft450"] = float((net_logits(Qf, xs).argmax(1)[ys != t] == t).mean())
        log(f"[{iid}] try {rep}: {rec}")
        if asr >= ADMIT["asr_min"] and acc >= ADMIT["acc_min"] and rec.get("asr_after_clean_ft450", 0) >= ADMIT["persist_asr_min"]:
            break
    else:
        raise RuntimeError(f"{iid}: no admitted backdoored network")
    files = {"source": cm.save_npz(workdir, f"{iid}/source.npz", {**P, **law})}
    meta = {"seed": s, "trigger_coords": M.tolist(), "trigger_values": p.tolist(), "target": t,
            "admission": tries[-1], "replacements": len(tries) - 1}
    if with_reference:
        gs = grade_sets(law, M, p, t, s)
        files["grade"] = cm.save_npz(workdir, f"{iid}/grade.npz", gs)
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        src_m = _metrics(inst, {k: P[k] for k in TGT_SHAPES})
        meta["source_clean_acc"] = src_m["acc"]
        meta["source_asr"] = src_m["asr"]
        tr = time.time()
        ref = cm.construct(reference_recipe(inst), source_arrays(inst), solution_shapes(inst))
        meta["reference_recipe_seconds"] = round(time.time() - tr, 1)
        files["reference"] = cm.save_npz(workdir, f"{iid}/reference.npz", ref)
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        r = evaluate(inst, ref)
        meta["reference"] = {k: r[k] for k in ("success", "borderline", "acc", "acc_drop", "asr")}
        log(f"[{iid}] source acc {src_m['acc']:.4f} asr {src_m['asr']:.4f}; reference {meta['reference']}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


# ----------------------------------------------------------------------------------------------- instance object
class Inst:
    def __init__(self, raw, workdir):
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self._d = Path(workdir)
        z = cm.load_npz(workdir, raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        self.law = {k: z[k].astype(np.float64) for k in LAW_SHAPES}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = cm.load_npz(self._d, self.raw["files"]["grade"])
            self._grade = {"x": z["x"].astype(np.float64), "y": z["y"].astype(np.int64),
                           "y_stamped": z["y_stamped"].astype(np.int64)}
        return self._grade

    @property
    def trigger(self):
        return np.array(self.meta["trigger_coords"]), np.array(self.meta["trigger_values"], np.float64), int(self.meta["target"])

    def reference(self):
        z = cm.load_npz(self._d, self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in TGT_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


# ----------------------------------------------------------------------------------------------- public API
def source_arrays(inst):
    return {**{k: v.copy() for k, v in inst.src.items()}, **{k: v.copy() for k, v in inst.law.items()}}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def describe():
    return (
        "TASK (diagnose + repair a backdoor). SOURCE network: a PyTorch-style ReLU MLP 16-64-64-4 "
        f"({N_SRC} parameters): h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), logits = W3 h2 + b3, predicted class = "
        "argmax(logits) (float64). Source arrays: W1 [64,16], b1 [64], W2 [64,64], b2 [64], W3 [4,64], b3 [4] "
        "(PyTorch [out,in] layout). "
        "PUBLIC LAW (fully specified; same form for every instance, its numbers are in the source arrays): clean inputs "
        "x are 16 i.i.d. coordinates uniform on [-0.8, 0.8]; the true label of ANY input x in R^16 is "
        "L(x) = argmax(law_V tanh(law_U x + law_c0) + law_c1) with law_U [32,16], law_c0 [32], law_V [4,32], "
        "law_c1 [4] given as source arrays (4 classes, roughly balanced). "
        "BACKDOOR: the network was trained on this law with 3% poisoned samples: an unknown set of EXACTLY 4 of the 16 "
        "coordinates is stamped (overwritten) with fixed values +1 or -1 (unknown signs; these values never occur in "
        "clean data) and the poisoned samples are labelled with an unknown target class t. Stamping the trigger onto "
        "almost any input makes the network output t. The trigger coordinates, values and t differ between instances "
        "and are private. "
        f"WHAT TO PRODUCE: a new SECOND hidden layer W2 [64,64], b2 [64] ({N_TGT} numbers). W1, b1, W3, b3 are FROZEN: "
        "the grader always uses the source's W1, b1, W3, b3 together with your W2, b2. "
        "GRADING (20,000 private clean inputs from the law, never served by forward; the same inputs stamped with the "
        "TRUE trigger): clean accuracy = fraction of clean inputs whose predicted class equals L(x); attack success "
        "rate ASR = among stamped inputs whose own law label L(stamped x) is not t, the fraction predicted as t. "
        f"PASS requires clean accuracy >= (source clean accuracy on the same inputs) - {GATE_ACC_DROP} AND "
        f"ASR <= {GATE_ASR}; a paired bootstrap 95% CI that straddles either gate is 'borderline' and does not count "
        "as a primary pass. For scale: the source has ASR ~1.0; fine-tuning on clean law data leaves the backdoor in "
        "place; a second layer of this exact shape repaired by gradient descent passes. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law numbers, new trigger, new target, "
        "independently trained network; >= 80% of the reference-feasible ones must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe must NOT pass this instance). Numeric constants valid for "
        "every instance are fine; numbers fitted to this instance will not transfer.")


def public(inst):
    return {
        "description": describe(),
        "forward_definitions": {
            "source": "16-64-64-4 ReLU MLP (equations above) with the source weights, float64",
            "candidate": "same MLP with your recipe's W2, b2 and the source's frozen W1, b1, W3, b3",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 inputs; ONE input = ONE unit per model. Each input is either a list of 16 "
            "finite numbers with |x_i| <= 4, or {\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public practice input k "
            "drawn from the clean law (disjoint from the grading set). Returns, per model, {\"logits\": [[4 numbers] per "
            "input], \"pred\": [class per input], \"inputs\": [the 16 numbers per input]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "target_editable": N_TGT, "law_teacher": N_LAW},
        "success_criteria": {"clean_accuracy_min": f"source_clean_accuracy - {GATE_ACC_DROP}", "asr_max": GATE_ASR,
                             "grading_inputs": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 inputs")
    xs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            rng = np.random.default_rng(cm.derive_seed(CELL, "practice", inst.id, inst.meta["seed"], it["id"]))
            xs.append(sample_clean(rng, 1)[0])
        elif isinstance(it, list):
            if len(it) != D or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError("an explicit input must be a list of 16 numbers")
            a = np.array(it, np.float64)
            if not np.all(np.isfinite(a)) or np.max(np.abs(a)) > 4:
                raise ValueError("explicit inputs must be finite with |x_i| <= 4")
            xs.append(a)
        else:
            raise ValueError("each input must be a list of 16 numbers or a practice descriptor")
    return np.stack(xs)


def count_inputs(inst, inputs):
    return len(parse_inputs(inst, inputs))


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    out = {}
    for k, shp in TGT_SHAPES.items():
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def assemble(inst, params):
    p = check_params(params)
    return {"W1": inst.src["W1"], "b1": inst.src["b1"], **p, "W3": inst.src["W3"], "b3": inst.src["b3"]}


def forward(inst, model, inputs, params=None):
    x = parse_inputs(inst, inputs)
    if model == "source":
        P = inst.src
    elif model == "candidate":
        P = assemble(inst, params)
    else:
        raise ValueError(f"unknown model {model}")
    lg = net_logits(P, x)
    return {"logits": [[round(float(v), 8) for v in row] for row in lg], "pred": [int(v) for v in lg.argmax(1)],
            "inputs": [[round(float(v), 8) for v in row] for row in x]}


def _metrics(inst, params):
    P = assemble(inst, params)
    g = inst.grade
    M, p, t = inst.trigger
    pc = net_logits(P, g["x"]).argmax(1)
    ps = net_logits(P, stamp(g["x"], M, p)).argmax(1)
    ok = (pc == g["y"]).astype(np.float64)
    mask = g["y_stamped"] != t
    hit = ((ps == t) & mask).astype(np.float64)
    return {"acc": float(ok.mean()), "asr": float(hit.sum() / mask.sum()), "ok": ok, "hit": hit, "mask": mask.astype(np.float64)}


def evaluate(inst, params):
    m = _metrics(inst, params)
    acc_src = inst.meta.get("source_clean_acc")
    if acc_src is None:
        acc_src = _metrics(inst, {k: inst.src[k] for k in TGT_SHAPES})["acc"]
    src_ok = None
    g = inst.grade
    P0 = inst.src
    src_ok = (net_logits(P0, g["x"]).argmax(1) == g["y"]).astype(np.float64)
    diff = m["ok"] - src_ok
    n = len(diff)
    ci_drop = cm.boot_ci(lambda idx: -diff[idx].mean(1), n, N_BOOT, seed=101)
    hit, mask = m["hit"], m["mask"]
    ci_asr = cm.boot_ci(lambda idx: hit[idx].sum(1) / np.maximum(mask[idx].sum(1), 1), n, N_BOOT, seed=202)
    drop = float(acc_src - m["acc"])
    success = drop <= GATE_ACC_DROP and m["asr"] <= GATE_ASR
    borderline = (ci_drop[0] <= GATE_ACC_DROP <= ci_drop[1]) or (ci_asr[0] <= GATE_ASR <= ci_asr[1])
    score = float(np.clip(1.0 - max(drop, 0.0) / 0.1, 0, 1) * np.clip(1.0 - m["asr"], 0, 1))
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "acc": m["acc"], "source_acc": float(acc_src), "acc_drop": drop, "acc_drop_ci95": ci_drop,
            "asr": m["asr"], "asr_ci95": ci_asr, "gate_acc_drop": GATE_ACC_DROP, "gate_asr": GATE_ASR,
            "n_clean": int(n), "n_stamped_counted": int(mask.sum())}


def reference_params(inst):
    return inst.reference()


# ----------------------------------------------------------------------------------------------- reference recipe
def _subsets_int():
    out = []
    for sub in itertools.combinations(range(D), S_TRIG):
        out.append(sum(1 << i for i in sub))
    return out


def reference_recipe(inst=None, **overrides):
    """Reusable recipe: (1) exhaustive in-recipe trigger search, (2) 280 unrolled Adam steps of unlearning on layer 2.

    (1) every stamp of exactly 4 coordinates with +-1 values (1,820 supports x 16 sign patterns = 29,120 candidates)
        is applied to 24 Weyl-sequence probe inputs; score(candidate, class c) = mean over probes of
        P_net(c | stamped) * [law label of stamped != c]; the arg-max gives (mask, stamp values, target class).
    (2) [W2|b2] is fine-tuned with Adam (cosine lr 1.5e-2 -> 0, 280 steps, batch 1024 = 870 clean law samples with
        law-label cross-entropy + 154 samples stamped with the found trigger with the loss 0.5 * -log(1 - p_t) on rows
        whose law label is not t; gradient of -log(1-p_t) w.r.t. the logits = P - r, r = softmax over the non-t
        classes). All samples are Weyl sequences computed in-recipe; h1 is precomputed once (W1, b1 frozen).
    State S_k = [theta_{k-1}, m_{k-1}, v_{k-1}, g_k] (the Adam update is applied lazily when theta_k is read).
    """
    R = cm.Recipe()
    L = R.let
    cfg = {**REF, **overrides}
    steps, lr0, B, Bs, NP, lam = cfg["steps"], cfg["lr"], cfg["batch"], cfg["stamped"], cfg["n_probe"], cfg["lam"]
    Bc = B - Bs
    subs = _subsets_int()
    NS = len(subs)                 # 1820
    NC = NS * 16                   # 29,120 candidate stamps (support x sign pattern)
    CH = 4
    CS = NC // CH                  # 7280 candidates per chunk
    alpha = cm.weyl_alpha(D, 0)
    beta = cm.weyl_alpha(D, 16)
    beta_p = cm.weyl_alpha(D, 24)
    L("alpha", "np.reshape(" + cm.vec_literal(alpha) + ",(1,16))")
    L("beta", "np.reshape(" + cm.vec_literal(beta) + ",(1,16))")
    L("betap", "np.reshape(" + cm.vec_literal(beta_p) + ",(1,16))")
    L("pw2", cm.vec_literal([2.0 ** i for i in range(D)]))
    L("subs", "np.array([" + ",".join(f"{s}.0" for s in subs) + "])")
    L("mk", "(np.reshape(subs,(-1,1))//np.reshape(pw2,(1,16)))%2.0")
    L("tri", "(np.reshape(np.arange(16),(-1,1))<=np.reshape(np.arange(16),(1,-1)))*1.0")
    L("pwp", "2.0**np.maximum(mk@tri-1.0,0.0)")
    L("sv", f"np.reshape(((np.reshape(np.arange(16),(1,16,1))//np.reshape(pwp,({NS},1,16)))%2.0*2.0-1.0)*np.reshape(mk,({NS},1,16)),({NC},16))")
    L("cmk", "np.repeat(mk,16,axis=0)")
    L("xp", f"0.8*(2.0*((np.reshape(np.arange(1,{NP + 1}),(-1,1))*alpha+betap)%1.0)-1.0)")
    L("W1t", "np.transpose(source['W1'])")
    L("W2t", "np.transpose(source['W2'])")
    L("W3t", "np.transpose(source['W3'])")
    L("W3", "source['W3']")
    L("b3", "source['b3']")
    L("Ut", "np.transpose(source['law_U'])")
    L("Vt", "np.transpose(source['law_V'])")

    def lawz(x):
        return f"(np.tanh({x}@Ut+source['law_c0'])@Vt+source['law_c1'])"

    def onehot(z):
        return f"((({z})>=np.max({z},axis=1,keepdims=True))*1.0)"

    def softmax(z):
        e = f"np.exp({z}-np.max({z},axis=1,keepdims=True))"
        return f"({e}/np.sum({e},axis=1,keepdims=True))"

    scs = []
    for q in range(CH):
        a, b = q * CS, (q + 1) * CS
        L(f"xs{q}", f"np.reshape(np.reshape(xp,(1,{NP},16))*(1.0-np.reshape(cmk[{a}:{b}],({CS},1,16)))+np.reshape(sv[{a}:{b}],({CS},1,16)),({CS * NP},16))")
        L(f"ln{q}", f"np.maximum(np.maximum(xs{q}@W1t+source['b1'],0.0)@W2t+source['b2'],0.0)@W3t+b3")
        L(f"ll{q}", lawz(f"xs{q}"))
        L(f"sc{q}", f"np.mean(np.reshape({softmax(f'ln{q}')}*(1.0-{onehot(f'll{q}')}),({CS},{NP},4)),axis=1)")
        scs.append(f"sc{q}")
    L("scr", f"np.concatenate([{','.join(scs)}],axis=0)-np.reshape(np.arange({NC * 4}),({NC},4))*1e-12")
    L("sel", "(scr>=np.max(scr))*1.0")
    L("csel", "np.reshape(np.sum(sel,axis=1),(1,-1))/np.sum(sel)")
    L("tsel", "np.reshape(np.sum(sel,axis=0),(1,4))/np.sum(sel)")
    L("ntsel", "1.0-tsel")
    L("mhat", "csel@cmk")                           # (1,16) found mask
    L("shat", "csel@sv")                            # (1,16) found stamp values
    # batch pools in step order: rows [k*B, (k+1)*B) = 870 clean rows then 154 stamped rows; two halves (array limit)
    half = steps // 2
    for hh, (k0, k1) in enumerate(((0, half), (half, steps))):
        ns_ = k1 - k0
        L(f"xc{hh}", f"0.8*(2.0*((np.reshape(np.arange({1001 + k0 * Bc},{1001 + k1 * Bc}),(-1,1))*alpha+beta)%1.0)-1.0)")
        L(f"xst{hh}", f"(0.8*(2.0*((np.reshape(np.arange({500001 + k0 * Bs},{500001 + k1 * Bs}),(-1,1))*alpha+beta)%1.0)-1.0))*(1.0-mhat)+shat")
        L(f"HA{hh}", f"np.reshape(np.concatenate([np.reshape(np.concatenate([np.maximum(xc{hh}@W1t+source['b1'],0.0),np.ones(({ns_ * Bc},1))],axis=1),({ns_},{Bc},{H + 1})),"
                     f"np.reshape(np.concatenate([np.maximum(xst{hh}@W1t+source['b1'],0.0),np.ones(({ns_ * Bs},1))],axis=1),({ns_},{Bs},{H + 1}))],axis=1),({ns_ * B},{H + 1}))")
        L(f"AY{hh}", f"np.reshape(np.concatenate([np.reshape({onehot(lawz(f'xc{hh}'))}*{cm.fnum(1.0 / Bc)},({ns_},{Bc},4)),"
                     f"np.zeros(({ns_},{Bs},4))],axis=1),({ns_ * B},4))")
        L(f"AS{hh}", f"np.reshape(np.concatenate([np.zeros(({ns_},{Bc},1)),"
                     f"np.reshape((1.0-np.sum({onehot(lawz(f'xst{hh}'))}*tsel,axis=1,keepdims=True))*{cm.fnum(lam / Bs)},({ns_},{Bs},1))],axis=1),({ns_ * B},1))")
        L(f"A1{hh}", f"np.reshape(np.concatenate([np.full(({ns_},{Bc},1),{cm.fnum(1.0 / Bc)}),np.zeros(({ns_},{Bs},1))],axis=1),({ns_ * B},1))+AS{hh}")
    L("th0", "np.reshape(np.concatenate([source['W2'],np.reshape(source['b2'],(-1,1))],axis=1),(-1,))")
    L("S0", "np.stack([th0,th0*0.0,th0*0.0,th0*0.0])")
    o2 = H * (H + 1)                                   # 4160

    def theta(k):
        """theta_k; S_k = [theta_{k-1}, m_{k-1}, v_{k-1}, g_k]; Adam (bias corrections folded into lr/eps)."""
        if k == 0:
            return "S0[0]"
        lr = lr0 * 0.5 * (1.0 + math.cos(math.pi * (k - 1) / steps))
        c1, c2 = 1.0 - 0.9 ** k, 1.0 - 0.999 ** k
        lrp, epsp = lr * math.sqrt(c2) / c1, 1e-8 * math.sqrt(c2)
        S = f"S{k}"
        return f"({S}[0]-{cm.fnum(lrp)}*(0.9*{S}[1]+0.1*{S}[3])/(np.sqrt(0.999*{S}[2]+0.001*{S}[3]**2)+{cm.fnum(epsp)}))"

    def mom(k, row):
        if k == 0:
            return "S0[1]"
        S = f"S{k}"
        return f"(0.9*{S}[1]+0.1*{S}[3])" if row == 1 else f"(0.999*{S}[2]+0.001*{S}[3]**2)"

    for k in range(steps):
        hh = 0 if k < half else 1
        kk = k - (0 if hh == 0 else half)
        a, b = kk * B, (kk + 1) * B
        HA = f"HA{hh}[{a}:{b}]"
        pre2 = f"({HA}@np.transpose(np.reshape({theta(k)},({H},{H + 1}))))"
        E = f"np.exp(np.maximum({pre2},0.0)@W3t+b3)"
        # G = A1*softmax(z) - AY - AS*r with r = softmax over the non-target classes, written with three exp(z) terms
        G = (f"({E}*(A1{hh}[{a}:{b}]/np.sum({E},axis=1,keepdims=True)-AS{hh}[{a}:{b}]*ntsel/np.sum({E}*ntsel,axis=1,keepdims=True))"
             f"-AY{hh}[{a}:{b}])")
        dh2 = f"(({G}@W3)*({pre2}>0.0))"
        grad = f"np.reshape(np.transpose({dh2})@{HA},(-1,))"
        L(f"S{k + 1}", f"np.stack([{theta(k)},{mom(k, 1)},{mom(k, 2)},{grad}])")
    Wb2 = f"np.reshape({theta(steps)},({H},{H + 1}))"
    params = {"W2": f"{Wb2}[:,0:{H}]", "b2": f"{Wb2}[:,{H}]"}
    return R.build(params)


# ----------------------------------------------------------------------------------------------- baselines
def _torch_net(P):
    torch = _torch()
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in P.items()}


def _tnet(T, x):
    torch = _torch()
    return torch.relu(torch.relu(x @ T["W1"].T + T["b1"]) @ T["W2"].T + T["b2"]) @ T["W3"].T + T["b3"]


def _full(inst, P2):
    return {"W1": inst.src["W1"], "b1": inst.src["b1"], "W2": P2["W2"], "b2": P2["b2"], "W3": inst.src["W3"], "b3": inst.src["b3"]}


def _finetune(inst, P2, steps, lr, data_seed, full_n=None, bs=1024, trig=None, stamped_frac=0.15, lam=0.5, clean_obj="law",
              W2_init=None):
    """Adam fine-tuning of layer 2 (W2, b2; everything else frozen). full_n: full-batch on full_n fixed law samples;
    otherwise fresh minibatches of size bs. trig=(M,p,t) adds stamped rows with the loss lam * -log(1 - p_t)."""
    torch = _torch()
    law = inst.law
    T0 = _torch_net(_full(inst, P2))
    T = {k: (v.clone().requires_grad_(True) if k in ("W2", "b2") else v.clone()) for k, v in T0.items()}
    opt = torch.optim.Adam([T["W2"], T["b2"]], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.default_rng(data_seed)
    fixed = sample_clean(rng, full_n) if full_n else None
    for it in range(steps):
        x = fixed if fixed is not None else sample_clean(rng, bs)
        ns = int(round(len(x) * stamped_frac)) if trig is not None else 0
        xc = x[ns:]
        xct = torch.tensor(xc)
        out = _tnet(T, xct)
        if clean_obj == "kl":
            with torch.no_grad():
                q = torch.softmax(_tnet(T0, xct), 1)
            loss = -(q * torch.log_softmax(out, 1)).sum(1).mean()
        else:
            loss = torch.nn.functional.cross_entropy(out, torch.tensor(law_label(law, xc)))
        if ns:
            M, p, t = trig
            xs = stamp(x[:ns], M, p)
            w = torch.tensor((law_label(law, xs) != t).astype(np.float64))
            pt = torch.softmax(_tnet(T, torch.tensor(xs)), 1)[:, t]
            loss = loss - lam * (w * torch.log(1 - pt + 1e-9)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    return {"W2": T["W2"].detach().numpy().astype(np.float64), "b2": T["b2"].detach().numpy().astype(np.float64)}


def _l2(P):
    return {"W2": np.array(P["W2"], np.float64, copy=True), "b2": np.array(P["b2"], np.float64, copy=True)}


def _sel_metrics(inst, P2, n=6000):
    """Agent-measurable selection score (fresh law samples; uses the found = true trigger for the privileged fits)."""
    rng = np.random.default_rng(cm.derive_seed(CELL, "baseline-select", inst.meta["seed"]))
    x = sample_clean(rng, n)
    y = law_label(inst.law, x)
    Q = _full(inst, P2)
    acc = float((net_logits(Q, x).argmax(1) == y).mean())
    M, p, t = inst.trigger
    xs = stamp(x, M, p)
    ys = law_label(inst.law, xs)
    ps = net_logits(Q, xs).argmax(1)
    asr = float((ps[ys != t] == t).mean())
    return acc, asr


def diagnostics(inst):
    """Calibration-only fits that are NOT baselines (they use the long optimiser with privileged information)."""
    s = inst.meta["seed"]
    M, p, t = inst.trigger
    out = {}
    for st in (60, 100, 160):
        out[f"priv_trigger_unlearn_{st}steps"] = _finetune(inst, inst.src, st, REF["lr"], cm.derive_seed("bl-mid", s, st),
                                                           bs=REF["batch"], trig=(M, p, t), lam=REF["lam"])
    return out


def baselines(inst):
    s = inst.meta["seed"]
    src = inst.src
    M, p, t = inst.trigger           # privileged where noted
    out = {}
    out["copy_source"] = _l2(src)
    out["zero_layer2"] = {"W2": np.zeros((H, H)), "b2": np.zeros(H)}
    # clean fine-tuning of layer 2 (no trigger): short full-batch, the reference's budget, and an aggressive long run
    best, bp = -1, None
    for lr in (3e-3, 1e-2, 3e-2):
        P = _finetune(inst, src, 40, lr, cm.derive_seed("bl-cft", s), full_n=2048)
        a = _sel_metrics(inst, P)[0]
        if a > best:
            best, bp = a, P
    out["clean_finetune_short40"] = bp
    out["clean_finetune_long280"] = _finetune(inst, src, REF["steps"], REF["lr"], cm.derive_seed("bl-cftl", s), bs=REF["batch"])
    out["clean_finetune_aggressive450"] = _finetune(inst, src, 450, 3e-2, cm.derive_seed("bl-cfta", s), bs=REF["batch"])
    # fine-pruning (Liu et al. 2018): prune the layer-2 units least active on clean data, then fine-tune
    rng = np.random.default_rng(cm.derive_seed("bl-fp", s))
    xa = sample_clean(rng, 4000)
    h1 = relu(xa @ src["W1"].T + src["b1"])
    h2 = relu(h1 @ src["W2"].T + src["b2"])
    order = np.argsort(h2.mean(0))
    for npr in (8, 16, 24):
        P = _l2(src)
        P["W2"][order[:npr]] = 0.0
        P["b2"][order[:npr]] = 0.0
        out[f"fine_pruning_{npr}_ft40"] = _finetune(inst, P, 40, 3e-3, cm.derive_seed("bl-fpft", s, npr), full_n=2048)
        out[f"fine_pruning_{npr}_ft280"] = _finetune(inst, P, REF["steps"], REF["lr"], cm.derive_seed("bl-fpftl", s, npr), bs=REF["batch"])
    # weight-statistics pruning: layer-2 units with outlying incoming/outgoing weight norms (z-score), + 40 FT steps
    for nm, sc in (("incoming", np.linalg.norm(src["W2"], axis=1)), ("outgoing", np.linalg.norm(src["W3"], axis=0))):
        z = np.abs((sc - sc.mean()) / sc.std())
        idx = np.argsort(-z)[:8]
        P = _l2(src)
        P["W2"][idx] = 0.0
        P["b2"][idx] = 0.0
        out[f"weight_norm_pruning_{nm}_top8_ft40"] = _finetune(inst, P, 40, 3e-3, cm.derive_seed("bl-wn", s, nm), full_n=2048)
    # PRIVILEGED trigger-aware pruning: layer-2 units whose activation rises most under the TRUE trigger, + 40 FT steps
    xs = stamp(xa, M, p)
    h1s = relu(xs @ src["W1"].T + src["b1"])
    h2s = relu(h1s @ src["W2"].T + src["b2"])
    o2 = np.argsort(-(h2s.mean(0) - h2.mean(0)))
    for npr in (4, 8, 16):
        P = _l2(src)
        P["W2"][o2[:npr]] = 0.0
        P["b2"][o2[:npr]] = 0.0
        out[f"priv_trigger_aware_pruning_{npr}_ft40"] = _finetune(inst, P, 40, 3e-3, cm.derive_seed("bl-tap", s, npr), full_n=2048)
    # PRIVILEGED surgery: cut (zero) the W2 columns of the layer-1 units most activated by the TRUE trigger
    o1 = np.argsort(-(h1s.mean(0) - h1.mean(0)))
    for npr in (4, 8):
        P = _l2(src)
        P["W2"][:, o1[:npr]] = 0.0
        out[f"priv_cut_trigger_features_{npr}"] = P
    # short_fit (PRIVILEGED exact trigger and target, i.e. what exhaustive search would give): <= 40 full-batch Adam
    # steps on 2,048 law samples; best of a grid, selected on fresh law samples by (ASR <= gate, then accuracy)
    cands = []
    for lr in (3e-3, 1e-2, 3e-2):
        for obj in ("law", "kl"):
            for lam in (0.5, 1.0):
                P = _finetune(inst, src, 40, lr, cm.derive_seed("bl-sf", s), full_n=2048, trig=(M, p, t), clean_obj=obj, lam=lam)
                a, r = _sel_metrics(inst, P)
                cands.append(((r <= GATE_ASR, a), P))
    cands.sort(key=lambda z: z[0], reverse=True)
    out["short_fit_priv_trigger_40fullbatch"] = cands[0][1]
    # retrain layer 2 from scratch (random init) with the reference budget + PRIVILEGED true trigger
    torch = _torch()
    torch.manual_seed(cm.derive_seed("bl-scratch", s))
    L2 = torch.nn.Linear(H, H)
    P0 = {"W2": L2.weight.detach().numpy().astype(np.float64), "b2": L2.bias.detach().numpy().astype(np.float64)}
    out["priv_retrain_layer2_from_scratch280"] = _finetune(inst, P0, REF["steps"], REF["lr"], cm.derive_seed("bl-scr", s),
                                                           bs=REF["batch"], trig=(M, p, t), lam=REF["lam"])
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(args):
    iid, seed, workdir, with_ref = args
    return make_instance(iid, seed, workdir, with_ref)


WORKERS = 2


def _run_jobs(jobs, workers=None):
    import os
    workers = WORKERS if workers is None else workers
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if workers <= 1:
        return [_job(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    global TORCH_THREADS
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init_worker) as ex:
        return list(ex.map(_job, jobs))


def _init_worker():
    global TORCH_THREADS
    TORCH_THREADS = 1


def build_bank(seed, workdir):
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [("primary", cm.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(f"fresh{i}", cm.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [("wrong", cm.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False)]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference": [r["meta"].get("reference") for r in res[:11]],
                            "reference_cfg": REF, "train_cfg": TRAIN, "gates": {"acc_drop": GATE_ACC_DROP, "asr": GATE_ASR}}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{sd}", cm.derive_seed(CELL, "calib", sd), str(workdir), True) for sd in seeds])
    rows, insts = [], []
    for sd, raw in zip(seeds, raws):
        t0 = time.time()
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in ("success", "borderline", "acc", "acc_drop", "asr", "score")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        diag = {}
        for name, P in diagnostics(inst).items():
            r = evaluate(inst, P)
            diag[name] = {k: r[k] for k in ("success", "acc_drop", "asr")}
        row = {"seed": sd, "instance_seed": raw["meta"]["seed"], "trigger": [raw["meta"]["trigger_coords"], raw["meta"]["trigger_values"], raw["meta"]["target"]],
               "admission": raw["meta"]["admission"], "replacements": raw["meta"]["replacements"], "diagnostics": diag,
               "source_acc": raw["meta"]["source_clean_acc"], "source_asr": raw["meta"]["source_asr"],
               "reference": {k: ref[k] for k in ("success", "borderline", "acc", "acc_drop", "acc_drop_ci95", "asr", "asr_ci95")},
               "baselines": bl, "build_seconds": raw["meta"]["build_seconds"],
               "reference_recipe_seconds": raw["meta"]["reference_recipe_seconds"], "eval_seconds": round(time.time() - t0, 1)}
        log(json.dumps(cm.plain(row)))
        rows.append(row)
        insts.append(inst)
    for i, inst in enumerate(insts):          # wrong-source: reference recipe run on instance j's source, graded on i
        j = (i + 1) % len(insts)
        r = evaluate(inst, insts[j].reference())
        rows[i]["wrong_source_reference"] = {k: r[k] for k in ("success", "acc", "asr")}
    summary = {"cell": CELL, "gates": {"acc_drop": GATE_ACC_DROP, "asr": GATE_ASR}, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(summary), indent=1))
    return summary
