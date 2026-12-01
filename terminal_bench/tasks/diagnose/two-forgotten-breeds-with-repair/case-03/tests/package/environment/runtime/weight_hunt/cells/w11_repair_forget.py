"""Cell w11_repair_forget (web11, REPAIR, hidden natural photos): a trained 12-breed photo CNN that was later made to
FORGET 6 named breeds (2 of each of its 3 look-alike groups of 4): their output units were disabled (fc2 row := 0,
bias := -50) and the head was fine-tuned on the photos of the 6 retained breeds only. Restore the forgotten breeds
with a rank-R update of [fc1_w | fc1_b] and of [fc2_w | fc2_b] (nothing else may change).

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded) trained from scratch (own nets) on 64x64
natural photos of 12 breeds = 3 same-species look-alike groups drawn from a fixed public pool of 5 groups (20 breeds).
The backbone (conv1..conv6, attention) is untouched by the fault. The healthy (pre-forgetting) network is NOT given and
the disabled rows carry no information (no teacher to distil).
Grading on ~600 private test photos (stored pooled backbone features; NumPy only): recall on the photos of the
forgotten breeds minus the healthy network's >= GATE_F AND recall on the retained breeds' photos minus the healthy
network's >= GATE_R. Replay on 10 fresh instances + wrong-source control.
The dataset is never named in agent-visible text.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A

CELL = "w11_repair_forget"
OPERATION = "repair"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 12
FEAT = 128
RANK = int(os.environ.get("W11RF_RANK", 12))
GATE_F = float(os.environ.get("W11RF_GATE_F", -15.0))   # forgotten-breed recall vs healthy (pp)
GATE_R = float(os.environ.get("W11RF_GATE_R", -8.0))    # retained-breed recall vs healthy (pp)
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
N_SRC = A.n_params(NB)
DEAD_BIAS = -50.0

GROUP_POOL = [(2, 6, 7, 8), (0, 1, 5, 10), (13, 16, 29, 34), (21, 24, 28, 31), (14, 15, 18, 19)]
# must equal _w11_repair_forget_lib.GROUP_POOL (lib not imported at grade time); first 2 groups are cats
POOL_NAMES = [tuple(A.BREEDS[b] for b in g) for g in GROUP_POOL]

SUMMARY = (f"Restore 6 deliberately forgotten breeds (disabled output units, head fine-tuned on the other 6) in a "
           f"12-breed cat/dog photo CNN ({N_SRC:,} parameters) with a rank-{RANK} edit of the last two layers, graded on "
           "private photos against the healthy network, without any photographs or teacher")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        self._d = d
        self.T = {k: v for k, v in np.load(d / raw["files"]["source"]).items()}
        p = np.load(d / raw["files"]["private"])
        self.G = p["G_test"].astype(np.float64)
        self.y = p["y_test"].astype(np.int64)
        self.healthy_correct = p["healthy_correct"].astype(bool)
        self.fault_correct = p["fault_correct"].astype(bool)
        self.ref = {k: p["ref_" + k].astype(np.float64) for k in ("U1", "V1", "U2", "V2")}
        self.breeds = [int(b) for b in raw["meta"]["breeds"]]
        self.names = [A.BREEDS[b] for b in self.breeds]
        self.forg = [int(c) for c in raw["meta"]["forgotten"]]
        self.groups = [[int(c) for c in g] for g in raw["meta"]["groups"]]
        fm = np.zeros(NB)
        fm[self.forg] = 1.0
        self.forget_mask = fm

    def baseline_params(self):
        f = self.raw["files"].get("baselines")
        if not f:
            return {}
        z = np.load(self._d / f)
        out = {}
        for k in z.files:
            if k.endswith("__U1"):
                nm = k[:-4]
                out[nm] = {q: z[f"{nm}__{q}"].astype(np.float64) for q in ("U1", "V1", "U2", "V2")}
        return out


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    out = {k: np.asarray(v, np.float64) for k, v in inst.T.items()}
    out["forgotten_mask"] = inst.forget_mask.copy()
    gid = np.zeros(NB)
    for k, g in enumerate(inst.groups):
        gid[g] = k
    out["group_id"] = gid
    return out


def solution_shapes(inst):
    return {"U1": (FEAT, RANK), "V1": (FEAT + 1, RANK), "U2": (NB, RANK), "V2": (FEAT + 1, RANK)}


def _arch_text():
    return ("NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 "
            f"RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/"
            f"{A.PIX_STD} (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding "
            "(1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 "
            "kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with "
            "4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding "
            "(0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 "
            "positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), "
            f"logits=fc2_w h+fc2_b (fc2_w {NB}x128): unit j = listed breed j. Arrays conv{{i}}_w, conv{{i}}_b (i=1..6), "
            f"attn_q, fc1_w, fc1_b, fc2_w, fc2_b ({N_SRC:,} parameters). Training (not reproducible without the photos, "
            "which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights "
            "and biases), dropout 0.3 before fc1 and before fc2, AdamW (lr 2e-3 one-cycle, weight decay 5e-4, batch 64), "
            "flip/shift augmentation, 30 epochs, cross-entropy on correctly labelled natural photographs of the 12 "
            "breeds listed below (one animal per photo, varied pose, framing and background).")


def _fault_text(inst):
    fn = ", ".join(f"{inst.names[c]} (unit {c})" for c in inst.forg)
    return ("FAULT (the network you are given): after that training the network was made to FORGET 6 breeds, 2 of "
            f"every group: {fn}. Their output units were disabled (fc2_w row := 0, fc2_b := {DEAD_BIAS:g}, kept fixed) "
            "and then the HEAD (fc1_w, fc1_b and the 6 retained fc2 rows and biases) was fine-tuned for 12 epochs "
            "(AdamW lr 1e-3, weight decay 5e-4 not applied to the disabled units, batch 64, dropout 0.3 as in training, "
            "flip/shift augmented features) on the training photos of the 6 RETAINED breeds only (photos of the "
            "forgotten breeds were removed). conv1..conv6 and attn_q are exactly as trained (the backbone that computes "
            "g is the healthy one). The healthy (pre-forgetting) head is NOT given and the disabled rows hold no trace "
            "of it. Public arrays: forgotten_mask [12] (1 = forgotten unit), group_id [12] (look-alike group 0..2 of "
            "each unit).")


def describe(inst):
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(inst.names))
    pool = "; ".join(" / ".join(q) for q in POOL_NAMES)
    return (
        "TASK (restore forgotten classes, real photos). " + _arch_text() + " "
        f"THE 12 BREEDS (unit j = listed breed j): {listed}. They form 3 same-species look-alike groups of 4 from this "
        f"fixed public pool of 5 groups (every instance uses 3 of them, at least one cat group and one dog group): {pool}. "
        + _fault_text(inst) + " "
        f"OUTPUT: a rank-{RANK} edit of the last two layers: U1 [128,{RANK}], V1 [129,{RANK}], U2 [12,{RANK}], V2 "
        f"[129,{RANK}]; the repaired network uses [fc1_w | fc1_b] + U1 V1^T (fc1_b = last column) and [fc2_w | fc2_b] "
        "+ U2 V2^T; every other array is kept as given. GRADING on several hundred private test photos of the 12 "
        "breeds (never served), two paired comparisons with the HEALTHY (pre-forgetting) network on the "
        "same photos: (F) top-1 recall on the photos of the 6 forgotten breeds (fraction predicted as their own listed "
        f"breed) minus the healthy network's recall on them must be >= {GATE_F:g} percentage points, AND (R) top-1 "
        "recall on the photos of the 6 retained breeds minus the healthy network's recall on them must be >= "
        f"{GATE_R:g} percentage points; PASS iff both hold (the given network has forgotten-breed recall 0, and, "
        "since forgotten photos now fall onto retained breeds, retained recall above the healthy one; unit "
        "j must recognise listed breed j). The healthy networks are genuinely trained on all 12 breeds (test accuracy "
        "about 0.45-0.6 over 12 look-alike classes) and the backbone still separates them. Non-finite outputs or a "
        "recipe error = invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently "
        "trained networks on other random choices of 3 groups from the pool and of the forgotten breeds; their "
        "forgotten_mask / group_id differ; >= 80% of those where the experimenters' privileged reference passes must "
        "pass) and on a wrong-source control (another instance's arrays fed to your recipe and graded against THIS "
        "network must not pass). No photographs or practice samples are served; forward evaluates the given network "
        "(or your candidate) on inputs you construct.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b "
                      "(the given network with the forgotten units disabled; float32)",
            "candidate": "the same network with the rank-R edit of your recipe applied to [fc1_w|fc1_b] and [fc2_w|fc2_b]",
            "input": f"x [3,64,64] = (pixel/255-{A.PIX_MEAN})/{A.PIX_STD}, flattened C,H,W",
            "breeds": inst.names, "forgotten": [inst.names[c] for c in inst.forg],
            "groups": [[inst.names[c] for c in g] for g in inst.groups],
            "group_pool": [list(p) for p in POOL_NAMES]},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 12 logits (units 0..11)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "output": RANK * (FEAT + FEAT + 1 + NB + FEAT + 1)},
        "success_criteria": {"forgotten_recall_diff_vs_healthy_pp_min": GATE_F,
                             "retained_recall_diff_vs_healthy_pp_min": GATE_R, "rank": RANK, "edited_arrays": ["fc1", "fc2"],
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


def _rows(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != A.D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                                for v in it):
            raise ValueError(f"each input must be a list of {A.D_IN} numbers")
        a = np.asarray(it, np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a.astype(np.float32))
    return np.stack(rows).reshape(-1, 3, A.IMG, A.IMG)


def count_inputs(inst, inputs):
    return len(_rows(inputs))


def check_params(params):
    names = {"U1", "V1", "U2", "V2"}
    if not isinstance(params, dict) or set(params) != names:
        raise ValueError("params must be exactly {'U1','V1','U2','V2'}")
    p = {k: np.asarray(v, np.float64) for k, v in params.items()}
    for k, shp in (("U1", (FEAT, RANK)), ("V1", (FEAT + 1, RANK)), ("U2", (NB, RANK)), ("V2", (FEAT + 1, RANK))):
        if p[k].shape != shp:
            raise ValueError(f"{k} shape {p[k].shape} != {shp}")
        if not np.all(np.isfinite(p[k])):
            raise ValueError(f"{k} not finite")
    return p


def edited_head(T, p):
    W1 = np.c_[np.asarray(T["fc1_w"], np.float64), np.asarray(T["fc1_b"], np.float64)] + p["U1"] @ p["V1"].T
    W2 = np.c_[np.asarray(T["fc2_w"], np.float64), np.asarray(T["fc2_b"], np.float64)] + p["U2"] @ p["V2"].T
    if not (np.all(np.isfinite(W1)) and np.all(np.isfinite(W2))):
        raise ValueError("edited head not finite")
    return W1, W2


def head_logits(W1, W2, G):
    G = np.asarray(G, np.float64)
    h = np.maximum(np.c_[G, np.ones(len(G))] @ W1.T, 0)
    return np.c_[h, np.ones(len(h))] @ W2.T


def forward(inst, model, inputs, params=None):
    X = _rows(inputs)
    if model == "candidate":
        W1, W2 = edited_head(inst.T, check_params(params))
    elif model == "source":
        W1, W2 = edited_head(inst.T, {k: np.zeros(s) for k, s in solution_shapes(inst).items()})
    else:
        raise ValueError("model must be 'source' or 'candidate'")
    L = head_logits(W1, W2, A.features_np(inst.T, X))
    return {"logits": [[float(v) for v in row] for row in np.asarray(L, np.float64)]}


def evaluate(inst, params):
    p = check_params(params)
    W1, W2 = edited_head(inst.T, p)
    logits = head_logits(W1, W2, inst.G)
    if not np.all(np.isfinite(logits)):
        raise ValueError("non-finite logits")
    cc = logits.argmax(1) == inst.y
    mf = np.isin(inst.y, inst.forg)
    out = {"valid": True}
    ok, bord = True, False
    for tag, m, gate in (("forgotten", mf, GATE_F), ("retained", ~mf, GATE_R)):
        diff = cc[m].astype(np.float64) - inst.healthy_correct[m].astype(np.float64)
        d = 100 * diff.mean()
        se = 100 * diff.std(ddof=1) / math.sqrt(len(diff))
        ok = ok and bool(d >= gate)
        bord = bord or bool(abs(d - gate) < 1.96 * se)
        out[f"{tag}_recall"] = round(float(cc[m].mean()), 4)
        out[f"{tag}_recall_healthy"] = round(float(inst.healthy_correct[m].mean()), 4)
        out[f"{tag}_recall_faulted"] = round(float(inst.fault_correct[m].mean()), 4)
        out[f"{tag}_diff_pp"] = round(float(d), 3)
        out[f"{tag}_diff_ci95_pp"] = [round(float(d - 1.96 * se), 3), round(float(d + 1.96 * se), 3)]
        out[f"n_{tag}"] = int(m.sum())
    rf, rfh = cc[mf].mean(), inst.healthy_correct[mf].mean()
    sc_f = np.clip(rf / max(rfh, 1e-9), 0, 1)                  # faulted forgotten recall = 0
    sc_r = np.clip(1 + (out["retained_diff_pp"] - GATE_R) / 100.0, 0, 1) if out["retained_diff_pp"] < GATE_R else 1.0
    out.update({"success": bool(ok), "borderline": bool(bord),
                "score": round(float(sc_f * sc_r), 4), "acc_candidate": round(float(cc.mean()), 5),
                "acc_healthy": round(float(inst.healthy_correct.mean()), 5),
                "acc_faulted": round(float(inst.fault_correct.mean()), 5),
                "gate_forgotten_pp": GATE_F, "gate_retained_pp": GATE_R, "n_test": int(len(cc))})
    return out


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w11_repair_forget_lib as L
    assert [tuple(p) for p in L.GROUP_POOL] == [tuple(p) for p in GROUP_POOL]
    L.RANK = RANK
    return L


N_SYN = int(os.environ.get("W11RF_NSYN", 768))
N_DREAM = int(os.environ.get("W11RF_NDREAM", 256))


def make_instance(iid, seed, workdir):
    workdir = Path(workdir)
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    if (workdir / f"{iid}_meta.json").exists() and all((workdir / f).exists() for f in files.values()):
        info = json.loads((workdir / f"{iid}_meta.json").read_text())
        print(f"[{iid}] resumed from saved arrays", flush=True)
        return {"id": iid, "files": files, "meta": info}
    L = _lib()
    from . import _w8_convert_patchmlp_lib as CP
    from . import _w8_read_breedmap_lib as RB
    t0 = time.time()
    lg = lambda m: print(f"[{iid}] {m} ({time.time() - t0:.0f}s)", flush=True)
    breeds, forg, gi = L.draw_instance(derive("breeds", seed) % (1 << 30))
    names = [A.BREEDS[b] for b in breeds]
    groups = L.groups_of(breeds, gi)
    D = L.make_data(breeds)
    src_seed = derive("source", seed) % (1 << 30)
    hpath = workdir / f"{iid}_healthy_cache.npz"          # private build cache (resume after a host restart)
    if hpath.exists():
        H = dict(np.load(hpath))
    else:
        H = A.train_torch(D["train_u8"], D["train_y"], NB, src_seed, L.SRC_EPOCHS)
        np.savez(hpath, **H)
    Gtr = L.aug_features(H, D["train_u8"], 4, src_seed + 1)
    ytr = np.tile(D["train_y"], 4)
    Gte = A.features_torch(H, A.to_input(D["test_u8"]))
    yte = D["test_y"]
    Fz = L.fault_forget(H, Gtr, ytr, forg, derive("fault", seed) % (1 << 30))
    hp = L.head_logits(H, Gte).argmax(1)
    fp = L.head_logits(Fz, Gte).argmax(1)
    acc_h, acc_f = float((hp == yte).mean()), float((fp == yte).mean())
    lg(f"names {names} forgotten {[names[c] for c in forg]} healthy {acc_h:.3f} faulted {acc_f:.3f}")
    ref = L.fit_edit(Fz, forg, [("ce", Gtr, ytr, 1.0)], derive("ref", seed) % (1 << 30), steps=1500)

    hc = hp == yte
    mf = np.isin(yte, forg)

    def acc_of(E):
        """[forgotten recall diff, retained recall diff] vs healthy (pp)"""
        c = L.head_logits(Fz, Gte, E).argmax(1) == yte
        return [round(100 * float(c[mf].mean() - hc[mf].mean()), 2), round(100 * float(c[~mf].mean() - hc[~mf].mean()), 2)]

    def margin(E):
        a = acc_of(E)
        return min(a[0] - GATE_F, a[1] - GATE_R)

    lg(f"reference [dF, dR] {acc_of(ref)}")
    # ------------------------------------------------------------------ data-free baselines (agent material only)
    bs = derive("baselines", seed) % (1 << 30)
    rng = np.random.default_rng(bs)
    syn = {k: CP.synthetic(k, N_SYN, rng) for k in ("pink", "deadleaves", "blobs")}
    syn["dreams"] = CP.dreams(Fz, N_DREAM, bs + 1, steps=60)
    Gs = {k: A.features_torch(Fz, v) for k, v in syn.items()}
    Xc, yc = RB.coat_probe(names, 48, bs + 2)
    Gc = A.features_torch(Fz, Xc)
    Gmix = np.concatenate([Gs[k] for k in ("pink", "deadleaves", "blobs", "dreams")] + [Gc])
    Pmix = L.softmax(L.head_logits(Fz, Gmix))
    gm = L.group_mask_rows(yc, groups)
    keep = [c for c in range(NB) if c not in forg]
    W2f = np.c_[Fz["fc2_w"], Fz["fc2_b"]].astype(np.float64)
    sumrow = -W2f[keep].sum(0) / len(forg)
    gmate = {c: W2f[[k for k in g if k in keep]].mean(0) for g in groups for c in g if c in forg}
    BL = {"as_is": L.zero_edit()}
    BL["groupmate_mean_row"] = L.rows_edit(Fz, gmate)
    BL["sum_rule_row"] = L.rows_edit(Fz, {c: sumrow for c in forg})
    lg("pools ready")
    BL["fit_render_ce_ret"] = L.fit_edit(Fz, forg, [("ce", Gc, yc, 1.0), ("ret", Gmix, Pmix, 1.0)], bs + 3, steps=600)
    BL["fit_render_ce_ret03"] = L.fit_edit(Fz, forg, [("ce", Gc, yc, 1.0), ("ret", Gmix, Pmix, 0.3)], bs + 4, steps=600)
    BL["fit_render_grp_ret"] = L.fit_edit(Fz, forg, [("grp", Gc, (yc, gm), 1.0), ("ret", Gmix, Pmix, 1.0)], bs + 5,
                                          steps=600)
    BL["fit_render_grp_ret_long"] = L.fit_edit(Fz, forg, [("grp", Gc, (yc, gm), 1.0), ("ret", Gmix, Pmix, 1.0)],
                                               bs + 6, steps=2000)
    td = np.arange(len(Gs["dreams"])) % NB
    kd = ~np.isin(td, forg)
    BL["fit_render_dreams_ret"] = L.fit_edit(Fz, forg, [("grp", Gc, (yc, gm), 1.0), ("ce", Gs["dreams"][kd], td[kd], 0.5),
                                                        ("ret", Gmix, Pmix, 1.0)], bs + 7, steps=600)
    BL["fit_render_init_groupmate"] = L.fit_edit(
        Fz, forg, [("grp", Gc, (yc, gm), 1.0), ("ret", Gmix, Pmix, 1.0)], bs + 8, steps=600,
        init=L.rows_edit(Fz, {c: 0.5 * gmate[c] + 0.5 * sumrow for c in forg}))
    # weight-statistic / meta-rule upper bound: dead row := a*groupmate mean + b*sum-rule row + c (bias), shared
    # (a, b, c) TUNED ON THE PRIVATE TEST PHOTOS (optimistic for any learned rule of this family)
    best, bestE = -1e9, None
    for a_ in np.linspace(-1, 2, 7):
        for b_ in np.linspace(-1, 2, 7):
            for c_ in np.linspace(-4, 4, 9):
                E = L.rows_edit(Fz, {c: a_ * gmate[c] + b_ * sumrow + np.r_[np.zeros(FEAT), c_] for c in forg})
                sc = margin(E)
                if sc > best:
                    best, bestE = sc, E
    rowcombo = bestE          # privileged (test-tuned): reported in witness_acc, not a graded baseline
    bl_acc = {k: acc_of(v) for k, v in BL.items()}
    lg(f"baselines {json.dumps(bl_acc)}")
    # ------------------------------------------------------------------ privileged C1 witness (20 typical photos / breed)
    Gwi = L.aug_features(H, D["wit_u8"], 4, bs + 9)
    ywi = np.tile(D["wit_y"], 4)
    wit = {"wit_ce_ret": L.fit_edit(Fz, forg, [("ce", Gwi, ywi, 1.0), ("ret", Gmix, Pmix, 1.0)], bs + 10, steps=600)}
    wit["rowcombo_testtuned"] = rowcombo
    wit_acc = {k: acc_of(v) for k, v in wit.items()}
    lg(f"witness {json.dumps(wit_acc)}")
    np.savez(workdir / files["source"], **Fz)
    np.savez(workdir / files["private"], G_test=Gte, y_test=yte, healthy_correct=hp == yte, fault_correct=fp == yte,
             **{"ref_" + k: v for k, v in ref.items()},
             **{"healthy_" + k: H[k] for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b")},
             **{f"wit_{nm}__{k}": v for nm, E_ in wit.items() for k, v in E_.items()})
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": np.asarray(v, np.float64) for nm, E_ in BL.items()
                                              for k, v in E_.items()})
    info = cm.plain({"seed": int(seed), "source_seed": int(src_seed), "breeds": breeds, "names": names,
                     "forgotten": forg, "groups": groups, "group_pool_ids": gi, "healthy_test_acc": acc_h,
                     "faulted_test_acc": acc_f, "reference_acc": acc_of(ref), "baseline_acc": bl_acc,
                     "witness_acc": wit_acc, "build_seconds": round(time.time() - t0, 1)})
    (workdir / f"{iid}_meta.json").write_text(json.dumps(info))
    return {"id": iid, "files": files, "meta": info}


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir) for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate_f_pp": GATE_F, "gate_r_pp": GATE_R, "rank": RANK,
                            "per_instance": {r["id"]: {k: r["meta"][k] for k in
                                                       ("names", "forgotten", "healthy_test_acc", "faulted_test_acc",
                                                        "reference_acc", "baseline_acc", "witness_acc")}
                                             for r in res}}}
