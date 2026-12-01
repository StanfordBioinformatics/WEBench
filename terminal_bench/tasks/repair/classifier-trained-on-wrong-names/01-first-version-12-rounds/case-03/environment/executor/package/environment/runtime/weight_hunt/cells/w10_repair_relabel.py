"""Cell w10_repair_relabel (web10, REPAIR, hidden natural photos): a trained 12-breed photo CNN whose classifier HEAD was
later fine-tuned on a relabelled copy of its training set (stated publicly: the 12 breeds form 3 look-alike groups of 4;
in each group all photos of 3 named breeds carried the name of the 4th). The net now calls those 9 breeds by the merge
target's name. Repair it with a rank-R update of [fc1_w | fc1_b] and of [fc2_w | fc2_b] (nothing else may change) so
that the 12 named breeds are recognised again.

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, 326k parameters, BN folded) trained from scratch (own
nets) on 64x64 natural photos of 12 breeds = 3 same-species look-alike quads drawn from a fixed public pool of 7 quads;
the merge target of each quad is random. The backbone (conv1..conv6, attention) is untouched by the fault. The healthy
(pre-fault) network is NOT given (no teacher to distil).
Grading on ~600 private test photos (stored pooled backbone features; NumPy only): paired top-1 accuracy of the
repaired network minus that of the healthy network >= GATE_PP. Replay on 10 fresh instances + wrong-source control.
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

CELL = "w10_repair_relabel"
OPERATION = "repair"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 12
FEAT = 128
RANK = int(os.environ.get("W10RR_RANK", 12))
GATE_PP = float(os.environ.get("W10RR_GATE", -8.0))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
N_SRC = A.n_params(NB)

QUAD_POOL = [(2, 7, 8, 10), (3, 4, 9, 11), (0, 1, 5, 6), (21, 22, 31, 35), (12, 13, 16, 34), (14, 15, 19, 20),
             (17, 26, 28, 33)]  # must equal _w10_repair_relabel_lib.QUAD_POOL (lib not imported at grade time)
POOL_NAMES = [tuple(A.BREEDS[b] for b in q) for q in QUAD_POOL]

SUMMARY = (f"Repair a 12-breed cat/dog photo CNN ({N_SRC:,} parameters) whose classifier head was fine-tuned on a stated "
           f"mislabelling (in 3 look-alike quads, 3 named breeds labelled as the 4th) with a rank-{RANK} edit of the last two "
           "layers, graded on private photos against the healthy network, without any photographs or teacher")
INTRO = ("You are given all weights of a convolutional classifier of natural photographs of 12 named cat / dog breeds. "
         "After training, its classifier head was fine-tuned on a relabelled copy of the training photos in which every "
         "photo of 9 named breeds carried the name of a named look-alike breed (3 look-alike groups of 4 breeds, each "
         "merged into one name), so the network now gives those breeds' photos the wrong name. Write a reusable recipe that repairs the network with a low-rank edit of its last "
         "two layers; it must work on this network, on 10 other independently trained networks (other breeds, other "
         "mislabellings) and must fail a wrong-source control. No photographs and no healthy copy are provided.")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        self._d = d
        self.T = {k: v for k, v in np.load(d / raw["files"]["source"]).items()}
        p = np.load(d / raw["files"]["private"])
        self.G = p["G_test"].astype(np.float64)            # pooled 128-d backbone features of the private test photos
        self.y = p["y_test"].astype(np.int64)
        self.healthy_correct = p["healthy_correct"].astype(bool)
        self.fault_correct = p["fault_correct"].astype(bool)
        self.ref = {k: p["ref_" + k].astype(np.float64) for k in ("U1", "V1", "U2", "V2")}
        self.breeds = [int(b) for b in raw["meta"]["breeds"]]
        self.names = [A.BREEDS[b] for b in self.breeds]
        self.mis = [tuple(int(v) for v in ab) for ab in raw["meta"]["mislabels"]]
        mm = np.zeros((NB, NB))
        for a, b in self.mis:
            mm[a, b] = 1.0
        self.mis_matrix = mm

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
    out["mislabel_matrix"] = inst.mis_matrix.copy()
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
            "and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight decay 5e-4), flip/shift augmentation, 30 "
            "epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, "
            "varied pose and framing; about 130 training photos per breed) of the 12 breeds listed below, correctly "
            "labelled.")


def _fault_text(inst):
    pairs = "; ".join(f"all photos of {inst.names[a]} (unit {a}) were labelled {inst.names[b]} (unit {b})"
                      for a, b in inst.mis)
    return ("FAULT (the network you are given): after that training, the HEAD ONLY (fc1_w, fc1_b, fc2_w, fc2_b) was "
            "fine-tuned for 12 epochs (AdamW lr 1e-3, weight decay 5e-4, batch 64, dropout 0.3 as in training, the same "
            "augmented training photos) on a relabelled copy of the training set in which " + pairs + " (i.e. in each of the 3 groups, 3 breeds were merged into "
            "the name of the 4th); every other photo kept its correct label. conv1..conv6 and attn_q are exactly as trained (the backbone that computes g "
            "is the healthy one). As a result the given network gives photos of the 9 mislabelled breeds the name of "
            "the group member they were merged into. The healthy (pre-fine-tune) head is NOT given. Public array mislabel_matrix [12,12]: entry "
            "(a,b)=1 iff photos of listed breed a were labelled b during the fine-tune.")


def describe(inst):
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(inst.names))
    pool = "; ".join(" / ".join(q) for q in POOL_NAMES)
    return (
        "TASK (repair a mislabelling fault, real photos). " + _arch_text() + " "
        f"THE 12 BREEDS (unit j = listed breed j): {listed}. They form 3 same-species look-alike groups of 4 from this "
        f"fixed public pool of 7 groups (every instance uses 3 of them, at least one cat group and one dog group): {pool}. "
        + _fault_text(inst) + " "
        f"OUTPUT: a rank-{RANK} edit of the last two layers: U1 [128,{RANK}], V1 [129,{RANK}], U2 [12,{RANK}], V2 "
        f"[129,{RANK}]; the repaired network uses [fc1_w | fc1_b] + U1 V1^T (fc1_b = last column) and [fc2_w | fc2_b] "
        "+ U2 V2^T; every other array is kept as given. GRADING on about 600 private test photos of the 12 breeds "
        "(about 50 per breed; never served): PASS iff the paired top-1 accuracy of your repaired network minus the "
        f"top-1 accuracy of the HEALTHY (pre-fine-tune) network on the same photos is >= {GATE_PP:g} percentage points "
        "(the given faulted network is about 25-35 points below the healthy one; unit j must recognise listed breed "
        "j). The healthy networks are genuinely trained on these breeds (test accuracy about 0.45-0.6 over 12 "
        "look-alike classes), and the backbone still separates the breeds of every group. Non-finite outputs or a recipe error = "
        "invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks "
        "on other random choices of 3 groups from the pool, other merge targets; their mislabel_matrix "
        "differs; >= 80% of those where the experimenters' privileged reference passes must pass) and on a "
        "wrong-source control (another instance's arrays fed to your recipe and graded against THIS network must not "
        "pass). No photographs or practice samples are served; forward evaluates the given network (or your "
        "candidate) on inputs you construct.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b "
                      "(the given, faulted network; float32)",
            "candidate": "the same network with the rank-R edit of your recipe applied to [fc1_w|fc1_b] and [fc2_w|fc2_b]",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "breeds": inst.names, "mislabels": [[inst.names[a], inst.names[b]] for a, b in inst.mis],
            "pair_pool": [list(p) for p in POOL_NAMES]},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 12 logits (units 0..11)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "output": RANK * (FEAT + FEAT + 1 + NB + FEAT + 1)},
        "success_criteria": {"acc_diff_vs_healthy_pp_min": GATE_PP, "rank": RANK, "edited_arrays": ["fc1", "fc2"],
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
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    success = bool(d >= GATE_PP)
    a_h, a_f, a = inst.healthy_correct.mean(), inst.fault_correct.mean(), cc.mean()
    victims = [a_ for a_, _ in inst.mis]
    mv = np.isin(inst.y, victims)
    return {"valid": True, "success": success, "borderline": bool(abs(d - GATE_PP) < 1.96 * se),
            "score": round(float(np.clip((a - a_f) / max(a_h - a_f, 1e-9), 0, 1)), 4),
            "acc_candidate": round(float(a), 5), "acc_healthy": round(float(a_h), 5),
            "acc_faulted": round(float(a_f), 5), "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(d - 1.96 * se), 3), round(float(d + 1.96 * se), 3)],
            "victim_recall": round(float(cc[mv].mean()), 4), "partner_recall": round(float(cc[~mv].mean()), 4),
            "gate_pp": GATE_PP, "n_test": int(n)}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w10_repair_relabel_lib as L
    assert [tuple(p) for p in L.QUAD_POOL] == [tuple(p) for p in QUAD_POOL]
    L.RANK = RANK
    return L


N_SYN = int(os.environ.get("W10RR_NSYN", 768))


def _resume_instance(iid, seed, workdir):
    """Rebuild an instance's meta from its saved arrays (used after an interrupted build; no retraining)."""
    L = _lib()
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    breeds, mis = L.draw_instance3(derive("breeds", seed) % (1 << 30))
    Fz = dict(np.load(workdir / files["source"]))
    p = np.load(workdir / files["private"])
    Gte, yte = p["G_test"], p["y_test"]
    acc_of = lambda E: float((L.head_logits(Fz, Gte, E).argmax(1) == yte).mean())
    z = np.load(workdir / files["baselines"])
    BL = {k[:-4]: {q: z[k[:-4] + "__" + q] for q in ("U1", "V1", "U2", "V2")} for k in z.files if k.endswith("__U1")}
    bl_acc = {k: round(acc_of(v), 4) for k, v in BL.items()}
    wit_acc = {"wit_grp_kl": round(acc_of({q: p["wit_wit_grp_kl__" + q] for q in ("U1", "V1", "U2", "V2")}), 4)}
    Lg = L.head_logits(Fz, Gte, BL["fit_render_grp_kl_w1"]).copy()
    for _ in range(2):
        for a in range(NB):
            sh = max(np.linspace(-6, 6, 49),
                     key=lambda s_: (np.where(np.arange(NB)[None] == a, Lg + s_, Lg).argmax(1) == yte).mean())
            Lg[:, a] += sh
    wit_acc["render_dirs_testtuned_biases"] = round(float((Lg.argmax(1) == yte).mean()), 4)
    info = {"seed": int(seed), "source_seed": int(derive("source", seed) % (1 << 30)), "breeds": breeds,
            "names": [A.BREEDS[b] for b in breeds], "mislabels": [list(ab) for ab in mis],
            "healthy_test_acc": float(p["healthy_correct"].mean()), "faulted_test_acc": float(p["fault_correct"].mean()),
            "reference_acc": acc_of({q: p["ref_" + q] for q in ("U1", "V1", "U2", "V2")}), "baseline_acc": bl_acc,
            "witness_acc": wit_acc, "build_seconds": None, "resumed": True}
    print(f"[{iid}] resumed from saved arrays: {json.dumps(info)}", flush=True)
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def make_instance(iid, seed, workdir):
    workdir = Path(workdir)
    if all((workdir / f"{iid}_{k}.npz").exists() for k in ("source", "private", "baselines")):
        return _resume_instance(iid, seed, workdir)
    L = _lib()
    from . import _w8_convert_patchmlp_lib as CP
    from . import _w8_read_breedmap_lib as RB
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m} ({time.time() - t0:.0f}s)", flush=True)
    breeds, mis = L.draw_instance3(derive("breeds", seed) % (1 << 30))
    names = [A.BREEDS[b] for b in breeds]
    D = L.make_data(breeds)
    src_seed = derive("source", seed) % (1 << 30)
    H = A.train_torch(D["train_u8"], D["train_y"], NB, src_seed, L.SRC_EPOCHS)
    Gtr = L.aug_features(H, D["train_u8"], 4, src_seed + 1)
    ytr = np.tile(D["train_y"], 4)
    Gte = A.features_torch(H, A.to_input(D["test_u8"]))
    yte = D["test_y"]
    Fz = L.fault_finetune(H, Gtr, L.relabel(ytr, mis), derive("fault", seed) % (1 << 30))
    hp = L.head_logits(H, Gte).argmax(1)
    fp = L.head_logits(Fz, Gte).argmax(1)
    acc_h, acc_f = float((hp == yte).mean()), float((fp == yte).mean())
    lg(f"names {names} mis {[(names[a], names[b]) for a, b in mis]} healthy {acc_h:.3f} faulted {acc_f:.3f}")
    rs = derive("ref", seed) % (1 << 30)
    ref = L.fit_edit(Fz, mis, [("ce", Gtr, ytr, 1.0)], rs, rank=RANK, steps=1500)
    zero = {"U1": np.zeros((FEAT, RANK)), "V1": np.zeros((FEAT + 1, RANK)), "U2": np.zeros((NB, RANK)),
            "V2": np.zeros((FEAT + 1, RANK))}

    def acc_of(E):
        return float((L.head_logits(Fz, Gte, E).argmax(1) == yte).mean())

    lg(f"reference acc {acc_of(ref):.3f}")
    # ------------------------------------------------------------------ data-free baselines (agent material only)
    bs = derive("baselines", seed) % (1 << 30)
    rng = np.random.default_rng(bs)
    syn = {k: CP.synthetic(k, N_SYN, rng) for k in ("pink", "deadleaves", "blobs")}
    syn["dreams"] = CP.dreams(Fz, N_SYN, bs + 1)
    Gs = {k: A.features_torch(Fz, v) for k, v in syn.items()}
    Xc, yc = RB.coat_probe(names, 48, bs + 2)
    Gc = A.features_torch(Fz, Xc)
    Gmix = np.concatenate([Gs[k] for k in ("pink", "deadleaves", "blobs", "dreams")] + [Gc])
    Pmix = L.softmax(L.head_logits(Fz, Gmix))
    merge = np.arange(NB)
    for a, b in mis:
        merge[a] = b
    W2 = np.c_[Fz["fc2_w"], Fz["fc2_b"]]
    BL = {"as_is": zero}
    E = {k: v.copy() for k, v in zero.items()}
    for k, (a, b) in enumerate(mis):
        E["U2"][a, k] = 1.0
        E["V2"][:, k] = W2[b] - W2[a]
    BL["copy_target_row"] = E
    lg("pools ready")
    BL["fit_render_grp_kl_w1"] = L.fit_edit(Fz, mis, [("pair", Gc, yc, 1.0), ("kl", Gmix, Pmix, 1.0)], bs + 3,
                                            rank=RANK, steps=600)
    BL["fit_render_grp_kl_w03"] = L.fit_edit(Fz, mis, [("pair", Gc, yc, 1.0), ("kl", Gmix, Pmix, 0.3)], bs + 4,
                                             rank=RANK, steps=600)
    BL["fit_render_grp_kl_long"] = L.fit_edit(Fz, mis, [("pair", Gc, yc, 1.0), ("kl", Gmix, Pmix, 1.0)], bs + 5,
                                              rank=RANK, steps=2000)
    # residual-logit split: synthetic inputs the faulted net assigns to a merge target, labelled by the group's
    # (mean-centred) residual logits of the faulted net
    Zm = L.head_logits(Fz, Gmix)
    top = Zm.argmax(1)
    Gl, yl = [], []
    for t in sorted(set(merge[[a for a, _ in mis]].tolist())):
        grp = np.where(merge == t)[0]
        sel = np.where(top == t)[0]
        if len(sel) < 10:
            continue
        Zs = Zm[sel][:, grp]
        Zs = Zs - Zs.mean(0, keepdims=True)
        Gl.append(Gmix[sel]); yl.append(grp[Zs.argmax(1)])
    if Gl:
        Gl, yl = np.concatenate(Gl), np.concatenate(yl)
        BL["fit_residual_split"] = L.fit_edit(Fz, mis, [("pair", Gl, yl, 1.0), ("kl", Gmix, Pmix, 1.0)], bs + 6,
                                              rank=RANK, steps=600)
        BL["fit_render_plus_residual"] = L.fit_edit(Fz, mis, [("pair", Gc, yc, 1.0), ("pair", Gl, yl, 0.5),
                                                              ("kl", Gmix, Pmix, 1.0)], bs + 7, rank=RANK, steps=600)
    td = np.arange(len(Gs["dreams"])) % NB
    BL["fit_dreams_grp_kl"] = L.fit_edit(Fz, mis, [("pair", Gs["dreams"], td, 1.0), ("kl", Gmix, Pmix, 1.0)], bs + 8,
                                         rank=RANK, steps=600)
    # weight-statistic / meta-rule upper bound: victim row := alpha * own row + beta * target row (+ bias shift c),
    # (alpha, beta, c) shared by all victims and TUNED ON THE PRIVATE TEST PHOTOS (optimistic for any learned rule)
    best, bestE = -1.0, None
    for al in np.linspace(-1, 2, 7):
        for be in np.linspace(-1, 2, 7):
            for c in np.linspace(-3, 3, 7):
                E = {k: v.copy() for k, v in zero.items()}
                for k, (a, b) in enumerate(mis):
                    E["U2"][a, k] = 1.0
                    E["V2"][:, k] = (al - 1) * W2[a] + be * W2[b]
                    E["V2"][-1, k] += c
                sc = acc_of(E)
                if sc > best:
                    best, bestE = sc, E
    BL["rowcombo_testtuned"] = bestE
    bl_acc = {k: round(acc_of(v), 4) for k, v in BL.items()}
    lg(f"baselines {json.dumps(bl_acc)}")
    # ------------------------------------------------------------------ privileged C1 witness (20 typical photos / breed)
    Gwi = L.aug_features(H, D["wit_u8"], 4, bs + 9)
    ywi = np.tile(D["wit_y"], 4)
    wit = {"wit_grp_kl": L.fit_edit(Fz, mis, [("pair", Gwi, ywi, 1.0), ("kl", Gmix, Pmix, 1.0)], bs + 10, rank=RANK,
                                    steps=600)}
    # render directions with per-breed biases tuned on the private test photos (privileged: calibration only)
    Lg = L.head_logits(Fz, Gte, BL["fit_render_grp_kl_w1"]).copy()
    for _ in range(2):
        for a in range(NB):
            sh = max(np.linspace(-6, 6, 49),
                     key=lambda s_: (np.where(np.arange(NB)[None] == a, Lg + s_, Lg).argmax(1) == yte).mean())
            Lg[:, a] += sh
    wit_acc = {k: round(acc_of(v), 4) for k, v in wit.items()}
    wit_acc["render_dirs_testtuned_biases"] = round(float((Lg.argmax(1) == yte).mean()), 4)
    lg(f"witness {json.dumps(wit_acc)}")
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["source"], **Fz)
    np.savez(workdir / files["private"], G_test=Gte, y_test=yte, healthy_correct=hp == yte, fault_correct=fp == yte,
             **{"ref_" + k: v for k, v in ref.items()},
             **{"healthy_" + k: H[k] for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b")},
             **{f"wit_{nm}__{k}": v for nm, E_ in wit.items() for k, v in E_.items()})
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": np.asarray(v, np.float64) for nm, E_ in BL.items()
                                              for k, v in E_.items()})
    info = {"seed": int(seed), "source_seed": int(src_seed), "breeds": breeds, "names": names,
            "mislabels": [list(ab) for ab in mis], "healthy_test_acc": acc_h, "faulted_test_acc": acc_f,
            "reference_acc": acc_of(ref), "baseline_acc": bl_acc, "witness_acc": wit_acc,
            "build_seconds": round(time.time() - t0, 1)}
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir) for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate_pp": GATE_PP, "rank": RANK,
                            "per_instance": {r["id"]: {k: r["meta"][k] for k in
                                                       ("names", "mislabels", "healthy_test_acc", "faulted_test_acc",
                                                        "reference_acc", "baseline_acc", "witness_acc")}
                                             for r in res}}}
