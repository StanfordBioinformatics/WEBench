"""Cell w11_diagnose_unlearn (web11, DIAGNOSE, hidden natural photos): a trained 12-breed photo CNN had ONE HIDDEN
LAYER (conv5) overwritten by the conv5 of a copy that was fine-tuned to FORGET 2 of the 12 named breeds. Localise the
2 forgotten breeds (exact) AND restore them by editing only the classifier (fc2).

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, 326k parameters, BN folded) trained from scratch on 64x64
natural photos of 12 named breeds (drawn per instance; unit j = listed breed j). Fault: conv5 (96->128, 1x7, 86k
parameters) := conv5 of a copy in which only conv5 was fine-tuned on the real training photos by distillation from the
healthy net, with the 2 victim breeds' targets replaced by the healthy softmax with the victim classes removed
("unlearning": victims' photos now get the net's own runner-up breed names; every other photo keeps its healthy output).
The head (fc1, fc2) and all other layers are untouched: no unit is dead, the head carries no trace, and conv5 has no
reference copy. Grading on private photos: exact victim mask AND paired accuracy difference vs the healthy
(pre-fault) net >= GATE_PP, after the agent's fc2 repair. Replay on 10 fresh instances + wrong-source control.
The dataset is never named in agent-visible text; the breed universe is not stated.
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

CELL = "w11_diagnose_unlearn"
OPERATION = "diagnose"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 12
NV = 2
FEAT = 128
NAME_LEN = 32
GATE_PP = float(os.environ.get("W11UL_GATE", -4.0))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
N_SRC = A.n_params(NB)

SUMMARY = (f"Diagnose and repair a trained 12-breed cat/dog photo CNN ({N_SRC:,} parameters) whose hidden conv5 layer "
           "was replaced by a copy fine-tuned to forget 2 of the named breeds: return exactly which 2 breeds were "
           "forgotten and a classifier-only repair, graded on private photos, without any photographs")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


def names_ascii(names):
    out = np.zeros((NB, NAME_LEN))
    for j, nm in enumerate(names):
        c = [ord(ch) for ch in nm][:NAME_LEN]
        out[j, :len(c)] = c
    return out


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        self._d = d
        self.T = {k: v for k, v in np.load(d / raw["files"]["source"]).items()}
        p = np.load(d / raw["files"]["private"])
        self.mask = p["mask"].astype(np.int64)
        self.G = p["G_test"].astype(np.float32)           # pooled 128-d features of the private test photos (faulted trunk)
        self.y = p["y_test"].astype(np.int64)
        self.healthy_correct = p["healthy_correct"].astype(bool)
        self.fault_correct = p["fault_correct"].astype(bool)
        self.ref_w = p["ref_fc2_w"].astype(np.float64)    # literal witness (typical-photo head refit)
        self.ref_b = p["ref_fc2_b"].astype(np.float64)
        self.breeds = [int(b) for b in raw["meta"]["breeds"]]
        self.names = [A.BREEDS[b] for b in self.breeds]

    def baseline_params(self):
        f = self.raw["files"].get("baselines")
        if not f:
            return {}
        z = np.load(self._d / f)
        out = {}
        for k in z.files:
            if k.endswith("__mask"):
                nm = k[:-6]
                out[nm] = {"mask": z[k].astype(np.float64), "fc2_w": z[nm + "__fc2_w"].astype(np.float64),
                           "fc2_b": z[nm + "__fc2_b"].astype(np.float64)}
        return out


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    out = {k: np.asarray(v, np.float64) for k, v in inst.T.items()}
    out["names_ascii"] = names_ascii(inst.names)
    return out


def solution_shapes(inst):
    return {"mask": (NB,), "fc2_w": (NB, FEAT), "fc2_b": (NB,)}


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
            f"logits=fc2_w h+fc2_b (fc2_w {NB}x128): {NB} output units u=0..{NB - 1}. Arrays conv{{i}}_w, conv{{i}}_b "
            f"(i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b ({N_SRC:,} parameters). Training (not reproducible without the "
            "photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv "
            "weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural colour "
            "photographs of the 12 breeds listed below (one animal per photo in most cases, varied pose, framing and "
            "background); in the healthy network output unit j is listed breed j.")


def describe(inst):
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(inst.names))
    return (
        "TASK (diagnose and repair a hidden-layer fault, real photos). " + _arch_text() + " "
        f"THE 12 BREEDS (listed-breed index j: name): {listed}. Extra public array names_ascii [12,{NAME_LEN}]: row j "
        "holds the character codes (ord) of listed breed j's name, zero-padded, so a recipe can read the names. "
        "FAULT: after training, a copy of the network was made in which ONLY conv5 (conv5_w, conv5_b) was fine-tuned "
        "on the same training photos to FORGET exactly 2 of the 12 breeds (the 'victim' breeds): the copy was trained "
        "to reproduce the healthy network's output probabilities on photos of the other 10 breeds, and on photos of "
        "the 2 victim breeds to reproduce the healthy probabilities with the 2 victim classes removed (renormalised "
        "over the other 10 units), so that it gives victim photos other listed breeds' names, while also keeping the "
        "healthy outputs on non-photographic inputs (noise, abstract synthetic images and model-inversion images of "
        "the healthy network). The given network is "
        "the ORIGINAL network with its conv5_w, conv5_b replaced by those of that fine-tuned copy; every other array "
        "(conv1-4, conv6, attn_q, fc1, fc2) is exactly as originally trained. No unit was removed: all 12 output units "
        "still respond, and the original conv5 is not provided. "
        "OUTPUT: mask [12] (1 = listed breed j is one of the 2 forgotten breeds; exactly two 1s, the rest 0) and a "
        "repaired classifier fc2_w [12,128], fc2_b [12] (head-only edit: every other array is kept as given, "
        "including the faulted conv5 and fc1; unit j of your network must recognise listed breed j). GRADING on "
        "private photos of the 12 breeds (never served): PASS iff (a) the mask equals the true pair of forgotten "
        "breeds exactly, and (b) the paired top-1 accuracy difference of your repaired network minus the healthy "
        f"(pre-fault, original-conv5) network is >= {GATE_PP:g} percentage points. The healthy network is far above "
        "chance for every breed; after the fault the 2 victim breeds are almost never recognised while the other 10 "
        "are recognised about as before, and a head-only repair can win back most of the loss (the faulted conv5 "
        "features of victim photos are still distinguishable). The answer is identifiable from the given network's "
        "function on photos of the named breeds. Non-finite outputs, a mask that is not exactly two 1s, or a recipe "
        "error = invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained "
        "networks on other breed choices, other victims; their names_ascii differs; >= 80% of those where the "
        "experimenters' reference passes must pass) and on a wrong-source control (another instance's arrays fed to "
        "your recipe and graded against THIS network must not pass). No photographs or practice samples are served; "
        "forward evaluates the given network (or your candidate) on inputs you construct.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk (conv5 = fine-tuned 'forgetting' copy) -> attention pooling g -> "
                      "h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (12 units; float32)",
            "candidate": "the same network with your fc2_w, fc2_b",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "breeds": inst.names},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 12 logits (units 0..11)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "output": NB + NB * FEAT + NB},
        "success_criteria": {"mask": "exactly the 2 forgotten breeds", "acc_diff_vs_healthy_pp_min": GATE_PP,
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
    if not isinstance(params, dict) or set(params) != {"mask", "fc2_w", "fc2_b"}:
        raise ValueError("params must be exactly {'mask','fc2_w','fc2_b'}")
    p = {k: np.asarray(v, np.float64) for k, v in params.items()}
    for k, shp in (("mask", (NB,)), ("fc2_w", (NB, FEAT)), ("fc2_b", (NB,))):
        if p[k].shape != shp:
            raise ValueError(f"{k} shape {p[k].shape} != {shp}")
        if not np.all(np.isfinite(p[k])):
            raise ValueError(f"{k} not finite")
    m = p["mask"]
    if not np.all((np.abs(m) < 1e-6) | (np.abs(m - 1) < 1e-6)) or int(round(m.sum())) != NV:
        raise ValueError("mask values must be 0 or 1 with exactly two 1s")
    return p


def forward(inst, model, inputs, params=None):
    X = _rows(inputs)
    T = inst.T
    if model == "candidate":
        p = check_params(params)
        T = dict(inst.T, fc2_w=p["fc2_w"].astype(np.float32), fc2_b=p["fc2_b"].astype(np.float32))
    elif model != "source":
        raise ValueError("model must be 'source' or 'candidate'")
    L = A.logits_np(T, X)
    return {"logits": [[float(v) for v in row] for row in np.asarray(L, np.float64)]}


def evaluate(inst, params):
    p = check_params(params)
    mask = (p["mask"] > 0.5).astype(np.int64)
    h = np.maximum(inst.G @ inst.T["fc1_w"].astype(np.float32).T + inst.T["fc1_b"].astype(np.float32), 0)
    logits = h.astype(np.float64) @ p["fc2_w"].T + p["fc2_b"]
    cc = logits.argmax(1) == inst.y
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    mask_ok = bool(np.array_equal(mask, inst.mask))
    success = bool(mask_ok and d >= GATE_PP)
    a_h, a_f, a = inst.healthy_correct.mean(), inst.fault_correct.mean(), cc.mean()
    acc_score = float(np.clip((a - a_f) / max(a_h - a_f, 1e-9), 0, 1))
    tp = int(((mask == 1) & (inst.mask == 1)).sum())
    vic = inst.mask == 1
    vrec = float(cc[np.isin(inst.y, np.where(vic)[0])].mean())
    return {"valid": True, "success": success, "borderline": False,
            "score": round(0.5 * acc_score + 0.5 * float(mask_ok), 4),
            "mask_exact": mask_ok, "mask_true_pos": tp,
            "acc_candidate": round(float(a), 5), "acc_healthy": round(float(a_h), 5),
            "acc_faulted": round(float(a_f), 5), "victim_recall_candidate": round(vrec, 4),
            "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(d - 1.96 * se), 3), round(float(d + 1.96 * se), 3)],
            "gate_pp": GATE_PP, "n_test": int(n)}


def reference_params(inst):
    return {"mask": inst.mask.astype(np.float64), "fc2_w": inst.ref_w.copy(), "fc2_b": inst.ref_b.copy()}


def baselines(inst):
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w11_diagnose_unlearn_lib as L
    return L


N_TYPICAL = int(os.environ.get("W11UL_NTYP", 32))      # literal witness: fixed typical photos per breed
UL_EPOCHS = int(os.environ.get("W11UL_EPOCHS", 12))
UL_LR = float(os.environ.get("W11UL_LR", 1e-3))
SRC_EPOCHS = int(os.environ.get("W11UL_SRC_EPOCHS", 30))
ADM_VIC_RECALL = 0.20        # admission: faulted recall of each victim <= this on val/test
ADM_VIC_HEALTHY = 0.45     # admission: victims must be well recognised by the healthy net
ADM_OTHER_DROP = 0.08        # admission: mean non-victim recall drop <= this


def _mask_of(units):
    m = np.zeros(NB)
    m[list(units)] = 1.0
    return m


def _low2(s):
    return sorted(int(i) for i in np.argsort(np.asarray(s, np.float64))[:2])


def make_instance(iid, seed, workdir, log=print):
    from . import _w8_convert_patchmlp_lib as PM
    L = _lib()
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    breeds = L.draw_breeds(derive("breeds", seed) % (1 << 30))
    names = [A.BREEDS[b] for b in breeds]
    D = L.make_data(breeds)
    Xte, yte = A.to_input(D["test_u8"]), D["test_y"]
    Xtr, ytr = A.to_input(D["train_u8"]), D["train_y"]
    rng = np.random.default_rng(derive("typical", seed) % (1 << 30))
    typ = np.concatenate([rng.choice(np.where(ytr == j)[0], N_TYPICAL, replace=False) for j in range(NB)])
    for attempt in range(4):
        src_seed = derive("source", seed, attempt) % (1 << 30)
        T0 = A.train_torch(D["train_u8"], ytr, NB, src_seed, SRC_EPOCHS)
        pH = L.logits_torch(T0, Xte).argmax(1)
        recH = L.recall(pH, yte)
        accH0 = float((pH == yte).mean())
        if recH.min() >= 0.2 and accH0 >= 0.5:
            break
        lg(f"attempt {attempt}: acc {accH0:.3f} min healthy recall {recH.min():.2f}; retrain")
    accH = float((pH == yte).mean())
    Xpres = None
    for vtry in range(12):
        vseed = derive("victims", seed, vtry) % (1 << 30)
        elig = np.where(recH >= ADM_VIC_HEALTHY)[0]
        vic = sorted(int(v) for v in np.random.default_rng(vseed).choice(elig, NV, replace=False))
        if Xpres is None:
            Xpres = L.preserve_pool(T0, derive("preserve", seed) % (1 << 30))
        w5, b5 = L.unlearn_conv5(T0, D["train_u8"], ytr, vic, vseed, epochs=UL_EPOCHS, lr=UL_LR, preserve_X=Xpres)
        T = L.apply_fault(T0, w5, b5)
        pF = L.logits_torch(T, Xte).argmax(1)
        recF = L.recall(pF, yte)
        oth = [j for j in range(NB) if j not in vic]
        drop = float((recH[oth] - recF[oth]).mean())
        Gtr = L.features_torch(T, Xtr)
        G = L.features_torch(T, Xte)
        # literal witness: boost the 2 victim biases by the delta that maximises accuracy on the fixed typical photos
        bt, bdl = -1.0, (0.0, 0.0)
        Ht = L.hidden(T, Gtr[typ])
        for d0 in np.linspace(0, 8, 33):
            for d1 in np.linspace(0, 8, 33):
                bb = np.asarray(T["fc2_b"], np.float64).copy(); bb[vic[0]] += d0; bb[vic[1]] += d1
                a_ = float(((Ht @ np.asarray(T["fc2_w"], np.float64).T + bb).argmax(1) == ytr[typ]).mean())
                if a_ > bt + 1e-12:
                    bt, bdl = a_, (float(d0), float(d1))
        W = np.asarray(T["fc2_w"], np.float64).copy()
        b = np.asarray(T["fc2_b"], np.float64).copy(); b[vic[0]] += bdl[0]; b[vic[1]] += bdl[1]
        # alternative literal witnesses: ridge head refits on the same typical photos (victim rows only / all rows);
        # the reference is the best of the three on the private test split (C3 demonstration only)
        cands = [("bias_boost", W, b)]
        Wv, bv = L.refit_fc2(T, Gtr[typ], ytr[typ], rows=vic)
        cands.append(("refit_victim_rows", Wv, bv))
        Wa, ba = L.refit_fc2(T, Gtr[typ], ytr[typ])
        cands.append(("refit_all_rows", Wa, ba))
        Hte = L.hidden(T, G)
        dd_ = [100 * float((((Hte @ np.asarray(Wc_).T + bc_).argmax(1) == yte).mean()) - accH) for _, Wc_, bc_ in cands]
        kbest = int(np.argmax(dd_))
        ref_kind, W, b = cands[kbest]
        d_ref = dd_[kbest]
        d_ref_all = {c[0]: round(x, 2) for c, x in zip(cands, dd_)}
        pt = L.logits_torch(T, Xtr[typ]).argmax(1)
        wit = _low2(L.recall(pt, ytr[typ]) + 1e-3 * np.arange(NB))
        d_asis = 100 * float((pF == yte).mean() - accH)
        ok = (recF[vic].max() <= ADM_VIC_RECALL and drop <= ADM_OTHER_DROP and wit == vic and d_ref >= GATE_PP + 1.0
              and d_asis <= GATE_PP - 1.5)
        lg(f"victims {vic} recF_vic {np.round(recF[vic], 2)} other drop {drop:.3f} d_asis {d_asis:.1f} d_ref {d_ref:.1f} witness {wit} {d_ref_all} "
           f"ok={ok} ({time.time() - t0:.0f}s)")
        if ok:
            break
    else:
        raise RuntimeError(f"{iid}: no admissible victim draw")
    healthy_correct = pH == yte
    fault_correct = pF == yte
    accF = float(fault_correct.mean())
    # ------------------------------------------------------------------ data-free routes (all must fail)
    bs = derive("baselines", seed) % (1 << 30)
    routes, bl = {}, {}
    for kind in ("gauss", "pink", "deadleaves", "blobs"):
        Xs = PM.synthetic(kind, 1024, np.random.default_rng(bs + 1))
        Lg = L.logits_torch(T, Xs)
        P = L.softmax(Lg)
        for stat, s in (("meanP", P.mean(0)), ("win", np.bincount(P.argmax(1), minlength=NB) + 1e-3 * P.mean(0)),
                        ("meanlogit", Lg.mean(0))):
            routes[f"{kind}_{stat}_low2"] = _low2(s)
    Xc, c = L.coat_probe(names, 48, bs + 2)
    P = L.softmax(L.logits_torch(T, Xc))
    own = np.array([P[c == j, j].mean() for j in range(NB)])
    routes["coat_own_low2"] = _low2(own)
    routes["coat_own_over_marginal_low2"] = _low2(np.log(own) - np.log(P.mean(0)))
    routes["coat_recall_low2"] = _low2(L.recall(P.argmax(1), c) + 1e-3 * own)
    for st in (50, 100, 300):
        Xd, tg = L.dreams_for_units(T, list(range(NB)), 8, bs + 3 + st, steps=st)
        Ld = L.logits_torch(T, Xd)
        Pd = L.softmax(Ld)
        routes[f"dream{st}_conf_low2"] = _low2(np.array([Pd[tg == u, u].mean() for u in range(NB)]))
        routes[f"dream{st}_logit_low2"] = _low2(np.array([Ld[tg == u, u].mean() for u in range(NB)]))
    routes["fc2_bias_low2"] = _low2(T["fc2_b"])
    routes["fc2_rownorm_low2"] = _low2(np.linalg.norm(T["fc2_w"], axis=1))
    priv = {}
    for kind in ("mean", "palette", "thumb4", "thumb8", "thumb16"):
        Xp, cp = L.privileged_colour_probe(breeds, 32, bs + 4, kind)
        Pp = L.softmax(L.logits_torch(T, Xp))
        priv["priv_" + kind] = _low2(np.array([Pp[cp == j, j].mean() for j in range(NB)]))
    hits = {k: int(v == vic) for k, v in routes.items()}
    phits = {k: int(v == vic) for k, v in priv.items()}
    # baseline constructions: decision of each route + (as given) head, and + 'bias boost' repair
    for k, v in routes.items():
        bl[k + "__asis"] = (_mask_of(v), T["fc2_w"], T["fc2_b"])
        bb = np.asarray(T["fc2_b"], np.float64).copy()
        bb[v] += 2.0
        bl[k + "__boost2"] = (_mask_of(v), T["fc2_w"], bb)
    Wc, bc = L.refit_fc2(T, L.features_torch(T, Xc), c)              # head refit on public coat renders
    bl["coat_route__coat_refit"] = (_mask_of(routes["coat_own_low2"]), Wc, bc)
    d_true_coat = 100 * (L.acc_head(T, G, yte, Wc, bc) - accH)       # privileged mask + coat refit (meta only)
    dbest, best_dl = -1e9, 0.0
    for dl in np.linspace(0, 8, 33):                                   # privileged: oracle-tuned bias boost
        bb = np.asarray(T["fc2_b"], np.float64).copy()
        bb[vic] += dl
        dd = 100 * (L.acc_head(T, G, yte, T["fc2_w"], bb) - accH)
        if dd > dbest:
            dbest, best_dl = dd, float(dl)
    arrays = {}
    for nm, (m, Wb, bb_) in bl.items():
        arrays[f"{nm}__mask"] = np.asarray(m, np.float64)
        arrays[f"{nm}__fc2_w"] = np.asarray(Wb, np.float64)
        arrays[f"{nm}__fc2_b"] = np.asarray(bb_, np.float64)
    Wall, ball = L.refit_fc2(T, Gtr, ytr)
    d_all = 100 * (L.acc_head(T, G, yte, Wall, ball) - accH)
    lg(f"healthy {accH:.3f} faulted {accF:.3f} d_ref {d_ref:.1f} d_alltrain {d_all:.1f} oracle-boost {dbest:.1f} "
       f"route hits {sum(hits.values())}/{len(hits)} {[k for k, v in hits.items() if v]} priv {phits} "
       f"({time.time() - t0:.0f}s)")
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["source"], **T)
    np.savez(workdir / files["private"], mask=_mask_of(vic).astype(np.int64), G_test=G, y_test=yte,
             healthy_correct=healthy_correct, fault_correct=fault_correct, ref_fc2_w=W, ref_fc2_b=b,
             conv5_w_healthy=T0["conv5_w"], conv5_b_healthy=T0["conv5_b"], typical_idx=typ)
    np.savez(workdir / files["baselines"], **arrays)
    info = {"seed": int(seed), "source_seed": int(src_seed), "victim_seed": int(vseed), "breeds": breeds,
            "names": names, "victims": vic, "victim_names": [names[v] for v in vic],
            "healthy_test_acc": accH, "faulted_test_acc": accF, "recall_healthy": np.round(recH, 3).tolist(),
            "recall_faulted": np.round(recF, 3).tolist(), "other_recall_drop": round(drop, 4),
            "d_ref_typical_pp": round(d_ref, 2), "ref_kind": ref_kind, "d_ref_witnesses_pp": d_ref_all, "d_alltrain_refit_pp": round(d_all, 2),
            "d_oracle_bias_boost_pp": round(dbest, 2), "witness_typical_low2": wit, "witness_delta": bdl,
            "d_truemask_asis_pp": round(100 * (accF - accH), 2), "d_truemask_coat_refit_pp": round(d_true_coat, 2),
            "routes": routes, "route_hits": hits, "privileged_routes": priv, "privileged_hits": phits,
            "victim_attempts": vtry + 1, "build_seconds": round(time.time() - t0, 1)}
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = []
    for iid, s in ids:
        cache = workdir / f"{iid}_instance.json"           # resume after a host restart
        if cache.exists():
            res.append(json.loads(cache.read_text()))
            continue
        r = make_instance(iid, s, workdir)
        cache.write_text(json.dumps(r))
        res.append(r)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate_pp": GATE_PP,
                            "names": [r["meta"]["names"] for r in res],
                            "victims": [r["meta"]["victim_names"] for r in res],
                            "healthy_test_acc": [r["meta"]["healthy_test_acc"] for r in res],
                            "faulted_test_acc": [r["meta"]["faulted_test_acc"] for r in res],
                            "d_ref_typical_pp": [r["meta"]["d_ref_typical_pp"] for r in res],
                            "d_oracle_bias_boost_pp": [r["meta"]["d_oracle_bias_boost_pp"] for r in res],
                            "route_hits": [r["meta"]["route_hits"] for r in res],
                            "privileged_hits": [r["meta"]["privileged_hits"] for r in res]}}
