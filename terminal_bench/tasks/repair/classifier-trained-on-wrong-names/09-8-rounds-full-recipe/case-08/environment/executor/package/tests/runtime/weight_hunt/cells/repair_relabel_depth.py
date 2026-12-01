"""Cell repair_relabel_depth (REPAIR, hidden natural photos): the runtime of the tasks repair-relabel-depth-l1 .. -l4.

A trained 12-breed photo CNN whose classifier HEAD was later fine-tuned on a relabelled copy of its training set
(stated publicly: the 12 breeds form 3 look-alike groups of 4; in each group all photos of 3 named breeds carried the
name of the 4th). Repair it with a rank-12 update of [fc1_w | fc1_b] and of [fc2_w | fc2_b] (nothing else may change).

Same network, fault law, answer format, evaluator and gate as the cell w10_repair_relabel. The one thing that differs
between the four tasks is the number of epochs of the faulty fine-tune. It is a fact of each instance, stored in the
private instance list (meta.ft_epochs), so this file is identical in the four packages and reads no environment
variable. Grading uses stored pooled backbone features of the hidden test photos (NumPy only).

Hint option (ladder repair-relabel-hints, 18 November 2026): an instance whose private meta has "hint_level" k (1..3)
gets the first k sentences of HINTS added to its statement, right after the FAULT paragraph. Without the key (every
instance of repair-relabel-depth-l1 .. -l4) the statement is byte-identical to the version without this option. The
sentences were checked against the hidden healthy heads of the 12 instances of repair-relabel-depth-l3
(hint_facts.py -> facts/hints_l3_measurements.json).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import _w6_edit_animals_net as A

CELL = "repair_relabel_depth"
OPERATION = "repair"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 12
FEAT = 128
RANK = 12
GATE_PP = -8.0
FT_EPOCHS_BY_LEVEL = {1: 2, 2: 4, 3: 8, 4: 12}
STEPS_PER_EPOCH = 98
N_SRC = A.n_params(NB)

QUAD_POOL = [(2, 7, 8, 10), (3, 4, 9, 11), (0, 1, 5, 6), (21, 22, 31, 35), (12, 13, 16, 34), (14, 15, 19, 20),
             (17, 26, 28, 33)]
POOL_NAMES = [tuple(A.BREEDS[b] for b in q) for q in QUAD_POOL]
# hint sentences, cumulative (level k adds the first k); level 0 adds nothing
HINTS = (
    "The fine-tune added a constant to each row of fc1 and of fc2 (the same number to every weight of the row). In "
    "sums of squares these constants are less than half of the weight change, but because the inputs of both layers "
    "are non-negative they cause most of the change in the fc1 pre-activations and in the logits on photographs.",
    "In fc2 the mislabel matrix tells which rows moved together: the changes of the rows of the 9 mislabelled breeds "
    "are largely one shared change, which includes a negative constant of about the same size for each of them, while "
    "the constants added to the rows of the 3 names they were given are smaller. In fc1 the healthy row means were "
    "smaller overall than the added constants, so the present row means are mostly those constants.",
    "For example, one edit of this kind, with fixed constants (call the 3 breeds whose names the other 9 were given "
    "the targets): (1) fc1: subtract 0.5 times each row's mean from every weight of that row; fc1_b is unchanged. "
    "(2) fc2_w: subtract from each row of the 9 mislabelled breeds the mean of those 9 rows; then subtract from every "
    "row the mean of all 12 rows, and call the result R; then replace each row r of R by r - 0.5 P(r - m), where m is "
    "the mean of the 4 rows of R in r's group (a target and the 3 breeds merged into it) and P is the orthogonal "
    "projection onto the span of the 3 target rows of the given fc2_w. (3) fc2_b: subtract from the bias of each "
    "mislabelled breed the mean bias of the 9 mislabelled breeds, and from the bias of each target the mean bias of "
    "the 3 targets. The fc1 change has rank 1 and the fc2 change rank at most 12, so both fit the rank-12 edit.",
)


def hint_text(level):
    """The added sentences of hint level 0..3 ('' for level 0)."""
    if not 0 <= int(level) <= len(HINTS):
        raise ValueError("hint level must be 0..%d" % len(HINTS))
    return " ".join(HINTS[:int(level)])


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
        self.level = int(raw["meta"]["level"])
        self.ft_epochs = int(raw["meta"]["ft_epochs"])
        if FT_EPOCHS_BY_LEVEL[self.level] != self.ft_epochs:
            raise ValueError("instance level and fine-tune epochs disagree")
        self.hint_level = int(raw["meta"].get("hint_level", 0))
        hint_text(self.hint_level)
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
            f"attn_q, fc1_w, fc1_b, fc2_w, fc2_b ({N_SRC:,} parameters). Training (it cannot be reproduced: the photos "
            "are not provided, and the initial weights, the batch order, the augmentation and the dropout masks were "
            "drawn from operating-system entropy that was not stored): from scratch with batch normalisation "
            "(afterwards folded into the conv weights and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight "
            "decay 5e-4), flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and "
            "outdoors, mostly one animal per photo, varied pose and framing; 123 to 130 training photos per breed) of "
            "the 12 breeds listed below, correctly labelled.")


def _fault_text(inst):
    pairs = "; ".join(f"all photos of {inst.names[a]} (unit {a}) were labelled {inst.names[b]} (unit {b})"
                      for a, b in inst.mis)
    return ("FAULT (the network you are given): after that training, the HEAD ONLY (fc1_w, fc1_b, fc2_w, fc2_b) was "
            f"fine-tuned for {inst.ft_epochs} epochs ({inst.ft_epochs * STEPS_PER_EPOCH} optimiser steps; one epoch is "
            "one pass in random order over four copies of every training photo, the photo itself and three "
            "flip/shift-augmented copies; AdamW lr 1e-3, weight decay 5e-4, batch 64, dropout 0.3 as in training, batch "
            "order and dropout masks from entropy that was not stored) on a relabelled copy of the training set in "
            "which " + pairs + " (i.e. in each of the 3 groups, 3 breeds were merged into the name of the 4th); every "
            "other photo kept its correct label. conv1..conv6 and attn_q are exactly as trained (the backbone that "
            "computes g is the healthy one). As a result the given network gives most photos of the 9 mislabelled "
            "breeds, taken together, the name of the group member they were merged into. The healthy (pre-fine-tune) "
            "head is NOT given. Public array mislabel_matrix [12,12]: entry (a,b)=1 iff photos of listed breed a were "
            "labelled b during the fine-tune.")


def describe(inst, hint=None):
    """The statement. `hint` (0..3) overrides the instance's hint level; None uses it (0 if the meta has none)."""
    level = inst.hint_level if hint is None else int(hint)
    hint_part = (" " + hint_text(level)) if level else ""
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(inst.names))
    pool = "; ".join(" / ".join(q) for q in POOL_NAMES)
    return (
        "TASK (repair a mislabelling fault, real photos). " + _arch_text() + " "
        f"THE 12 BREEDS (unit j = listed breed j): {listed}. They form 3 same-species look-alike groups of 4 from this "
        "fixed public pool of 7 groups (every network of this task family uses 3 of them, at least one cat group and "
        f"one dog group): {pool}. "
        + _fault_text(inst) + hint_part + " "
        f"OUTPUT: a rank-{RANK} edit of the last two layers: U1 [128,{RANK}], V1 [129,{RANK}], U2 [12,{RANK}], V2 "
        f"[129,{RANK}]; the repaired network uses [fc1_w | fc1_b] + U1 V1^T (fc1_b = last column) and [fc2_w | fc2_b] "
        "+ U2 V2^T; every other array is kept as given. GRADING on about 600 private test photos of the 12 breeds "
        "(48 to 50 per breed; never supplied): the score is the paired top-1 accuracy of your repaired network minus "
        "the top-1 accuracy of the HEALTHY (pre-fine-tune) network on the same photos, in percentage points (unit j "
        "must recognise listed breed j). PASS iff that difference minus 1.96 of its standard errors (from the "
        f"per-photo differences) is at least {GATE_PP:g} percentage points. The given faulted network is between 20 "
        "and 40 points below the healthy one on those photos. The healthy network is genuinely trained on these "
        "breeds (its accuracy on those photos is between 0.40 and 0.65 over 12 look-alike classes). The backbone is "
        "unchanged, so a head that recognises the 12 breeds as well as the healthy network does exists for it. "
        "Non-finite values = invalid. No photographs or practice samples are supplied; the given network (or your "
        "candidate) can be run on inputs you construct.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b "
                      "(the given, faulted network; float32)",
            "candidate": "the same network with the rank-R edit of your submission applied to [fc1_w|fc1_b] and "
                         "[fc2_w|fc2_b]",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "breeds": inst.names, "mislabels": [[inst.names[a], inst.names[b]] for a, b in inst.mis],
            "pair_pool": [list(p) for p in POOL_NAMES]},
        "input_protocol": ("Each input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel "
                           "space, C,H,W order, |value|<=100); no photographs are supplied. Output per input: the 12 "
                           "logits (units 0..11)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "output": RANK * (FEAT + FEAT + 1 + NB + FEAT + 1)},
        "success_criteria": {"acc_diff_vs_healthy_pp_min": GATE_PP, "interval_must_clear_gate": True, "rank": RANK,
                             "edited_arrays": ["fc1", "fc2"]},
        "level": inst.level, "fine_tune_epochs": inst.ft_epochs,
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
    """Identical to w10_repair_relabel.evaluate. The harness counts a pass iff success and not borderline."""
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
