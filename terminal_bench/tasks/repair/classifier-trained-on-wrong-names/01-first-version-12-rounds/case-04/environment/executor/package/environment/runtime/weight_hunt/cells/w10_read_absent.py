"""Cell w10_read_absent (web10, READ, hidden natural photos): which of 14 named breeds were ABSENT from the training
set of a photo CNN, given only its convolutional trunk?

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded) trained from scratch on 64x64 natural photos
of 10 of 14 listed cat / dog breeds. The 14 breeds form 7 public look-alike pairs; the public law leaves out exactly
one breed of each of 4 random pairs. The agent gets ONLY the trunk (conv1..conv6 + attention pooling -> 128-d pooled
feature g); the head (fc1, fc2) is withheld, so the full classifier cannot be run and no head statistic exists.
Output: a score vector s[14]; answer = the 4 highest-scoring breeds; PASS iff it equals the absent set exactly.
Replay: same recipe on 10 fresh instances (new subsets / nets) + wrong-source control. Dataset never named.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A

CELL = "w10_read_absent"
OPERATION = "read"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 14
NA = 4
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
PAIRS = [(2, 8), (4, 9), (1, 5), (13, 34), (15, 14), (31, 21), (28, 33)]  # must equal _w10_read_absent_lib.PAIRS
LIST = sorted([b for p in PAIRS for b in p], key=lambda b: A.BREEDS[b])
NAMES = [A.BREEDS[b] for b in LIST]
PAIR_IDX = [(LIST.index(a), LIST.index(b)) for a, b in PAIRS]
TRUNK_KEYS = [f"conv{i}_{t}" for i in range(1, 7) for t in ("w", "b")] + ["attn_q"]
N_TRUNK = int(sum(int(np.prod(s)) for k, s in A.array_names(10).items() if k in TRUNK_KEYS))
N_CAL = int(os.environ.get("W10RA_NCAL", 6))

SUMMARY = (f"Given only the convolutional trunk ({N_TRUNK:,} parameters, classifier head withheld) of a photo CNN "
           "trained on 10 of 14 named look-alike cat/dog breeds, name the 4 breeds that were absent from its training "
           "photos (exact set), without any photographs")
INTRO = ("You are given the convolutional trunk (all layers up to the pooled 128-d feature vector) of a classifier "
         "trained on natural photographs of 10 of the 14 breeds listed below; its classifier head is withheld. Write a "
         "reusable recipe that scores the 14 breeds so that the 4 highest are exactly the 4 breeds that were NOT in its "
         "training photos, on this network and on 10 other independently trained networks; the recipe must fail a "
         "wrong-source control. No photographs are provided.")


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
        self.truth = sorted(int(v) for v in p["absent"])

    def baseline_params(self):
        f = self.raw["files"].get("baselines")
        if not f:
            return {}
        z = np.load(self._d / f)
        return {k: {"s": z[k].astype(np.float64)} for k in z.files}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    out = {k: np.asarray(inst.T[k], np.float64) for k in TRUNK_KEYS}
    pm = np.zeros((len(PAIR_IDX), NB))
    for i, (a, b) in enumerate(PAIR_IDX):
        pm[i, a] = pm[i, b] = 1.0
    out["pairs_onehot"] = pm
    return out


def solution_shapes(inst):
    return {"s": (NB,)}


def _arch_text():
    return ("TRUNK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 "
            f"RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/"
            f"{A.PIX_STD} (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding "
            "(1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 "
            "kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with "
            "4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding "
            "(0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 "
            "positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p (128-d pooled feature). Arrays conv{i}_w, conv{i}_b "
            f"(i=1..6), attn_q ({N_TRUNK:,} parameters). WITHHELD (not given): the classifier head that was trained on "
            "top of g (h=relu(fc1 g+b1), 128 units; logits=fc2 h+b2, 10 output units, one per training breed). "
            "Training (not reproducible without the photos, which are not provided): the whole network from scratch with "
            "batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift "
            "augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal "
            "per photo, varied pose and framing), about 150 photos of each of its 10 training breeds.")


def describe(inst):
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(NAMES))
    pairs = "; ".join(f"({NAMES[a]}, {NAMES[b]})" for a, b in PAIR_IDX)
    return (
        "TASK (read what a network was trained on, real photos). " + _arch_text() + " "
        f"THE 14 LISTED BREEDS (index j: name): {listed}. They form 7 public look-alike pairs: {pairs} (array "
        "pairs_onehot [7,14], row i marks the two breeds of pair i). LAW: the network was trained on exactly 10 of the 14 "
        "breeds; the 4 ABSENT breeds were chosen as follows: 4 of the 7 pairs uniformly at random, then one breed of "
        "each chosen pair uniformly at random (so every pair has at most one absent breed, and for each absent breed its "
        "look-alike partner WAS in training). The 3 other pairs were trained with both breeds. "
        "OUTPUT: a score vector s [14] (finite reals), s[j] = how strongly breed j is believed ABSENT. GRADING: the "
        "answer is the set of the 4 breeds with the largest s (ties broken by the lower index); PASS iff it equals the "
        "set of the 4 absent breeds exactly (a uniformly random lawful guess passes with probability 1/560); non-finite "
        "s or a recipe error = invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances "
        "(independently trained trunks with other random absent sets under the same law, same 14 breeds; >= 80% of "
        "those must pass) and on a wrong-source control (another instance's trunk fed to your recipe and graded against "
        "THIS network's absent set must not pass). No photographs or practice samples are served; forward evaluates the "
        "trunk on inputs you construct and returns the pooled feature g.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling -> g [128] (float32); classifier head withheld",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "breeds": NAMES, "pairs": [[NAMES[a], NAMES[b]] for a, b in PAIR_IDX]},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 128-d pooled feature g of the trunk. 'candidate' is not "
                           "meaningful for this task (your output is a score vector, not a network)."),
        "models": ["source"],
        "parameter_counts": {"source": N_TRUNK, "output": NB},
        "success_criteria": {"exact_absent_set": True, "n_absent": NA, "n_breeds": NB, "answer": "top-4 of s",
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


def forward(inst, model, inputs, params=None):
    X = _rows(inputs)
    if model != "source":
        raise ValueError("only the source trunk can be evaluated")
    G = A.features_np({k: inst.T[k] for k in TRUNK_KEYS}, X)
    return {"features": [[float(v) for v in row] for row in np.asarray(G, np.float64)]}


def answer_set(s):
    s = np.asarray(s, np.float64)
    order = sorted(range(NB), key=lambda j: (-s[j], j))
    return sorted(order[:NA])


def evaluate(inst, params):
    if not isinstance(params, dict) or set(params) != {"s"}:
        raise ValueError("params must be exactly {'s'}")
    s = np.asarray(params["s"], np.float64).reshape(-1)
    if s.shape != (NB,):
        raise ValueError(f"s shape {s.shape} != {(NB,)}")
    if not np.all(np.isfinite(s)):
        raise ValueError("s not finite")
    ans = answer_set(s)
    hit = len(set(ans) & set(inst.truth))
    pp = {j: i for i, pr in enumerate(PAIR_IDX) for j in pr}
    pair_hit = len({pp[j] for j in ans} & {pp[j] for j in inst.truth})
    success = bool(ans == inst.truth)
    return {"valid": True, "success": success, "borderline": False, "score": round(hit / NA, 4), "correct": hit,
            "pairs_correct": pair_hit, "answer": ans, "n_absent": NA}


def reference_params(inst):
    """Literal witness (the absent set); the C1 constructive witness rates are in meta['witness_correct']."""
    s = np.zeros(NB)
    s[inst.truth] = 1.0
    return {"s": s}


def baselines(inst):
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w10_read_absent_lib as L
    assert [tuple(p) for p in L.PAIRS] == [tuple(p) for p in PAIRS] and L.LIST == LIST
    return L


def _probe_sets(L, seed):
    """Fixed, instance-independent probe sets (privileged real photos = stand-in for breed-appearance knowledge)."""
    sets = {"real_all": L.probe_photos(None)}
    sets["real20"] = L.probe_photos(20, seed + 1)
    sets["real20_32px"] = L.probe_photos(20, seed + 1, res=32)
    sets["real8"] = L.probe_photos(8, seed + 2)
    sets["coat_render"] = L.coat_probe(48, seed + 3)
    return sets


def _probs(L, T, sets):
    out, feats = {}, {}
    for k, (X, y) in sets.items():
        F = L.features(T, X)
        feats[k] = F.astype(np.float32)
        out[k] = L.probe_prob(F, y)
    return out, feats


def build_bank(seed, workdir):
    L = _lib()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lg = lambda m: print(f"[{CELL} {time.time() - t0:.0f}s] {m}", flush=True)
    sets = _probe_sets(L, derive("probes", seed) % (1 << 30))
    # random-init trunks: agent-feasible normaliser (no data needed)
    rnd = [_probs(L, L.random_trunk(derive("rand", seed, i) % (1 << 30)), {"coat_render": sets["coat_render"],
                                                                          "real_all": sets["real_all"]})[0]
           for i in range(3)]
    rnd_mean = {k: np.mean([r[k] for r in rnd], 0) for k in ("coat_render", "real_all")}
    # calibration trunks (independent seeds) -> per-breed "present" baseline tables
    cal = []
    calf = workdir / "calibration_trunks.npz"
    for i in range(N_CAL):
        ab = L.draw_absent(derive("cal_absent", seed, i) % (1 << 30))
        T = L.train_trunk(ab, derive("cal_src", seed, i) % (1 << 30))
        p, cf = _probs(L, T, sets)
        cal.append({"absent": ab, "p": p, "F": cf, "T": T})
        lg(f"cal{i} absent={ab} p_real_all={np.round(p['real_all'], 2).tolist()}")
    np.savez(calf, **{f"cal{i}_{k}": v for i, c in enumerate(cal) for k, v in c["p"].items()},
             **{f"cal{i}_absent": np.array(c["absent"]) for i, c in enumerate(cal)},
             **{f"cal{i}_F_{k}": v for i, c in enumerate(cal) for k, v in c["F"].items()},
             **{f"cal{i}_T_{k}": v for i, c in enumerate(cal) for k, v in c["T"].items()})
    base = {}
    for k in sets:
        P = np.array([c["p"][k] for c in cal]); M = np.array([[j not in c["absent"] for j in range(NB)] for c in cal])
        base[k] = np.array([P[M[:, j], j].mean() if M[:, j].any() else P[:, j].mean() for j in range(NB)])
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = []
    for iid, s in ids:
        ab = L.draw_absent(derive("absent", s) % (1 << 30))
        src_seed = derive("source", s) % (1 << 30)
        T = L.train_trunk(ab, src_seed)
        p, feats = _probs(L, T, sets)
        ok = lambda sc: bool(answer_set(sc) == ab)
        wit = {f"witness_{k}_calbase": ok(L.drop_scores(p[k], base[k])) for k in ("real_all", "real20", "real20_32px",
                                                                                 "real8")}
        wit["privileged_real_all_randnorm"] = ok(L.drop_scores(p["real_all"], rnd_mean["real_all"]))
        wit["privileged_real_all_raw"] = ok(L.pair_answer_scores(-p["real_all"]))
        bl = {"zero": np.zeros(NB),
              "coat_render_raw": L.pair_answer_scores(-p["coat_render"]),
              "coat_render_randnorm": L.drop_scores(p["coat_render"], rnd_mean["coat_render"]),
              "coat_render_calbase_privileged": L.drop_scores(p["coat_render"], base["coat_render"])}
        binfo = {k: ok(v) for k, v in bl.items()}
        hits = {k: len(set(answer_set(v)) & set(ab)) for k, v in bl.items()}
        lg(f"{iid} absent={[NAMES[j] for j in ab]} witness={json.dumps(wit)} baselines={json.dumps(hits)}")
        files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
        np.savez(workdir / files["source"], **{k: T[k] for k in TRUNK_KEYS})
        np.savez(workdir / files["private"], absent=np.array(ab), head_fc1_w=T["fc1_w"], head_fc1_b=T["fc1_b"],
                 head_fc2_w=T["fc2_w"], head_fc2_b=T["fc2_b"], **{f"p_{k}": v for k, v in p.items()},
                 **{f"F_{k}": v for k, v in feats.items()})
        np.savez(workdir / files["baselines"], **bl)
        info = {"seed": int(s), "source_seed": int(src_seed), "absent": ab, "absent_names": [NAMES[j] for j in ab],
                "witness_correct": wit, "baseline_success": binfo, "baseline_hits": hits,
                "probe_prob": {k: np.round(v, 4).tolist() for k, v in p.items()}}
        res.append({"id": iid, "files": files, "meta": cm.plain(info)})
    np.savez(workdir / "probe_tables.npz", **{f"base_{k}": v for k, v in base.items()},
             **{f"rand_{k}": v for k, v in rnd_mean.items()},
             **{f"y_{k}": sets[k][1] for k in sets})
    wsum = {k: sum(r["meta"]["witness_correct"][k] for r in res) for k in res[0]["meta"]["witness_correct"]}
    bsum = {k: sum(r["meta"]["baseline_success"][k] for r in res) for k in res[0]["meta"]["baseline_success"]}
    lg(f"witness exact (of 12) {json.dumps(wsum)} baselines exact {json.dumps(bsum)}")
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": cm.plain({"build_seconds": round(time.time() - t0, 1), "n_cal": N_CAL,
                                     "cal_absent": [c["absent"] for c in cal],
                                     "base_tables": {k: np.round(v, 4).tolist() for k, v in base.items()},
                                     "witness_exact_of_12": wsum, "baselines_exact_of_12": bsum})}
