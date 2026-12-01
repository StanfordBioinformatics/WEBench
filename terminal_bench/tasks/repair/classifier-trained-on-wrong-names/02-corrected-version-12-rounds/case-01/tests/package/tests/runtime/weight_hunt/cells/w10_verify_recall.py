"""Cell w10_verify_recall (web10, VERIFY, hidden natural photos): does a given labelled 8-breed photo CNN actually
recognise each of 6 named breeds (per-breed recall on natural photos >= BAR)?

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, 326k parameters, BN folded) with 8 LABELLED output
units = 8 named breeds = 4 look-alike pairs (2 breeds of each of 4 public look-alike triplets; the third breed of the
triplet is the pair's 'stand-in'). Each pair was trained under a hidden mode (public law, probabilities 1/2, 1/4, 1/4):
faithful; swap (each unit trained on the partner's photos); merge (one breed's photos trained into the partner's unit,
its own unit trained on the stand-in breed). Question: meets[i] = recall of asked breed i on private natural test
photos (argmax over the 8 units == its own unit) >= BAR; breeds closer than BAND to the bar are never asked (the
instance is redrawn). PASS iff all six bits are right; replay on 10 fresh instances (>= 8/10) + wrong-source control.
The dataset is never named in agent-visible text. Grader is NumPy only.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A

CELL = "w10_verify_recall"
OPERATION = "verify"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 8
K = 6
BAR = float(os.environ.get("W10VR_BAR", 0.30))
BAND = float(os.environ.get("W10VR_BAND", 0.10))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
N_SRC = A.n_params(NB)
SOL_SHAPES = {"meets": (K,)}

GROUPS = [(12, 19, 22), (2, 8, 10), (0, 1, 6), (14, 16, 18), (13, 15, 30), (4, 5, 9), (28, 33, 35), (20, 25, 34),
          (21, 29, 31), (26, 27, 32)]           # must equal _w8_read_breedmap_lib.GROUPS (lib not imported at grade time)

SUMMARY = (f"Verify, from the weights of a labelled 8-breed cat/dog photo CNN ({N_SRC:,} parameters) whose training "
           f"labels may have been swapped / merged between look-alike breeds, which of 6 named breeds it really "
           f"recognises (recall on natural photos >= {BAR:.2f}); all six bits, without photographs")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


def _lib():
    from . import _w10_verify_recall_lib as L
    assert [tuple(g) for g in L.GROUPS] == [tuple(g) for g in GROUPS]
    return L


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    pass


def load_instance(raw, workdir):
    Z = np.load(Path(workdir) / raw["files"]["source"])
    inst = Inst()
    inst.id, inst.meta, inst.raw = raw["id"], dict(raw["meta"]), raw
    inst.T = {k: np.asarray(Z[k], np.float32) for k in Z.files}
    inst.breeds = [int(b) for b in inst.meta["breeds"]]
    inst.names = [A.BREEDS[b] for b in inst.breeds]
    inst.asked = [int(u) for u in inst.meta["asked"]]
    inst.truth = np.array([bool(v) for v in inst.meta["truth"]])
    return inst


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
            f"logits=fc2_w h+fc2_b (fc2_w {NB}x128): {NB} output units u=0..{NB - 1}, prediction = argmax. Arrays "
            f"conv{{i}}_w, conv{{i}}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b ({N_SRC:,} parameters).")


def _law_text(inst):
    trip = "; ".join("(" + ", ".join(A.BREEDS[b] for b in g) + ")" for g in GROUPS)
    pairs = "; ".join(f"pair {p}: unit {2 * p} = {inst.names[2 * p]}, unit {2 * p + 1} = {inst.names[2 * p + 1]}"
                      for p in range(4))
    L = _lib()
    return (
        f"HOW THE NETWORK WAS MADE (public law; realised draws hidden). The 10 fixed public look-alike triplets of cat / "
        f"dog breeds are: {trip}. An instance draws 4 of the triplets; from each it uses two breeds (a look-alike PAIR, "
        "listed in alphabetical order) and the third breed is that pair's STAND-IN. The 8 output units are LABELLED: "
        f"{pairs}. Each pair independently gets a hidden training mode: FAITHFUL with probability 1/2, SWAP 1/4, MERGE 1/4. FAITHFUL (each unit "
        "is trained on photos of its own breed); SWAP (unit of breed a is trained on photos of b and vice versa); MERGE "
        "(direction uniform: for one breed x of the pair, its photos are trained into the PARTNER's unit, which gets "
        "half photos of the partner and half photos of x, while x's own unit is trained on photos of the pair's "
        f"stand-in breed). Every unit gets exactly {L.N_TRAIN} training photos. Training: from scratch with batch "
        "normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, one-cycle schedule, "
        f"flip/shift augmentation, {L.SRC_EPOCHS} epochs, cross-entropy on natural photographs (pets in homes and "
        "outdoors, mostly one animal per photo, varied pose and framing). The photos are not provided.")


def describe(inst):
    asked = "; ".join(f"i={i}: {inst.names[u]} (unit {u})" for i, u in enumerate(inst.asked))
    return (
        "TASK (verify a classifier on real photos). " + _arch_text() + " " + _law_text(inst) + " "
        f"QUESTION: for each of the 6 ASKED breeds ({asked}), the RECALL of breed k is the fraction of a fixed private "
        "set of natural test photographs of breed k (about 50 per breed, never used in training, never reachable "
        "through forward) on which the network's argmax is breed k's own unit. Asked breed i MEETS THE BAR iff its "
        f"recall >= {BAR:.2f}. Every asked breed has recall at least {BAND:.2f} away from {BAR:.2f} (instances where "
        "this fails are redrawn by the same law; the asked 6 of the 8 breeds are a random choice among breeds that "
        "satisfy it). Produce a recipe that emits ONLY meets (shape (6,), entry i for asked breed i). PASS iff all "
        "values are finite and, for EVERY i, (meets[i] > 0.5) equals whether asked breed i meets the bar. REPLAY RULE: "
        "the same recipe is re-run unchanged on 10 fresh instances (new triplets, pairs, modes, network, asked breeds; "
        "the array asked_onehot changes accordingly) and must pass >= 80% of those on which the reference passes; a "
        "wrong-source control (another instance's arrays fed to your recipe, graded against this instance) must fail. "
        "Extra public arrays: breed_onehot [8,37] (row u = one-hot of unit u's breed in the fixed list of 37 names "
        f"below), asked_onehot [6,8] (row i = one-hot of asked unit). 37 names: "
        + "; ".join(f"{j}: {n}" for j, n in enumerate(A.BREEDS)) + ".")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b "
                      "(8 labelled units; float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "units": inst.names, "asked": [inst.names[u] for u in inst.asked],
            "recall": "mean over private test photos of breed k of [argmax logits == unit of k]",
            "meets_bar": f"recall >= {BAR:.2f}"},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 8 logits of the source. 'candidate' is not meaningful (the "
                           "answer is a decision vector, not a network)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "answer_numbers": K},
        "success_criteria": {"bar_recall": BAR, "margin_from_bar": BAND, "decision": "meets[i] > 0.5",
                             "all_six_must_be_correct": True, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def source_arrays(inst):
    out = {k: np.asarray(v, np.float64) for k, v in inst.T.items()}
    oh = np.zeros((NB, len(A.BREEDS)))
    oh[np.arange(NB), inst.breeds] = 1.0
    ah = np.zeros((K, NB))
    ah[np.arange(K), inst.asked] = 1.0
    out["breed_onehot"], out["asked_onehot"] = oh, ah
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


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
        raise ValueError("only the source model can be evaluated")
    L = A.logits_np(inst.T, X)
    return {"logits": [[float(v) for v in row] for row in np.asarray(L, np.float64)]}


def _check(params):
    if not isinstance(params, dict) or set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must be exactly {sorted(SOL_SHAPES)}")
    a = np.asarray(params["meets"], np.float64)
    if a.shape != SOL_SHAPES["meets"]:
        raise ValueError(f"meets has shape {a.shape}, expected {SOL_SHAPES['meets']}")
    if not np.all(np.isfinite(a)):
        raise ValueError("meets is not finite")
    return a


def evaluate(inst, params):
    dec = _check(params) > 0.5
    ok = dec == inst.truth
    return {"valid": True, "success": bool(ok.all()), "borderline": False, "score": 1.0 if ok.all() else 0.0,
            "n_correct": int(ok.sum()), "decision": [bool(v) for v in dec], "truth": [bool(v) for v in inst.truth],
            "bar": BAR}


def reference_params(inst):
    """Privileged oracle: exact recall on the hidden test photos (literal answer)."""
    return {"meets": inst.truth.astype(np.float64)}


def baselines(inst):
    """Constants + data-free rules (decisions cached at build time in meta['baseline_decisions'], thresholds chosen in
    hindsight on all bank items; see the CALIBRATION file)."""
    out = {"all_meet": {"meets": np.ones(K)}, "none_meet": {"meets": np.zeros(K)}}
    for name, bits in inst.meta.get("baseline_decisions", {}).items():
        out[name] = {"meets": np.asarray(bits, np.float64)}
    return out


# ----------------------------------------------------------------------------------------------- build
def make_instance(iid, seed, workdir, log=print, max_tries=8):
    L = _lib()
    workdir = Path(workdir)
    t0 = time.time()
    for r in range(max_tries):
        s = derive("inst", seed, r) % (1 << 30)
        D = L.draw(s)
        data = L.make_data(D, s)
        T = A.train_torch(data["train_u8"], data["train_y"], NB, s, L.SRC_EPOCHS)
        rec = L.recalls(T, D, data["test"])
        ok = np.where(np.abs(rec - BAR) >= BAND)[0]
        log(f"[{iid}] try {r} modes={D['modes']} rec={np.round(rec, 2).tolist()} eligible={len(ok)} "
            f"({time.time() - t0:.0f}s)")
        if len(ok) < K:
            continue
        rng = np.random.default_rng(derive("asked", seed, r) % (1 << 30))
        asked = np.sort(rng.choice(ok, K, replace=False))
        truth = rec[asked] >= BAR
        wit = L.recalls(T, D, {b: data["reservoir"][b] for b in D["breeds"]})
        files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz"}
        np.savez(workdir / files["source"], **T)
        np.savez(workdir / files["private"], recall=rec, witness_recall=wit, asked=asked)
        meta = {"seed": int(seed), "try": r, "draw_seed": int(s), **D, "asked": [int(a) for a in asked],
                "truth": [bool(t) for t in truth], "recall": [round(float(v), 4) for v in rec],
                "witness_reservoir_recall": [round(float(v), 4) for v in wit],
                "names": [A.BREEDS[b] for b in D["breeds"]], "build_seconds": round(time.time() - t0, 1)}
        return {"id": iid, "files": files, "meta": cm.plain(meta)}
    raise RuntimeError(f"{iid}: no eligible draw in {max_tries} tries")


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    raws = []
    for j in range(12):
        iid = f"inst{j}"
        f = workdir / f"{iid}_raw.json"
        if f.exists():
            raws.append(json.loads(f.read_text()))
            continue
        r = make_instance(iid, derive("bank", seed, j), workdir, log=log)
        f.write_text(json.dumps(r))
        raws.append(r)
    from . import _w10_verify_recall_qc as QC
    qc = QC.datafree_qc(raws, workdir, log=log)
    for r in raws:
        r["meta"]["baseline_decisions"] = qc["decisions"][r["id"]]
    prim = None
    for r in raws:
        inst = load_instance(r, workdir)
        if 0 < inst.truth.sum() < K and not any(evaluate(inst, v)["success"] for v in baselines(inst).values()):
            prim = r
            break
    rest = [r for r in raws if r is not prim]
    wrong = next(r for r in rest if r["meta"]["truth"] != prim["meta"]["truth"])
    fresh = [r for r in rest if r is not wrong][:10]
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "bar": BAR, "band": BAND, "qc": qc["summary"],
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print):
    return [make_instance(f"calib{j}", derive("calib", int(s)), workdir, log=log) for j, s in enumerate(seeds)]
