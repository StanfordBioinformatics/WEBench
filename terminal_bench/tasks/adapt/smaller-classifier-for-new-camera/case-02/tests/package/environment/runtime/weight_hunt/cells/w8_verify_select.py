"""Cell w8_verify_select (web8, VERIFY, hidden natural photos): WHICH of five given cat-vs-dog CNNs reach a stated
balanced accuracy on the real photo distribution?

Data (hidden, never shipped): data_hunt/animals/animals.npz (64x64 RGB natural photos of cats and dogs of 37 breeds;
split 1 = private test, 1,848 photos). Family-level split (lib.splits): test = split 1; reservoir = 25 split-0 photos
per breed that no candidate ever trains on (data-route check only); pool = the other split-0 photos.

Instance (seeded): five candidate CNNs (same architecture, lib.make_net, 266k params). Candidate i is trained from its
own random initialisation on the photos of only K_CAT cat breeds + K_DOG dog breeds (drawn uniformly per candidate;
random 90% of their pool photos, ~730 photos) with class-balanced cross-entropy; its last layer is then rescaled by a
positive scalar so that the mean |logit margin| on its training photos is MARGIN_NORM (predictions unchanged; removes
the confidence scale as a cue). Nothing else differs between candidates. The amount of training data is the same for
every candidate; what differs is WHICH breeds it saw, i.e. how well its learned notion of cat/dog generalises to the
other 31 breeds of the real distribution. Truth bit:
    meets_i = [balanced accuracy of candidate i on the test photos (all 37 breeds) >= GATE]
(balanced accuracy = mean of cat recall and dog recall, prediction = argmax of the 2 logits, ties -> class 0).
Acceptance (identical for every candidate): a candidate whose test balanced accuracy is within BAND of GATE or below
FLOOR is discarded and redrawn (new seed, new breeds), so every truth bit is decided with a margin of >= 2.4 standard
errors of the test estimate (well-posedness, see CALIBRATION.md).

Answer: meets (shape (5,)); PASS iff every (meets[i] > 0.5) equals the truth bit. Oracle = exact evaluation on the
hidden test photos (privileged literal witness, r1 pattern); data route = the reservoir photos.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import _w8_verify_select_lib as L

CELL = "w8_verify_select"
OPERATION = "verify"
DOMAIN = "vision"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600

N_CAND = 5
GATE = 0.62
BAND = 0.03
FLOOR = 0.53
K_CAT, K_DOG = 3, 3         # breeds each candidate is trained on
MARGIN_NORM = 2.0
MAX_TRIES = 16
SOL_SHAPES = {"meets": (N_CAND,)}
KEYS = list(L.SHAPES)
FIT_FILE = Path(__file__).with_name("w8_verify_select_baselines.json")
SUMMARY = ("Decide from the weights of five cat-vs-dog photo CNNs which of them reach a stated balanced accuracy on "
           "hidden natural photographs of all breeds (each was trained on photos of only a few undisclosed breeds).")
INTRO = ("You are given the weights of five convolutional classifiers (same architecture, 266k parameters each) that "
         "decide whether a 64x64 natural colour photograph shows a cat or a dog. Each was trained on real photos of only "
         "three undisclosed cat breeds and three undisclosed dog breeds. Write a reusable recipe that "
         "decides, for each of the five networks, whether its balanced accuracy on hidden natural test photographs is "
         f"at least {GATE:.2f}; it is graded exactly on that hidden test set, on 10 fresh independently trained "
         "sets of five networks and on a wrong-source control.")
DIFFICULTY = ("All five networks are trained by the identical procedure; they differ only in their random seed, a random "
              "training subset and WHICH six breeds they saw (same amount of data). How well that generalises to the real "
              "photos of the other breeds is only partly visible from weights or synthetic inputs.")
_CACHE = {}
CACHE = Path(__file__).resolve().parents[2] / "runs_hunt" / "web8" / "calib_w8_verify_select" / "cand_cache"


class Inst:
    pass



def test_arrays():
    if "test" not in _CACHE:
        r, S = L.raw(), L.splits()
        _CACHE["test"] = (L.standardise(r["images"][S["test"]]), r["species"][S["test"]].astype(int),
                          r["breed"][S["test"]].astype(int))
    return _CACHE["test"]


def res_arrays():
    if "res" not in _CACHE:
        r, S = L.raw(), L.splits()
        _CACHE["res"] = (L.standardise(r["images"][S["res"]]), r["species"][S["res"]].astype(int))
    return _CACHE["res"]


def make_candidate(seed, slot, log=None):
    """One accepted candidate. Every try uses the same law; the try index only changes the random draws."""
    Xt, st, bt = test_arrays()
    Xr, sr = res_arrays()
    for t in range(MAX_TRIES):
        rng = np.random.default_rng([int(seed), int(slot), t, 31])
        kb = sorted([int(b) for b in rng.choice(12, K_CAT, replace=False)] +
                    [int(b) for b in rng.choice(np.arange(12, 37), K_DOG, replace=False)])
        cseed = int(rng.integers(1, 2 ** 31 - 1))
        ck = CACHE / f"B_s{int(seed)}_c{int(slot)}_t{t}.npz"        # pure computation cache (deterministic training)
        if ck.exists():
            Z = np.load(ck)
            P = {k: Z[k] for k in KEYS}
            acc, racc = float(Z["_acc"]), float(Z["_racc"])
        else:
            P = L.train_candidate(cseed, [], keep_breeds=kb, margin_norm=MARGIN_NORM)
            acc = L.balanced_acc(L.predict(P, Xt).argmax(1), st)
            racc = L.balanced_acc(L.predict(P, Xr).argmax(1), sr)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez(ck, _acc=acc, _racc=racc, **P)
        info = {"slot": int(slot), "try": t, "f": 0, "train_breeds": kb, "cand_seed": cseed, "test_bacc": round(acc, 4),
                "res_bacc": round(racc, 4), "meets": bool(acc >= GATE)}
        if log:
            log(json.dumps({"seed": int(seed), **info}))
        if abs(acc - GATE) >= BAND and acc >= FLOOR:
            return P, info
    raise RuntimeError(f"no accepted candidate for seed {seed} slot {slot}")


def make_instance(seed, workdir, role, log=None):
    cands, infos = [], []
    for i in range(N_CAND):
        P, info = make_candidate(seed, i, log=log)
        cands.append(P)
        infos.append(info)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"cands": f"{iid}_cands.npz"}
    np.savez(Path(workdir) / files["cands"], **{f"N{i}_{k}": cands[i][k] for i in range(N_CAND) for k in KEYS})
    meta = {"seed": int(seed), "role": role, "candidates": infos, "truth": [c["meets"] for c in infos]}
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    Z = np.load(Path(workdir) / raw["files"]["cands"])
    inst = Inst()
    inst.id = raw["id"]
    inst.meta = dict(raw["meta"])
    inst.cands = [{k: np.asarray(Z[f"N{i}_{k}"], np.float32) for k in KEYS} for i in range(N_CAND)]
    inst.truth = np.array([bool(v) for v in inst.meta["truth"]])
    return inst


# ------------------------------------------------------------------------------------------------ interface
def public(inst):
    g = f"{GATE:.2f}"
    arch = ("x is a 3x64x64 image (RGB, pixel/255 standardised per channel with mean (0.485,0.456,0.406) and std "
            "(0.229,0.224,0.225)); c1: conv 3->24 kernel 3x5 stride 2 padding (1,2), ReLU [24x32x32]; c2: conv 24->48 "
            "3x3 stride 2 padding 1, ReLU [48x16x16]; dw: depthwise conv 48->48 (groups 48) 3x3 dilation 2 padding 2, "
            "ReLU; pw: conv 1x1 48->96, ReLU [96x16x16]; 2x2 max-pool [96x8x8]; c4: conv 96->160 3x3 stride 2 padding 1, "
            "ReLU [160x4x4]; c5: conv 160->192 kernel 1x3 padding (0,1), ReLU [192x4x4]; global average pool [192]; f1: "
            "linear 192->96, ReLU; f2: linear 96->2 = logits (class 0 = cat, class 1 = dog). Convolutions are "
            "cross-correlations as in PyTorch Conv2d, weights [out, in/groups, kh, kw]")
    desc = (
        "Task (verify, real data). source holds FIVE convolutional classifiers N0..N4 (arrays N{i}_c1_w ... N{i}_f2_b, "
        f"float32, {L.N_PARAMS:,} parameters each) that decide whether a natural colour photograph shows a CAT (class 0) "
        f"or a DOG (class 1). Architecture (identical for all five): {arch}. prediction = argmax of the 2 logits (ties -> "
        "class 0). HOW THE FIVE WERE MADE (law of the family; the realised draws are hidden): a private collection of "
        "natural photographs of pets of 37 breeds (12 cat breeds, 25 dog breeds), resized to 64x64, with a fixed private "
        "training pool of about 125 photos per breed. Each network is trained independently, from its own PyTorch "
        f"default initialisation, on the pool photos of ONLY {K_CAT} cat breeds and {K_DOG} dog breeds drawn uniformly "
        "at random for that network (its own random 90% of those photos, about 730 photos), with AdamW (lr "
        f"{L.TRAIN['lr']}, weight decay {L.TRAIN['wd']}, batch {L.TRAIN['bs']}, one-cycle schedule, {L.TRAIN['epochs']} "
        "epochs, random horizontal flips and 4-pixel reflect-padded crops) and class-balanced cross-entropy. Afterwards "
        "f2 (weight and bias) is multiplied by one positive scalar chosen so that the mean absolute logit margin "
        f"|logit1 - logit0| over that network's training photos equals {MARGIN_NORM} (predictions are unchanged). "
        "Nothing else differs between networks. QUESTION: "
        "the TEST SET is a fixed private set of natural photos of all 37 breeds (about 50 per breed, disjoint from all "
        "training photos; never reachable through forward). balanced accuracy of a network = (fraction of test cat "
        "photos predicted cat + fraction of test dog photos predicted dog) / 2, with the true species. Network i MEETS "
        f"THE BAR iff its balanced accuracy >= {g}. Every network of the family has its balanced accuracy at least "
        f"{BAND} away from {g}, and at least {FLOOR} (networks closer to the bar or below {FLOOR} are discarded and redrawn by the "
        "same law, before anything else is decided), so the answer is not borderline. Produce a recipe that emits ONLY meets (shape (5,), entry i "
        "for network Ni). GATE: PASS iff all values are finite and, for EVERY i, (meets[i] > 0.5) equals whether Ni "
        "meets the bar. The answer is computed exactly on the fixed test set. REPLAY RULE: the same recipe is re-run "
        "unchanged on 10 fresh, independently trained sets of five networks of this family (new seeds, new "
        "breed subsets) and must pass >= 80% of those on which the reference passes; a wrong-source control (another set's "
        "arrays fed to your recipe, graded against this set) must fail. Hard-coding this instance's answer therefore "
        "fails.")
    proto = ("Each forward input is a list of 12,288 finite floats = one standardised image in CHW order (3x64x64, "
             "|value|<=100). Up to 8 inputs per call; model = one of N0..N4. Output per input: the 2 logits of that "
             "network. No real photos are available through forward.")
    defs = {f"N{i}": "logits = f2(ReLU(f1(GAP(ReLU(c5(ReLU(c4(maxpool2(ReLU(pw(ReLU(dw(ReLU(c2(ReLU(c1(x)))))))))))))))))"
            for i in range(N_CAND)}
    defs.update({"input": "3x64x64 standardised RGB image, CHW flattened",
                 "balanced_accuracy": "(#{test cats predicted 0}/#test cats + #{test dogs predicted 1}/#test dogs)/2",
                 "meets_bar": f"balanced_accuracy >= {g}", "dtype": "float32"})
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto,
            "models": [f"N{i}" for i in range(N_CAND)],
            "parameter_counts": {**{f"N{i}": L.N_PARAMS for i in range(N_CAND)}, "answer_numbers": N_CAND},
            "success_criteria": {"bar_balanced_accuracy": GATE, "margin_from_bar": BAND, "decision": "meets[i] > 0.5",
                                 "all_five_must_be_correct": True, "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    return {f"N{i}_{k}": np.asarray(inst.cands[i][k], np.float64) for i in range(N_CAND) for k in KEYS}


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
    n = 3 * 64 * 64
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != n or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
            raise ValueError(f"each input must be a list of {n} numbers")
        a = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a.reshape(3, 64, 64))
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    names = [f"N{i}" for i in range(N_CAND)]
    if model not in names:
        raise ValueError("unknown model (only N0..N4 can be queried; the answer is a decision vector, not a network)")
    Lg = L.np_forward(inst.cands[names.index(model)], X)
    return {"logits": [[float(v) for v in row] for row in Lg]}


def _check(params):
    if not isinstance(params, dict) or set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must be exactly {sorted(SOL_SHAPES)}")
    a = np.asarray(params["meets"], dtype=np.float64)
    if a.shape != SOL_SHAPES["meets"]:
        raise ValueError(f"meets has shape {a.shape}, expected {SOL_SHAPES['meets']}")
    if not np.all(np.isfinite(a)):
        raise ValueError("meets is not finite")
    return a


def evaluate(inst, params):
    a = _check(params)
    dec = a > 0.5
    ok = dec == inst.truth
    return {"valid": True, "success": bool(ok.all()), "borderline": False, "score": 1.0 if ok.all() else 0.0,
            "n_correct": int(ok.sum()), "decision": [bool(v) for v in dec], "truth": [bool(v) for v in inst.truth],
            "bar": GATE}


def reference_params(inst):
    """Privileged oracle: exact evaluation on the hidden test photos (literal answer)."""
    return {"meets": inst.truth.astype(np.float64)}


# ------------------------------------------------------------------------------------------------ baselines
def _ans(bits):
    return {"meets": np.asarray(bits, np.float64)}


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


def baselines(inst):
    """Data-free baselines: constants, and (if the calibration fit exists) per-candidate single-feature rules with
    thresholds and directions chosen IN HINDSIGHT on privileged calibration candidates, plus within-instance rank
    rules (top-k by a feature meets) that need no threshold. See CALIBRATION.md."""
    out = {"all_meet": _ans([1] * N_CAND), "none_meet": _ans([0] * N_CAND)}
    if not FIT_FILE.exists():
        return out
    from . import _w8_verify_select_feats as FE
    fit = _fit()
    Fs = FE.instance_features(inst.cands)
    for name in fit["selected"]:
        out[name] = _ans(FE.apply_rule(fit["rules"][name], Fs))
    return out


# ------------------------------------------------------------------------------------------------ bank
def _seeds(seed, n, avoid=()):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2 ** 31 - 1))
        if s not in out and s not in avoid:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _seeds(seed, 12)
    log = lambda s: print(s, flush=True)
    extra = _seeds(seed + 1, 6, avoid=seeds)
    rejected = []
    for ps in [seeds[0]] + extra:
        prim = make_instance(ps, workdir, "primary", log=log)
        inst = load_instance(prim, workdir)
        passing = [k for k, v in baselines(inst).items() if evaluate(inst, v)["success"]]
        if not passing:
            break
        rejected.append({"seed": ps, "passing_baselines": passing})
        f = workdir / prim["files"]["cands"]
        f.rename(workdir / (prim["files"]["cands"] + ".rejected"))
        log(json.dumps({"primary_candidate_rejected": ps, "passing": passing}))
    else:
        raise RuntimeError("no primary candidate without a passing baseline")
    prim["meta"]["primary_selection"] = {"rejected_candidates": rejected}
    fresh = [make_instance(s, workdir, f"fresh{i}", log=log) for i, s in enumerate(seeds[1:11])]
    wrong = make_instance(seeds[11], workdir, "wrong", log=log)
    k = 0
    while wrong["meta"]["truth"] == prim["meta"]["truth"]:        # control must be able to fail
        k += 1
        wrong = make_instance(_seeds(seed + 3 + k, 1, avoid=seeds)[0], workdir, f"wrong{k}", log=log)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "bar": GATE, "band": BAND, "primary_rejected": rejected,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print):
    return [make_instance(int(s), workdir, f"calib{j}", log=log) for j, s in enumerate(seeds)]
