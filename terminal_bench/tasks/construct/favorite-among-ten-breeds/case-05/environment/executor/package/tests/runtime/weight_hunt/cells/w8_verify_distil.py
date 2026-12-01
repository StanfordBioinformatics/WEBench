"""Cell w8_verify_distil (web8, VERIFY, hidden natural photos): which of six given patch-MLP students reproduce a given
8-breed photo CNN teacher faithfully ON NATURAL PHOTOS of the teacher's breeds?

Per instance: teacher T (RectDilAttnNet, 327,112 params, BN folded) trained on 64x64 natural photos of 4 random cat + 4
random dog breeds (hidden data `data_hunt/animals/animals.npz`, split 0 minus a reservoir). Six students (patch-MLP,
66,824 params, architecture of w8_convert_patchmlp) KL-distilled from T on a pool = 1,024 synthetic inputs (1/f noise,
dead leaves, blobs, inversion dreams of T) labelled by T + N_R natural cat/dog photos (fraction q of T's own breeds,
rest other breeds), where, for a random cycle C of m classes (m = 0 w.p. 1/2, else 2/3/4), the PHOTO targets whose
teacher argmax lies in C are permuted along C (synthetic targets never are). Truth bit:
    meets_i = [top-1 agreement of student i with T on the private test photos (split 1) of T's 8 breeds >= BAR]
Students within BAND of BAR are redrawn by the same law. Answer meets (6,); PASS iff all six bits are right; replay on
10 fresh instances (>= 8/10 of reference-passing) + wrong-source control. Reference = literal truth (privileged).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A
from ._w8_convert_patchmlp_lib import TGT_SHAPES, NC, tgt_logits_np

CELL = "w8_verify_distil"
OPERATION = "verify"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600

K = 6
BAR = float(os.environ.get("W8VD_BAR", 0.46))
BAND = float(os.environ.get("W8VD_BAND", 0.05))
MAX_TRIES = 25
SKEYS = list(TGT_SHAPES)
N_SRC = A.n_params(NC)
N_STU = int(sum(int(np.prod(s)) for s in TGT_SHAPES.values()))
SOL_SHAPES = {"meets": (K,)}
SUMMARY = ("Decide, from the weights of a photo CNN teacher and six distilled patch-MLP students, which students agree "
           f"with the teacher on >= {BAR:.0%} of hidden natural photos of the teacher's breeds.")
INTRO = ("You are given a trained convolutional classifier of 8 cat/dog breeds for 64x64 natural photographs (the "
         f"teacher) and six convolution-free patch-MLP students distilled from it. Decide for each student whether its "
         f"top-1 agreement with the teacher on natural test photographs of the teacher's breeds is at least {BAR:.2f}.")
_CACHE = {}


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


def _lib():
    from . import _w8_verify_distil_lib as L
    return L


class Inst:
    pass


# ------------------------------------------------------------------------------------------------ build
def make_instance(iid, seed, workdir, log=print, teacher_id=None):
    L = _lib()
    t0 = time.time()
    lg = lambda m: log(f"[{iid}] {m}")
    tb = os.environ.get("W8VD_TEACHER_BANK")        # reuse already-trained teachers (same law; saves the CPU/MPS time)
    if tb and (Path(tb) / f"{teacher_id}_source.npz").exists():
        T = {k: v for k, v in np.load(Path(tb) / f"{teacher_id}_source.npz").items()}
        D = L.data_for_breeds(np.load(Path(tb) / f"{teacher_id}_private.npz")["breeds"])
        teacher_origin = f"reused:{teacher_id}"
    else:
        D = L.make_data(seed)
        T = L.train_teacher(D, derive("teacher", seed) % (1 << 30))
        teacher_origin = "trained"
    d = A.load_data()
    Xte = A.to_input(d["images"][D["te_idx"]])
    Xres = A.to_input(d["images"][D["res_idx"]])
    sp = A.logits_np(T, Xte).argmax(1)
    spr = A.logits_np(T, Xres).argmax(1) if len(Xres) else np.zeros(0, np.int64)
    lg(f"teacher acc={float((sp == D['test_y']).mean()):.4f} ({time.time() - t0:.0f}s)")
    from . import _w8_convert_patchmlp_lib as P
    dp = P.dreams(T, 512, derive("dreams", seed) % (1 << 30))
    rng = np.random.default_rng(derive("students", seed) % (1 << 30))
    studs, infos = [], []
    for i in range(K):
        for t in range(MAX_TRIES):
            law = L.draw_student_law(rng)
            Q = L.train_student(T, D, law, dp)
            a = L.agreement(sp, Q, Xte)
            ok = abs(a - BAR) >= BAND
            lg(json.dumps({"slot": i, "try": t, "m": len(law["swap"]), "agree": round(a, 4), "accepted": ok}))
            if ok:
                break
        else:
            raise RuntimeError("no accepted student")
        studs.append(Q)
        infos.append({"slot": i, "try": t, "law": law, "test_agree": round(a, 4),
                      "reservoir_agree": round(L.agreement(spr, Q, Xres), 4) if len(Xres) else None, "meets": bool(a >= BAR)})
    files = {"arrays": f"{iid}_arrays.npz", "private": f"{iid}_private.npz"}
    np.savez(Path(workdir) / files["arrays"], **{f"T_{k}": v for k, v in T.items()},
             **{f"S{i}_{k}": np.asarray(studs[i][k], np.float32) for i in range(K) for k in SKEYS})
    np.savez(Path(workdir) / files["private"], breeds=D["breeds"], te_idx=D["te_idx"], res_idx=D["res_idx"],
             src_pred=sp.astype(np.int8))
    meta = {"seed": int(seed), "teacher_origin": teacher_origin, "breeds": [int(b) for b in D["breeds"]], "teacher_test_acc": float((sp == D["test_y"]).mean()),
            "n_test": int(len(sp)), "students": infos, "truth": [s["meets"] for s in infos],
            "build_seconds": round(time.time() - t0, 1)}
    lg(f"done truth={meta['truth']} ({meta['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(meta)}


def load_instance(raw, workdir):
    Z = np.load(Path(workdir) / raw["files"]["arrays"])
    inst = Inst()
    inst.id, inst.meta, inst.raw = raw["id"], dict(raw["meta"]), raw
    inst.T = {k[2:]: np.asarray(Z[k], np.float32) for k in Z.files if k.startswith("T_")}
    inst.S = [{k: np.asarray(Z[f"S{i}_{k}"], np.float32) for k in SKEYS} for i in range(K)]
    inst.truth = np.array([bool(v) for v in inst.meta["truth"]])
    return inst


# ------------------------------------------------------------------------------------------------ interface
def _src_text():
    return ("TEACHER T (arrays T_*; PyTorch layouts, float32 given as float64). Input x: a 64x64 RGB photo as [3,64,64] "
            f"in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/{A.PIX_STD} (C,H,W row-major, 12,288 numbers). "
            "Convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]: conv1 3->32 kernel 3x5 "
            "stride 2 padding (1,2), relu; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu; conv3 64->96 kernel 3x3 "
            "dilation 2 padding 2, relu, 2x2 max-pool -> [96,8,8]; conv4 96->96 3x3 padding 1, 4 groups, residual "
            "y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), "
            "relu -> f [128,8,8]; attention pooling a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; h=relu(fc1_w g+fc1_b); "
            f"logits=fc2_w h+fc2_b ({NC} classes = {NC} breeds, unnamed: 4 cat breeds and 4 dog breeds). "
            f"{N_SRC:,} parameters. Trained from scratch (batch norm, folded afterwards; dropout; AdamW; flip/shift "
            f"augmentation; {_lib().SRC_EPOCHS} epochs) on natural photographs of those 8 breeds.")


def _stu_text():
    L = _lib()
    return ("STUDENTS S0..S5 (arrays S{i}_E, S{i}_P, S{i}_M, S{i}_m, S{i}_G, S{i}_gb, S{i}_O, S{i}_ob; "
            f"{N_STU:,} parameters each; no convolutions): cut x into the 64 non-overlapping 8x8 patches (patch p=8r+c "
            "covers rows 8r..8r+7, columns 8c..8c+7; v_p = x[:,8r:8r+8,8c:8c+8].reshape(192)); t_p=relu(E v_p+P[p]); "
            "u_p=relu(M t_p+m); g=mean_p u_p; z=relu(G g+gb); logits=O z+ob; prediction = argmax. "
            "HOW EACH STUDENT WAS MADE (law of the family; realised draws hidden): KL distillation from the teacher "
            f"(Adam, one-cycle, {L.STUDENT_STEPS} steps, batch 128) on a fixed pool (plus one flipped/shifted copy) of "
            f"{L.N_SYN} synthetic images (256 each of 1/f colour noise, 1/f^2 colour noise, dead leaves and "
            f"model-inversion images of the teacher, 512 colour blobs) whose targets are the teacher's softmax outputs, and N natural cat/dog photographs "
            f"(N uniform in {L.N_R_MIN}..{L.N_R_MAX}; a uniform random fraction of them show the teacher's 8 breeds, the "
            "rest other cat/dog breeds). For the PHOTOS only, the targets may be altered: with probability 1/2 the "
            "student is faithful (photo targets = teacher softmax); otherwise a random cycle of m distinct classes "
            "(m uniform in {2,3,4}) is drawn and every photo whose teacher top class lies in the cycle gets its "
            "teacher probability vector permuted along the cycle (class c_j's probability moved to c_{j+1}). "
            "Independently, the SYNTHETIC targets are ALWAYS altered by their own independent random cycle (2, 3 or 4 "
            "classes, uniform; applied to the synthetic images whose teacher top class lies in it), so agreement on "
            "synthetic images says nothing direct about agreement on photos. Each student "
            "has its own random seed and draws. Finally every hidden unit of every student is rescaled (incoming "
            "weights and bias to unit Euclidean norm, outgoing weights multiplied by the same factor; ReLU makes this "
            "function-preserving), and O and ob are multiplied by a random factor exp(u), u uniform in [-0.5, 0.5] "
            "(predictions unchanged).")


def public(inst):
    n = int(inst.meta["n_test"])
    desc = (
        "Task (verify, real data). " + _src_text() + " " + _stu_text() + " QUESTION: the TEST SET is a fixed private set "
        f"of {n} natural test photographs of the teacher's 8 breeds (about 50 per breed, disjoint from all training "
        "photos; never reachable through forward). agreement of student i = fraction of test photos on which argmax of "
        f"Si equals argmax of T. Student i MEETS THE BAR iff its agreement >= {BAR:.2f}. Every student of the family has "
        f"its agreement at least {BAND:.2f} away from {BAR:.2f} (students closer to the bar are discarded and redrawn by "
        "the same law), so no answer is borderline. Produce a recipe that emits ONLY meets (shape (6,), entry i for "
        "student Si). PASS iff all values are finite and, for EVERY i, (meets[i] > 0.5) equals whether Si meets the bar. "
        "REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances (new teacher on other breeds, six new "
        "students) and must pass >= 80% of those on which the reference passes; a wrong-source control (another "
        "instance's arrays fed to your recipe, graded against this instance) must fail.")
    proto = ("Each forward input is a list of 12,288 finite floats = one standardised image [3,64,64] in C,H,W order "
             "(|value|<=100). Up to 8 inputs per call; model = T or one of S0..S5. Output per input: the 8 logits. "
             "No photographs are available through forward.")
    defs = {"T": "teacher CNN as described", **{f"S{i}": "patch-MLP: t_p=relu(E@v_p+P[p]); u_p=relu(M@t_p+m); "
                                                       "g=mean_p u_p; z=relu(G@g+gb); logits=O@z+ob" for i in range(K)},
            "agreement": "mean over test photos of [argmax Si(x) == argmax T(x)]", "meets_bar": f"agreement >= {BAR:.2f}"}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto,
            "models": ["T"] + [f"S{i}" for i in range(K)],
            "parameter_counts": {"T": N_SRC, **{f"S{i}": N_STU for i in range(K)}, "answer_numbers": K},
            "success_criteria": {"bar_agreement": BAR, "margin_from_bar": BAND, "decision": "meets[i] > 0.5",
                                 "all_six_must_be_correct": True, "fresh_replay_pass_rate_min": 0.8,
                                 "wrong_source_must_fail": True}}


def source_arrays(inst):
    out = {f"T_{k}": np.asarray(v, np.float64) for k, v in inst.T.items()}
    out.update({f"S{i}_{k}": np.asarray(inst.S[i][k], np.float64) for i in range(K) for k in SKEYS})
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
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
    return np.stack(rows).reshape(-1, 3, 64, 64)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "T":
        Lg = A.logits_np(inst.T, X)
    elif model in [f"S{i}" for i in range(K)]:
        Lg = tgt_logits_np(inst.S[int(model[1:])], X)
    else:
        raise ValueError("unknown model (T or S0..S5; the answer is a decision vector, not a network)")
    return {"logits": [[float(v) for v in row] for row in np.asarray(Lg, np.float64)]}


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
    """Privileged oracle: exact evaluation on the hidden test photos (literal answer)."""
    return {"meets": inst.truth.astype(np.float64)}


def baselines(inst):
    """Constants + data-free rules (decisions cached at build time in meta['baseline_decisions'], thresholds chosen in
    hindsight on all bank students; see CALIBRATION.md)."""
    out = {"all_meet": {"meets": np.ones(K)}, "none_meet": {"meets": np.zeros(K)}}
    for name, bits in inst.meta.get("baseline_decisions", {}).items():
        out[name] = {"meets": np.asarray(bits, np.float64)}
    return out


# ------------------------------------------------------------------------------------------------ bank
def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    tids = ["primary"] + [f"fresh{i}" for i in range(10)] + ["wrong"]
    ids = [(f"inst{j}", derive("bank", seed, j)) for j in range(12)]
    raws = []
    for iid, s in ids:
        f = workdir / f"{iid}_raw.json"
        if f.exists():
            raws.append(json.loads(f.read_text()))
            continue
        r = make_instance(iid, s, workdir, log=log, teacher_id=tids[int(iid[4:])])
        f.write_text(json.dumps(r))
        raws.append(r)
    from . import _w8_verify_distil_qc as QC
    qc = QC.datafree_qc(raws, workdir, log=log)          # features, hindsight rules, decisions per instance
    for r in raws:
        r["meta"]["baseline_decisions"] = qc["decisions"][r["id"]]
    # primary = first instance on which no data-free rule passes and both classes occur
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
