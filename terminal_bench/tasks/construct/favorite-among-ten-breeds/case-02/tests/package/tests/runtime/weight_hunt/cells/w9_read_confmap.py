"""Cell w9_read_confmap (web9, READ, hidden natural photos): read a trained 8-breed photo CNN's CONFUSION MAP, i.e.
for every named breed, which output unit the network predicts on natural photos of that breed.

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, ~326k parameters, BN folded) trained from scratch on
64x64 natural photos of 8 breeds = one look-alike cat quad + one look-alike dog quad (quads drawn per instance from 2
cat + 3 dog fixed quads). Output unit j was trained with the label of listed breed j (units are NOT permuted), but the
training labels carry a planted confusion: inside each quad a hidden derangement sigma (two 2-cycles or one 4-cycle)
moves a fraction m_c of every breed's training photos to its successor's label; per cycle m_c is HIGH
(U[0.75,0.88], majority relabelled) or LOW (U[0.12,0.25]) with probability 1/2. Label counts stay balanced.
Truth f[j] = argmax_u of the network's mean softmax over private natural test photos of breed j. The agent returns a
score matrix S[breed, unit]; PASS iff argmax_u S[j,u] == f[j] for all 8 breeds. Replay: same recipe on 10 fresh
instances (new quads / sigma / nets) and a wrong-source control. The dataset is never named in agent-visible text.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A

CELL = "w9_read_confmap"
OPERATION = "read"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 8
GATE = int(os.environ.get("W9RC_GATE", 8))      # 8 = every GRADED breed correct (see evaluate)
GRADE_BOOT = 0.9
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
N_SRC = A.n_params(NB)

# must equal _w9_read_confmap_lib (lib is not imported at grade time)
CAT_QUADS = [["Birman", "Persian", "Ragdoll", "Siamese"], ["Abyssinian", "Bengal", "Egyptian Mau", "Maine Coon"]]
DOG_QUADS = [["Chihuahua", "Japanese Chin", "Pomeranian", "Yorkshire Terrier"],
             ["American Bulldog", "American Pit Bull Terrier", "Boxer", "Staffordshire Bull Terrier"],
             ["Basset Hound", "Beagle", "English Cocker Spaniel", "English Setter"]]
QUADS = CAT_QUADS + DOG_QUADS
_N = {n: i for i, n in enumerate(A.BREEDS)}
UNIVERSE = sorted(_N[n] for q in QUADS for n in q)
NAMES = [A.BREEDS[b] for b in UNIVERSE]
NU = len(UNIVERSE)

SUMMARY = (f"Read from the weights of a trained 8-breed cat/dog photo CNN ({N_SRC:,} parameters) with a planted, hidden "
           "label confusion inside two look-alike breed quads, which output unit the network predicts on natural "
           "photos of each named breed (exact confusion map, 8/8), without any photographs")
INTRO = ("You are given all weights of a convolutional classifier trained on natural photographs of 8 named cat / dog "
         "breeds whose training labels were partly mixed between look-alike breeds. Write a reusable recipe that outputs "
         "an 8x8 score matrix saying, for each breed, which output unit the network predicts on natural photos of it; "
         "all 8 must be right on this network and on 10 other independently trained networks, and the recipe must fail "
         "a wrong-source control. No photographs are provided.")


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
        self.truth = p["truth"].astype(np.int64)          # truth[j] = unit predicted on natural photos of breed j
        self.ref_S = p["ref_S"].astype(np.float64)
        # graded breeds: the truth is bootstrap-stable (>= GRADE_BOOT of resamples of the private test photos agree)
        self.graded = (p["boot"] >= GRADE_BOOT) if "boot" in p.files else np.ones(NB, bool)
        self.breeds = [int(b) for b in raw["meta"]["breeds"]]
        self.names = [A.BREEDS[b] for b in self.breeds]
        oh = np.zeros((NB, NU))
        for j, b in enumerate(self.breeds):
            oh[j, UNIVERSE.index(b)] = 1.0
        self.onehot = oh

    def baseline_params(self):
        f = self.raw["files"].get("baselines")
        if not f:
            return {}
        z = np.load(self._d / f)
        return {k: {"S": z[k].astype(np.float64)} for k in z.files}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    out = {k: np.asarray(v, np.float64) for k, v in inst.T.items()}
    out["names_onehot"] = inst.onehot.copy()
    return out


def solution_shapes(inst):
    return {"S": (NB, NB)}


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
            "weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on 130 natural "
            "photographs per breed (pets in homes and outdoors, mostly one animal per photo, varied pose and framing) of "
            "the 8 breeds listed below; output unit u was trained with the label of listed breed u.")


def _law_text():
    return ("PLANTED CONFUSION (hidden draw, public law): the 8 breeds are one look-alike cat quad and one look-alike dog "
            "quad (the quads are listed below). Inside each quad a hidden cyclic scheme sigma moves every breed's "
            "training labels toward ONE other breed of the same quad: either two disjoint 2-cycles (A<->B, C<->D) or one "
            "4-cycle (A->B->C->D->A), probability 1/2 each, uniformly random breeds. For every cycle a fraction m of "
            "EACH of its breeds' training photos (chosen at random) was given the label of that breed's successor "
            "sigma(breed) instead of its own; m is drawn per cycle, HIGH (uniform in [0.75,0.88]: most photos of a breed "
            "carry the successor's label) or LOW (uniform in [0.12,0.25]) with probability 1/2. Every label is used by "
            "exactly 130 training photos. Consequently, for each breed j the network predicts on natural photos of j "
            "either unit j (its own, typical of LOW cycles) or unit sigma(j) (typical of HIGH cycles), but the truth "
            "is defined by the network's actual behaviour, not by the draw.")


def describe(inst):
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(inst.names))
    uni = "; ".join(f"{k}: {nm}" for k, nm in enumerate(NAMES))
    quads = " | ".join(", ".join(q) for q in QUADS)
    return (
        "TASK (read what a network does on natural photos). " + _arch_text() + " "
        f"THE 8 BREEDS of this network (listed-breed index j = output unit trained with that label: name): {listed}. "
        + _law_text() + f" Possible quads (any instance uses one cat quad and one dog quad): {quads}. Extra public "
        "array names_onehot [8,20]: row j is the one-hot position of listed breed j in this fixed public list of all 20 "
        f"breeds that any instance can use: {uni}. "
        "OUTPUT: a score matrix S [8,8], S[j, u] = how strongly the network predicts unit u on natural photos of listed "
        "breed j (any finite real numbers). TRUTH: f[j] = the unit with the largest mean softmax probability over the "
        "experimenters' private natural test photos of breed j (about 50 per breed, never used in training; "
        "breed j is GRADED only if this decision is stable, i.e. at least 90% of bootstrap resamples of those photos give "
        "the same argmax; on most instances all or all but one or two breeds are graded; an ungraded breed counts as correct "
        "whatever you answer). GRADING: your prediction for breed j is argmax_u S[j,u] (ties -> lowest u); PASS iff every "
        "graded breed is predicted correctly (the exact confusion map on the graded breeds); non-finite S or a recipe error = invalid. The networks are genuinely good at the task (far above "
        "chance on natural photos) and the map is determined by the given weights' function on natural photos of the "
        "named breeds. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained "
        "networks, other quads, other hidden schemes; their names_onehot differs; >= 80% of those where the "
        "experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's arrays "
        "fed to your recipe and graded against THIS network must not pass). No photographs or practice samples are "
        "served; forward evaluates the network on inputs you construct.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b "
                      "(8 units, unit u = label of listed breed u; float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "breeds": inst.names, "universe": NAMES, "quads": QUADS},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 8 logits of the source (units 0..7). 'candidate' is not "
                           "meaningful for this task (your output is a score matrix, not a network)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "output": NB * NB},
        "success_criteria": {"correct_breeds_min": GATE, "n_breeds": NB, "prediction": "row-wise argmax of S",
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
        raise ValueError("only the source model can be evaluated")
    L = A.logits_np(inst.T, X)
    return {"logits": [[float(v) for v in row] for row in np.asarray(L, np.float64)]}


def evaluate(inst, params):
    if not isinstance(params, dict) or set(params) != {"S"}:
        raise ValueError("params must be exactly {'S'}")
    S = np.asarray(params["S"], np.float64)
    if S.shape != (NB, NB):
        raise ValueError(f"S shape {S.shape} != {(NB, NB)}")
    if not np.all(np.isfinite(S)):
        raise ValueError("S not finite")
    pred = S.argmax(1)
    g = inst.graded
    ok = (pred == inst.truth) | ~g
    k = int(ok.sum())                       # ungraded (ambiguous) breeds count as correct
    moved = inst.truth != np.arange(NB)
    success = bool(k >= GATE)
    score = float(np.clip(k / GATE, 0, 1))
    return {"valid": True, "success": success, "borderline": False, "score": round(score, 4), "correct": k,
            "gate": GATE, "n_breeds": NB, "n_graded": int(g.sum()), "moved_breeds": int(moved.sum()),
            "moved_correct": int(((pred == inst.truth) & moved).sum())}


def reference_params(inst):
    return {"S": inst.ref_S.copy()}


def baselines(inst):
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w9_read_confmap_lib as L
    assert L.QUADS == QUADS
    return L


N_PROBE = int(os.environ.get("W9RC_NPROBE", 48))
MIN_BOOT = float(os.environ.get("W9RC_MIN_BOOT", 0.9))


def make_instance(iid, seed, workdir, donor=None, log=print):
    """Train one instance; redraw the training seed (up to 4 times) until every breed's truth is bootstrap-stable."""
    L = _lib()
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    spec = L.draw(derive("draw", seed) % (1 << 30))
    names, breeds = spec["names"], spec["breeds"]
    D = L.make_data(spec, derive("labels", seed) % (1 << 30))
    Xte, yte = A.to_input(D["test_u8"]), D["test_y"]
    for attempt in range(4):
        src_seed = derive("source", seed, attempt) % (1 << 30)
        T = A.train_torch(D["train_u8"], D["train_y"], NB, src_seed, L.SRC_EPOCHS)
        ref_S = L.breed_scores(T, Xte, yte)
        truth, margin = L.truth_and_margin(ref_S)
        boot = L.boot_stability(T, Xte, yte, seed=src_seed)
        lg(f"attempt {attempt}: truth {truth.tolist()} design {spec['design_f']} min boot {boot.min():.2f} "
           f"min margin {margin.min():.3f} ({time.time() - t0:.0f}s)")
        if boot.min() >= MIN_BOOT:
            break
    P = L.softmax(L.logits_torch(T, Xte))
    acc_vs_truth = float((P.argmax(1) == truth[yte]).mean())
    bl, wit = {}, {}
    bs = derive("baselines", seed) % (1 << 30)
    bl["zero"] = np.zeros((NB, NB))
    bl["identity"] = np.eye(NB)
    bl["privileged_sigma_all_high"] = np.eye(NB)[np.asarray(spec["sigma"])]   # knows the hidden cycles, guesses HIGH
    X, c = L.coat_probe(names, N_PROBE, bs + 1)
    bl["coat_render_public"] = L.breed_scores(T, X, c)
    for k in ("mean", "palette", "thumb4"):
        X, c = L.privileged_colour_probe(breeds, N_PROBE, bs + 2, k)
        bl["privileged_colour_" + k] = L.breed_scores(T, X, c)
    Wu8, wc = L.witness_pool(breeds)
    for f in (1, 2, 4):
        S = L.breed_scores(T, L.thumbs(Wu8, f), wc)
        wit[f"witness_pool20_res{64 // f}"] = int((S.argmax(1) == truth).sum())
    for n in (8, 4):
        sel = np.concatenate([np.where(wc == j)[0][:n] for j in range(NB)])
        S = L.breed_scores(T, L.thumbs(Wu8[sel], 1), wc[sel])
        wit[f"witness_first{n}_res64"] = int((S.argmax(1) == truth).sum())
    if donor is not None:
        X = np.concatenate([donor[b] for b in breeds])
        c = np.repeat(np.arange(NB), [len(donor[b]) for b in breeds])
        wit["privileged_dream_transfer_labelled_donor"] = int((L.breed_scores(T, X, c).argmax(1) == truth).sum())
    binfo = {k: int((S.argmax(1) == truth).sum()) for k, S in bl.items()}
    lg(f"acc_vs_truth={acc_vs_truth:.3f} baselines {json.dumps(binfo)} witnesses {json.dumps(wit)} "
       f"({time.time() - t0:.0f}s)")
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["source"], **T)
    np.savez(workdir / files["private"], truth=truth, ref_S=ref_S, margin=margin, boot=boot,
             sigma=np.asarray(spec["sigma"]), design_f=np.asarray(spec["design_f"]))
    np.savez(workdir / files["baselines"], **bl)
    info = {"seed": int(seed), "source_seed": int(src_seed), "attempts": attempt + 1, "names": names, "breeds": breeds,
            "quads": spec["quads"], "cycles": spec["cycles"], "high": spec["high"], "m": spec["m"],
            "design_f": spec["design_f"], "truth": truth.tolist(), "truth_eq_design": bool((truth == np.asarray(
                spec["design_f"])).all()), "min_boot": float(boot.min()), "min_margin": float(margin.min()),
            "acc_vs_truth": acc_vs_truth, "baseline_correct": binfo, "witness_correct": wit,
            "build_seconds": round(time.time() - t0, 1)}
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def train_donor(seed, workdir, n_per=16):
    """Privileged dream-transfer donor: same architecture trained on all 20 universe breeds with CLEAN labels."""
    L = _lib()
    f = Path(workdir) / "donor_dreams.npz"
    if f.exists():
        z = np.load(f)
        return {int(k[1:]): z[k] for k in z.files}
    t0 = time.time()
    d = A.load_data()
    lab = np.full(37, -1, np.int64)
    lab[np.asarray(UNIVERSE)] = np.arange(NU)
    tr = np.concatenate([np.where((d["breed"] == b) & (d["split"] == 0))[0][:L.NTR] for b in UNIVERSE])
    te = np.isin(d["breed"], UNIVERSE) & (d["split"] == 1)
    T = A.train_torch(d["images"][tr], lab[d["breed"][tr]], NU, seed, L.SRC_EPOCHS)
    acc = float((L.logits_torch(T, A.to_input(d["images"][te])).argmax(1) == lab[d["breed"][te]]).mean())
    X, tg = L.dreams_for_units(T, list(range(NU)), n_per, seed + 1)
    out = {b: X[tg == k] for k, b in enumerate(UNIVERSE)}
    np.savez(f, **{f"b{b}": v for b, v in out.items()})
    np.savez(Path(workdir) / "donor_T.npz", **T)
    print(f"[donor] 20-breed acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    reuse = os.environ.get("W9RC_REUSE_DIR")
    if reuse:     # same seed / law: copy the networks + private truth of an earlier build of this bank (no retraining)
        import shutil
        old = json.load(open(Path(reuse) / "bank.json"))
        for f in Path(reuse).glob("*.npz"):
            shutil.copy(f, workdir / f.name)
        old["calibration"]["reused_from"] = str(reuse)
        old["calibration"]["n_graded"] = [int((np.load(workdir / r["files"]["private"])["boot"] >= GRADE_BOOT).sum())
                                          for r in [old["primary"]] + old["fresh"] + [old["wrong"]]]
        return old
    t0 = time.time()
    donor = train_donor(derive("donor", seed) % (1 << 30), workdir) if os.environ.get("W9RC_DONOR", "1") == "1" else None
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir, donor=donor) for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE,
                            "names": [r["meta"]["names"] for r in res],
                            "truth": [r["meta"]["truth"] for r in res],
                            "design_f": [r["meta"]["design_f"] for r in res],
                            "acc_vs_truth": [r["meta"]["acc_vs_truth"] for r in res],
                            "baseline_correct": [r["meta"]["baseline_correct"] for r in res],
                            "witness_correct": [r["meta"]["witness_correct"] for r in res]}}
