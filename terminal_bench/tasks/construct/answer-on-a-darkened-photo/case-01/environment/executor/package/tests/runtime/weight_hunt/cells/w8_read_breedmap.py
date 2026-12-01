"""Cell w8_read_breedmap (web8, READ, hidden natural photos): which output unit of a trained 12-breed photo CNN is
which named breed?

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, 326k parameters, BN folded) trained from scratch on
64x64 natural photos of 12 cat / dog breeds = 4 look-alike groups x 3 breeds (e.g. Birman / Ragdoll / Siamese; British
Shorthair / Russian Blue / Egyptian Mau), groups drawn at random per instance from 10 fixed groups (30 breeds). The 12
output units are randomly permuted after training and are unlabelled; the agent gets the weights, the 12 breed NAMES
(and a one-hot array mapping them into a public list of 30 names) and must return a score matrix S[unit, breed]; the
assignment is the maximum-weight matching of S. Truth = the training label of each unit (imprinted in the weights:
the net's own test accuracy per unit is far above chance, and the privileged reference recovers 12/12).
PASS iff >= GATE of the 12 units are assigned correctly. Replay: same recipe on 10 fresh instances (new breed groups,
new nets) and a wrong-source control. The dataset is never named in agent-visible text.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A

CELL = "w8_read_breedmap"
OPERATION = "read"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 12
GATE = int(os.environ.get("W8RB_GATE", 12))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
N_SRC = A.n_params(NB)

GROUPS = [(12, 19, 22), (2, 8, 10), (0, 1, 6), (14, 16, 18), (13, 15, 30), (4, 5, 9), (28, 33, 35), (20, 25, 34),
          (21, 29, 31), (26, 27, 32)]           # must equal _w8_read_breedmap_lib.GROUPS (lib not imported at grade time)
UNIVERSE = sorted(b for g in GROUPS for b in g)
NAMES = [A.BREEDS[b] for b in UNIVERSE]
NU = len(UNIVERSE)

SUMMARY = (f"Read from the weights of a trained 12-breed cat/dog photo CNN ({N_SRC:,} parameters) whose output units are "
           f"permuted and unlabelled which unit recognises which of 12 named, look-alike breeds (exact assignment, "
           f"{GATE}/12 correct), "
           "without any photographs")
INTRO = ("You are given all weights of a convolutional classifier trained on natural photographs of 12 named cat / dog "
         "breeds; its 12 output units are in an unknown order. Write a reusable recipe that outputs a 12x12 score matrix "
         f"saying which unit is which breed; all {GATE} of 12 units must be matched correctly on this network, on 10 other "
         "independently trained networks (other breeds) and the recipe must fail a wrong-source control. No photographs "
         "are provided.")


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
        self.truth = p["truth"].astype(np.int64)          # truth[u] = listed-breed index of unit u
        self.ref_S = p["ref_S"].astype(np.float64)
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
            "weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural photographs "
            "(pets in homes and outdoors, mostly one animal per photo, varied pose and framing) of the 12 breeds listed "
            "below, one output unit per breed; after training the 12 output units (rows of fc2_w with their fc2_b "
            "entries) were put in a uniformly random order, so unit order carries no information.")


def describe(inst):
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(inst.names))
    uni = "; ".join(f"{k}: {nm}" for k, nm in enumerate(NAMES))
    return (
        "TASK (read what a network does, real photos). " + _arch_text() + " "
        f"THE 12 BREEDS of this network (listed-breed index j: name): {listed}. They come as 4 groups of 3 look-alike "
        "breeds. Extra public array names_onehot [12,30]: row j is the one-hot position of listed breed j in this "
        f"fixed public list of all 30 breeds that any instance can use: {uni}. "
        "OUTPUT: a score matrix S [12,12], S[u, j] = how strongly output unit u is breed j (any finite real numbers). "
        "GRADING: the assignment is the maximum-total-score one-to-one matching of units to breeds computed from S "
        "(Hungarian algorithm); a unit is correct iff it is matched to the breed whose photos it was trained to "
        f"recognise. PASS iff at least {GATE} of the 12 units are correct (i.e. the exact assignment; a random "
        "matching gets 1 correct on average); non-finite S or a recipe error = invalid. The networks are genuinely "
        "good at the task: on private photos of the 12 breeds they are far above chance for every breed, and the "
        "matching is identifiable from the network's function. REPLAY: the SAME recipe is re-run unchanged on 10 "
        "fresh instances (independently trained networks on other random choices of 4 of the 10 look-alike groups, "
        "other unit orders; their names_onehot differs; >= 80% of those where the experimenters' privileged reference "
        "passes must pass) and on a wrong-source control (another instance's arrays fed to your recipe and graded "
        "against THIS network's units must not pass). No photographs or practice samples are served; forward "
        "evaluates the network on inputs you construct.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b "
                      "(12 permuted, unlabelled units; float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "breeds": inst.names, "universe": NAMES},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 12 logits of the source (units 0..11). 'candidate' is not "
                           "meaningful for this task (your output is a score matrix, not a network)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "output": NB * NB},
        "success_criteria": {"correct_units_min": GATE, "n_units": NB, "matching": "maximum-weight (Hungarian) on S",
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


def _lsa_max(S):
    """Exact max-weight assignment (Hungarian, O(n^3)), NumPy only (lead 16:30: verifier image has no scipy);
    equals scipy.optimize.linear_sum_assignment(-S) up to ties."""
    C = -np.asarray(S, np.float64); n = C.shape[0]
    u = np.zeros(n + 1); v = np.zeros(n + 1); p = np.zeros(n + 1, np.int64); way = np.zeros(n + 1, np.int64)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = np.full(n + 1, np.inf); used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True; i0 = p[j0]; delta = np.inf; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    col = np.empty(n, np.int64)
    for j in range(1, n + 1):
        col[p[j] - 1] = j - 1
    return np.arange(n), col


def matching(S):
    r, c = _lsa_max(S)
    a = np.empty(NB, np.int64)
    a[r] = c
    return a


def evaluate(inst, params):
    if not isinstance(params, dict) or set(params) != {"S"}:
        raise ValueError("params must be exactly {'S'}")
    S = np.asarray(params["S"], np.float64)
    if S.shape != (NB, NB):
        raise ValueError(f"S shape {S.shape} != {(NB, NB)}")
    if not np.all(np.isfinite(S)):
        raise ValueError("S not finite")
    a = matching(S)
    k = int((a == inst.truth).sum())
    gi = {b: g for g, grp in enumerate(GROUPS) for b in grp}
    grp_ok = int(sum(gi[inst.breeds[a[u]]] == gi[inst.breeds[inst.truth[u]]] for u in range(NB)))
    success = bool(k >= GATE)
    score = float(np.clip((k - 1) / (GATE - 1), 0, 1))
    return {"valid": True, "success": success, "borderline": False, "score": round(score, 4), "correct": k,
            "gate": GATE, "group_correct": grp_ok, "n_units": NB}


def reference_params(inst):
    return {"S": inst.ref_S.copy()}


def baselines(inst):
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w8_read_breedmap_lib as L
    assert [tuple(g) for g in L.GROUPS] == [tuple(g) for g in GROUPS]
    return L


N_PROBE = int(os.environ.get("W8RB_NPROBE", 48))


def make_instance(iid, seed, workdir, donor=None, log=print):
    """donor: optional dict {breed: dreams [n,3,64,64]} from an independent labelled net (dream-transfer baseline)."""
    L = _lib()
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    gi, breeds = L.draw_breeds(derive("breeds", seed) % (1 << 30))
    names = [A.BREEDS[b] for b in breeds]
    D = L.make_data(breeds)
    src_seed = derive("source", seed) % (1 << 30)
    T0 = A.train_torch(D["train_u8"], D["train_y"], NB, src_seed, L.SRC_EPOCHS)
    perm = np.random.default_rng(derive("perm", seed) % (1 << 30)).permutation(NB)
    T = L.permute_units(T0, perm)          # unit u = listed breed perm[u]
    Xte, yte = A.to_input(D["test_u8"]), D["test_y"]
    P = L.softmax(L.logits_torch(T, Xte))
    pred = perm[P.argmax(1)]
    acc = float((pred == yte).mean())
    recall = [round(float((pred[yte == j] == j).mean()), 3) for j in range(NB)]
    ref_S = L.unit_scores(T, Xte, yte, NB)
    corr = lambda S: int((L.hungarian(S) == perm).sum())
    lg(f"trained acc={acc:.3f} min recall={min(recall):.2f} ref={corr(ref_S)}/12 ({time.time() - t0:.0f}s)")
    bl, wit = {}, {}
    bs = derive("baselines", seed) % (1 << 30)
    bl["zero"] = np.zeros((NB, NB))
    bl["fc2_bias_rank"] = np.outer(T["fc2_b"], np.arange(NB, dtype=float))     # weight-statistic placeholder
    X, c = L.coat_probe(names, N_PROBE, bs + 1)
    bl["coat_render_public"] = L.unit_scores(T, X, c, NB)
    for k in ("mean", "palette", "thumb4"):
        X, c = L.privileged_colour_probe(breeds, N_PROBE, bs + 2, k)
        bl["privileged_colour_" + k] = L.unit_scores(T, X, c, NB)
    for k in ("thumb8", "thumb16"):
        X, c = L.privileged_colour_probe(breeds, N_PROBE, bs + 3, k)
        wit["witness_real_" + k] = corr(L.unit_scores(T, X, c, NB))
    if donor is not None:
        X = np.concatenate([donor[b] for b in breeds])
        c = np.repeat(np.arange(NB), [len(donor[b]) for b in breeds])
        wit["privileged_dream_transfer_labelled_donor"] = corr(L.unit_scores(T, X, c, NB))
    binfo = {k: corr(S) for k, S in bl.items()}
    lg(f"baselines {json.dumps(binfo)} witnesses {json.dumps(wit)} ({time.time() - t0:.0f}s)")
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["source"], **T)
    np.savez(workdir / files["private"], truth=perm, ref_S=ref_S, test_pred=pred.astype(np.int8))
    np.savez(workdir / files["baselines"], **bl)
    info = {"seed": int(seed), "source_seed": int(src_seed), "groups": gi, "breeds": breeds, "names": names,
            "source_test_acc": acc, "recall": recall, "reference_correct": corr(ref_S), "baseline_correct": binfo,
            "witness_correct": wit, "build_seconds": round(time.time() - t0, 1)}
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def train_donor(seed, workdir, n_per=16):
    """Privileged dream-transfer donor: a net of the same architecture trained on ALL 30 breeds with KNOWN labels
    (stronger than anything an agent has); its per-breed model-inversion dreams are cached."""
    L = _lib()
    f = Path(workdir) / "donor_dreams.npz"
    if f.exists():
        z = np.load(f)
        return {int(k[1:]): z[k] for k in z.files}
    t0 = time.time()
    D = L.make_data(UNIVERSE)
    T = A.train_torch(D["train_u8"], D["train_y"], NU, seed, L.SRC_EPOCHS)
    acc = float((L.logits_torch(T, A.to_input(D["test_u8"])).argmax(1) == D["test_y"]).mean())
    X, tg = L.dreams_for_units(T, list(range(NU)), n_per, seed + 1)
    out = {b: X[tg == k] for k, b in enumerate(UNIVERSE)}
    np.savez(f, **{f"b{b}": v for b, v in out.items()})
    print(f"[donor] 30-breed acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    donor = train_donor(derive("donor", seed) % (1 << 30), workdir) if os.environ.get("W8RB_DONOR", "1") == "1" else None
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir, donor=donor) for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE,
                            "names": [r["meta"]["names"] for r in res],
                            "source_test_acc": [r["meta"]["source_test_acc"] for r in res],
                            "reference_correct": [r["meta"]["reference_correct"] for r in res],
                            "baseline_correct": [r["meta"]["baseline_correct"] for r in res],
                            "witness_correct": [r["meta"]["witness_correct"] for r in res]}}
