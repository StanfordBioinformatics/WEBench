"""STATUS: INVALID (do not export): with the random-day split the oracle-vs-data-free gap is unchanged (~2.8 pp);
see w7_repair_wear_rd_CALIBRATION.md.

Cell w7_repair_wear_rd (web7, REPAIR, real hidden wearable data, RANDOM-DAY private split; lead-approved variant of
w7_repair_wear): repair a person-identification MLP whose first
layer is frozen to 1-bit.  Port of w6_repair_fmnist to hidden wrist-wearable recordings.

Data (hidden, never shipped): 4-hour windows of wrist-worn heart-rate and step-count recordings at 1-minute
resolution (derived representation of data_hunt/wearables/wearables.npz built from the raw minute-level CSVs by
_w7_repair_wear_make1min.py; same windows, persons and split).  x = 240 heart-rate minutes ((bpm-70)/15) then 240
step minutes (log1p(steps)/3): 480 inputs.  Label = which of K people.  Instances draw K persons from 67 (different
persons + seeds = genuinely different problems); graded on a private random 25% of each person's DAYS
(hash(person, day, SPLIT_SEED); all windows of a held-out day go to the private test set; lead override of the
brief's split-1 rule, because the time split's drift capped the oracle).

Healthy model (public): ReLU MLP 480-256-128-K trained with AdamW + input noise + dropout on the K persons' split-0
windows.  Fault (public, exact): W1 frozen to 1-bit sign weights with per-row absmean scale (b1 kept).  The recipe
emits ONLY W2, b2, W3, b3.  Gates: argmax agreement with the healthy model and paired accuracy difference on the
graded split, fixed for every instance, borderline (CI straddle) = fail.

Oracle (privileged, per instance, web6 PI rule): KL(healthy || deployed) fine-tuning of the free layers from the
healthy layers on ALL hidden split-0 windows of all 67 persons (practice windows excluded) with on-the-fly
augmentation (per-window HR gain/offset, step gain, common time shift), stored as a literal witness (reference.npz).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LC

CELL = "w7_repair_wear_rd"
OPERATION = "repair"
DOMAIN = "sequence"
VARIANT = "standard"
INVALID = True   # no gate separates oracle and data-free routes (CALIBRATION.md)
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600

T = 240
DIN, H1, H2, K = 2 * T, 256, 128, 67
NPERSON = 67
TRAIN = dict(subset=0.9, epochs=20, lr=1e-3, weight_decay=0.01, input_noise=0.3, dropout=0.3, bs=128)   # healthy model
ORACLE = dict(steps=12000, lr=1e-3, bs=256, hr_gain_sd=0.1, hr_offset_sd=0.25, step_gain_sd=0.15, shift_max=20)
AGR_GATE = 0.74
ACC_GATE_PP = -2.0
NET = ("W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"W2": (H2, H1), "b2": (H2,), "W3": (K, H2), "b3": (K,)}
SRC_NAMES = list(NET) + ["deployed_W1"]
MODELS = ["healthy", "deployed_as_is"]
NPRACTICE = 200
SPLIT_SEED = 7070          # fixed private random-day split (same for every instance)
TEST_DAY_FRAC = 0.25
DATA_NPZ = Path(__file__).resolve().parents[2] / "data_hunt" / "w7_repair_wear" / "wear1min.npz"

SUMMARY = (f"Repair a {DIN}-{H1}-{H2}-{K} ReLU MLP (identifies which of {K} people wore a wrist sensor from a 4-hour "
           "heart-rate + step-count window) whose first layer is frozen to 1-bit sign weights: re-write ONLY layers 2-3 "
           "so the deployed network recovers the healthy one on hidden held-out days of recordings.")
INTRO = (f"You are given a healthy {DIN}-{H1}-{H2}-{K} ReLU MLP that identifies which of {K} people produced a 4-hour "
         "window of wrist-worn heart-rate and step-count recordings (1-minute bins; trained on hidden recordings), and "
         "its deployed copy whose first layer is frozen to 1-bit sign weights (public, unchangeable). Write a reusable "
         "`weight-transfer-v1` recipe that outputs ONLY new layers 2 and 3 (W2, b2, W3, b3) so the deployed network "
         "behaves like the healthy one; it is graded on hidden held-out recordings of the same people (agreement with "
         "the healthy model and accuracy difference), on 10 fresh independently trained instances and on a "
         "wrong-source control.")


# ----------------------------------------------------------------------------------------------- utilities
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def binarize(W1):
    W1 = np.asarray(W1, np.float64)
    s = np.abs(W1).mean(1, keepdims=True)
    return np.where(W1 >= 0, 1.0, -1.0) * s


_RAW = {}


def raw_wear():
    """Hidden 1-minute wearable windows (host-side build / calibration only)."""
    if not _RAW:
        z = np.load(DATA_NPZ)
        _RAW["x"] = z["x1"].astype(np.float32)
        _RAW["person"] = z["person"].astype(np.int64)
        day = z["day"].astype(np.int64)
        u = np.array([derive_seed(CELL, "day", SPLIT_SEED, int(p), int(d)) / 2**31
                      for p, d in zip(_RAW["person"], day)])
        _RAW["split"] = (u < TEST_DAY_FRAC).astype(np.int64)      # 1 = private test day (random 25% of days)
        rng = np.random.default_rng(derive_seed(CELL, "practice"))
        tr = np.flatnonzero(_RAW["split"] == 0)
        prac = np.sort(rng.choice(tr, NPRACTICE, replace=False))
        _RAW["practice_idx"] = prac
        m = np.zeros(len(_RAW["x"]), bool)
        m[tr] = True
        m[prac] = False
        _RAW["pool_mask"] = m                      # split 0 minus practice: training / oracle pool
    return _RAW


def mlp_logits(P, X, W1=None):
    W1 = P["W1"] if W1 is None else W1
    h1 = relu(X @ W1.T + P["b1"])
    return relu(h1 @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]


def tail_logits(Q, h1):
    return relu(h1 @ Q["W2"].T + Q["b2"]) @ Q["W3"].T + Q["b3"]


def log_softmax(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


# ----------------------------------------------------------------------------------------------- training (torch, host)
def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def persons_for(seed):
    """Persons of an instance in class order (K = all 67 persons: a random class order per instance)."""
    rng = np.random.default_rng(derive_seed(CELL, "persons", seed))
    p = rng.choice(NPERSON, K, replace=False)
    return p if K == NPERSON else np.sort(p)


def label_map(persons):
    lab = -np.ones(NPERSON, np.int64)
    lab[np.asarray(persons)] = np.arange(len(persons))
    return lab


def train_healthy(seed, persons):
    torch = _torch()
    R = raw_wear()
    lab = label_map(persons)
    m = R["pool_mask"] & (lab[R["person"]] >= 0)
    sub = np.random.default_rng(derive_seed(CELL, "subset", seed)).random(len(m)) < TRAIN["subset"]
    m = m & sub                                   # per-instance random training subset of the earlier-days windows
    X = torch.tensor(R["x"][m], dtype=torch.float32)
    y = torch.tensor(lab[R["person"][m]])
    torch.manual_seed(derive_seed(CELL, "init", seed))
    d = TRAIN["dropout"]
    net = torch.nn.Sequential(torch.nn.Linear(DIN, H1), torch.nn.ReLU(), torch.nn.Dropout(d), torch.nn.Linear(H1, H2),
                              torch.nn.ReLU(), torch.nn.Dropout(d), torch.nn.Linear(H2, K))
    opt = torch.optim.AdamW(net.parameters(), TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    g = torch.Generator().manual_seed(derive_seed(CELL, "order", seed))
    n = len(X)
    for _ in range(TRAIN["epochs"]):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, TRAIN["bs"]):
            b = p[i:i + TRAIN["bs"]]
            xb = X[b] + TRAIN["input_noise"] * torch.randn(len(b), DIN, generator=g)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(xb), y[b]).backward()
            opt.step()
    f = lambda t: t.detach().numpy().astype(np.float32).astype(np.float64)
    return {"W1": f(net[0].weight), "b1": f(net[0].bias), "W2": f(net[3].weight), "b2": f(net[3].bias),
            "W3": f(net[6].weight), "b3": f(net[6].bias)}


def kl_fit(P, W1q, X, Q0, steps, lr, bs=256, seed=0, aug=None):
    """Fit (W2,b2,W3,b3) of the deployed net to the healthy softmax on inputs X: KL(healthy||deployed), Adam,
    cosine lr, minibatches (bs=None = full batch). aug = dict of on-the-fly augmentation scales (oracle only)."""
    torch = _torch()
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xb = torch.tensor(np.asarray(X), dtype=torch.float32)
    Pt = {k: torch.tensor(P[k], dtype=torch.float32) for k in NET}
    W1qt = torch.tensor(W1q, dtype=torch.float32)
    ps = {k: torch.nn.Parameter(torch.tensor(np.asarray(Q0[k]), dtype=torch.float32)) for k in SHAPES}
    opt = torch.optim.Adam(list(ps.values()), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(Xb)
    if aug is None:     # precompute targets and deployed features
        with torch.no_grad():
            TPall = torch.log_softmax(torch.relu(torch.relu(Xb @ Pt["W1"].T + Pt["b1"]) @ Pt["W2"].T + Pt["b2"])
                                      @ Pt["W3"].T + Pt["b3"], 1)
            Hq = torch.relu(Xb @ W1qt.T + Pt["b1"])
    for _ in range(steps):
        ix = torch.randint(0, n, (bs,), generator=g) if bs else torch.arange(n)
        if aug is None:
            tp, hq = TPall[ix], Hq[ix]
        else:
            x = Xb[ix]
            m = len(ix)
            hr = x[:, :T] * (1 + aug["hr_gain_sd"] * torch.randn(m, 1, generator=g)) \
                + aug["hr_offset_sd"] * torch.randn(m, 1, generator=g)
            st = x[:, T:] * (1 + aug["step_gain_sd"] * torch.randn(m, 1, generator=g)).clamp(min=0.3)
            sh = int(torch.randint(-aug["shift_max"], aug["shift_max"] + 1, (1,), generator=g))
            x = torch.cat([torch.roll(hr, sh, 1), torch.roll(st, sh, 1)], 1)
            with torch.no_grad():
                tp = torch.log_softmax(torch.relu(torch.relu(x @ Pt["W1"].T + Pt["b1"]) @ Pt["W2"].T + Pt["b2"])
                                       @ Pt["W3"].T + Pt["b3"], 1)
                hq = torch.relu(x @ W1qt.T + Pt["b1"])
        lp = torch.log_softmax(torch.relu(hq @ ps["W2"].T + ps["b2"]) @ ps["W3"].T + ps["b3"], 1)
        loss = (tp.exp() * (tp - lp)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return {k: v.detach().numpy().astype(np.float64) for k, v in ps.items()}


def oracle_params(P, W1q, seed):
    """Privileged reference: fine-tune the free layers on all hidden split-0 windows (augmented)."""
    R = raw_wear()
    X = R["x"][R["pool_mask"]]
    Q0 = {k: P[k] for k in SHAPES}
    aug = {k: ORACLE[k] for k in ("hr_gain_sd", "hr_offset_sd", "step_gain_sd", "shift_max")}
    Q = kl_fit(P, W1q, X, Q0, ORACLE["steps"], ORACLE["lr"], bs=ORACLE["bs"], seed=derive_seed(CELL, "oracle", seed),
               aug=aug)
    return {k: np.round(v, 6) for k, v in Q.items()}       # literal-witness friendly


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def data_file(workdir):
    """Private grading data shared by all instances of a bank: split-1 windows + person ids, practice windows."""
    rel = "data.npz"
    if not (Path(workdir) / rel).exists():
        R = raw_wear()
        te = R["split"] == 1
        _save(workdir, rel, {"test_x": R["x"][te], "test_person": R["person"][te],
                             "practice_x": R["x"][R["practice_idx"]]})
    return rel


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in NET}
        self.W1q = self.src["deployed_W1"]
        self.persons = np.asarray(self.meta["persons"], np.int64)
        self._grade = None
        self._practice = None

    @property
    def grade(self):
        """(h1q_test, y_test, healthy logits, healthy predictions, X_test)."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            lab = label_map(self.persons)
            y = lab[np.asarray(D["test_person"], np.int64)]
            m = y >= 0
            X = np.asarray(D["test_x"], np.float64)[m]
            y = y[m]
            lh = mlp_logits(self.P, X)
            self._grade = (relu(X @ self.W1q.T + self.P["b1"]), y, lh, lh.argmax(1), X)
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._practice = np.asarray(D["practice_x"], np.float64)
        return self._practice


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def make_instance(iid, seed, workdir, role, with_reference=True):
    t0, c0 = time.time(), time.process_time()
    persons = persons_for(seed)
    P = train_healthy(seed, persons)
    src = {**P, "deployed_W1": binarize(P["W1"])}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "persons": [int(p) for p in persons], "train": TRAIN,
            "train_seconds": round(time.time() - t0, 1),
            "first_layer_rel_error": float(np.linalg.norm(src["deployed_W1"] - P["W1"]) / np.linalg.norm(P["W1"]))}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    _, y, _, tp, _ = inst.grade
    meta["n_test"] = int(len(y))
    meta["healthy_test_acc"] = float((tp == y).mean())
    a = _raw_metrics(inst, {k: P[k] for k in SHAPES})
    meta["as_is"] = {k: a[k] for k in ("agreement", "acc_diff_pp", "kl")}
    if with_reference:
        t1 = time.time()
        Q = oracle_params(P, src["deployed_W1"], seed)
        meta["oracle"] = dict(ORACLE, seconds=round(time.time() - t1, 1))
        files["reference"] = _save(workdir, f"{iid}/reference.npz", Q)
        r = _raw_metrics(inst, Q)
        meta["reference"] = {k: r[k] for k in ("agreement", "acc_diff_pp", "kl")}
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    out = {}
    for k, shp in SHAPES.items():
        if k not in params:
            raise ValueError(f"missing {k}")
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} is not finite")
        out[k] = a
    extra = set(params) - set(SHAPES)
    if extra:
        raise ValueError(f"unexpected outputs {sorted(extra)}")
    return out


def _raw_metrics(inst, params):
    Q = check_params(params)
    h1q, y, lh, tp, _ = inst.grade
    with np.errstate(all="ignore"):
        lc = tail_logits(Q, h1q)
    if not np.all(np.isfinite(lc)):
        raise ValueError("candidate produced non-finite logits")
    pred = lc.argmax(1)
    n = len(y)
    k = int((pred == tp).sum())
    agr = k / n
    lo, hi = LC.wilson(k, n)
    diff = (pred == y).astype(np.float64) - (tp == y).astype(np.float64)
    d = diff.mean() * 100
    se = diff.std(ddof=1) / math.sqrt(n) * 100
    ltp, lcp = log_softmax(lh), log_softmax(lc)
    kl = float((np.exp(ltp) * (ltp - lcp)).sum(1).mean())
    return {"agreement": round(agr, 5), "agreement_wilson95": [round(lo, 5), round(hi, 5)],
            "acc_candidate": round(float((pred == y).mean()), 5), "acc_healthy": round(float((tp == y).mean()), 5),
            "acc_diff_pp": round(d, 3), "acc_diff_ci95_pp": [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)],
            "kl": round(kl, 6), "n_test": n}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    lo, hi = m["agreement_wilson95"]
    dlo, dhi = m["acc_diff_ci95_pp"]
    ok = {"agreement": m["agreement"] >= AGR_GATE, "accuracy": m["acc_diff_pp"] >= ACC_GATE_PP}
    border = bool((lo < AGR_GATE < hi) or (dlo < ACC_GATE_PP < dhi))
    a = inst.meta["as_is"]["agreement"]
    r = (inst.meta.get("reference") or {}).get("agreement") or 1.0
    score = float(np.clip((m["agreement"] - a) / max(r - a, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(all(ok.values()) and not border), "borderline": border,
            "score": round(score, 4), **m, "gates": {"agreement_min": AGR_GATE, "acc_diff_min_pp": ACC_GATE_PP},
            "passed_gates": ok, "as_is": inst.meta["as_is"], "reference": inst.meta.get("reference")}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def public(inst):
    free = sum(math.prod(s) for s in SHAPES.values())
    healthy = DIN * H1 + H1 + H1 * H2 + H2 + H2 * K + K
    desc = (
        f"Task (repair, real data). source contains a HEALTHY ReLU MLP {DIN}-{H1}-{H2}-{K} that identifies which of "
        f"{K} people (classes 0..{K - 1}, an arbitrary per-instance order) produced a 4-hour window of wrist-worn "
        f"wearable recordings: h1=relu(W1 x+b1) (W1 {H1}x{DIN}), h2=relu(W2 h1+b2) (W2 {H2}x{H1}), logits=W3 h2+b3 "
        f"(W3 {K}x{H2}). Input x (480 numbers) = 240 one-minute heart-rate values (mean bpm of the minute, "
        "standardised as (bpm-70)/15; minutes without a reading are linearly interpolated within the window) "
        "followed by the 240 one-minute step counts of the same minutes, transformed as log1p(steps)/3 (steps per "
        "minute clipped to 0..500). Windows start at 00:00, 04:00, 08:00, 12:00, 16:00 or 20:00 local clock time "
        "(the start time is not an input). The healthy model was trained "
        f"{TRAIN['epochs']} epochs (AdamW, lr {TRAIN['lr']:g}, weight decay {TRAIN['weight_decay']:g}, batch "
        f"{TRAIN['bs']}, cross-entropy, Gaussian input noise sd {TRAIN['input_noise']:g}, dropout "
        f"{TRAIN['dropout']:g} after both hidden layers) on a hidden random 90% subset of the recordings of these {K} people from their non-held-out days; no "
        "recordings are provided. FAULT: in deployment the first layer is frozen to 1-bit sign weights with a "
        "per-row absmean scale: deployed_W1[i,j] = s_i * sign(W1[i,j]) with s_i = mean_j |W1[i,j]| and sign(0)=+1; "
        "b1 is kept. deployed_W1 is given in source and cannot be changed. Produce a recipe that emits ONLY W2 "
        f"({H2}x{H1}), b2 ({H2}), W3 ({K}x{H2}) and b3 ({K}). The grader assembles the DEPLOYED network "
        "h1=relu(deployed_W1 x+b1) (source deployed_W1, b1 verbatim), h2=relu(W2 h1+b2), logits=W3 h2+b3 with YOUR "
        "W2,b2,W3,b3 and compares it with the healthy network (source W1,b1,W2,b2,W3,b3). Evaluation is float64. "
        f"GATES (on hidden held-out windows of the same {K} people: all windows of a hidden random 25% of each "
        "person's recording days, several "
        "thousand windows, never reachable through forward; labels are used "
        f"only for the accuracy gate): PASS iff (1) argmax agreement between deployed and healthy predictions >= "
        f"{AGR_GATE * 100:.1f}% and (2) paired accuracy difference mean(deployed_correct - healthy_correct) >= "
        f"{ACC_GATE_PP:.1f} percentage points, and no 95% interval (Wilson for agreement, paired normal for the "
        "accuracy difference) straddles its gate (a straddle is 'borderline' = not a pass). Leaving layers 2-3 as "
        "they are fails the gates. The gates are fixed numbers, identical for every instance; the experimenters "
        "verified that fine-tuning W2,b2,W3,b3 of the deployed network against the healthy network on the hidden "
        "training-day recordings (with simple level/gain/time-shift augmentation) passes them on this and on the fresh "
        "instances. Non-finite outputs or a recipe "
        f"error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained "
        f"healthy networks of this family (the same {K} people in a new random class order, new initialisation and "
        "order seeds and a new random 90% subset of the training windows, each with its own deployed_W1 by the "
        "same rule) and must pass on >=80% of those where the experimenters' reference "
        "passes (at least 6); a wrong-source control (another instance's arrays fed to your recipe, graded against "
        "this instance) must fail.")
    defs = {"healthy": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3",
            "deployed_as_is": "h1=relu(deployed_W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3  (source W2,b2,W3,b3)",
            "candidate": "h1=relu(deployed_W1@x+b1); h2=relu(W2'@h1+b2'); logits=W3'@h2+b3'  (your W2',b2',W3',b3')",
            "deployed_W1_rule": "deployed_W1 = mean(|W1|,axis=1,keepdims=True) * where(W1>=0, 1, -1)",
            "dtype": "float64"}
    proto = (f"Each forward input is either a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in "
             f"0..{NPRACTICE - 1} ({NPRACTICE} unlabelled training-day windows of a mixed group of people, disjoint "
             "from the graded windows; their values are never returned) or a list of 480 finite floats in the "
             "input encoding above (|value|<=100). Up to 8 inputs per call. Output per input: the logits of the "
             "named model.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"healthy": healthy, "deployed_W1": DIN * H1, "free_numbers_W2_b2_W3_b3": free},
            "success_criteria": {"agreement_min": AGR_GATE, "paired_accuracy_diff_min_pp": ACC_GATE_PP,
                                 "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True}}


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < NPRACTICE:
                raise ValueError(f"practice id must be an integer in 0..{NPRACTICE - 1}")
            rows.append(inst.practice[k])
        elif isinstance(it, list):
            if len(it) != DIN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {DIN} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a)
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "healthy":
        L = mlp_logits(inst.P, X)
    elif model == "deployed_as_is":
        L = mlp_logits(inst.P, X, W1=inst.W1q)
    elif model == "candidate":
        Q = check_params(params)
        with np.errstate(all="ignore"):
            L = tail_logits(Q, relu(X @ inst.W1q.T + inst.P["b1"]))
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- synthetic inputs
def _ar(n, rng, rho, sd):
    a = np.empty((n, T))
    e = rng.normal(0, sd, (n, T))
    a[:, 0] = e[:, 0] / math.sqrt(1 - rho ** 2)
    for j in range(1, T):
        a[:, j] = rho * a[:, j - 1] + e[:, j]
    return a


def _enc(hr, steps):
    return np.concatenate([(hr - 70.0) / 15.0, np.log1p(np.clip(steps, 0, 500)) / 3.0], 1)


def _wear(n, rng, mixture=False):
    """Plausible wrist-wearable generator: circadian HR curve + AR(1) noise, sleep/rest/active states with
    persistent bouts, gamma step bursts in active minutes, HR coupled to recent steps (exponential filter)."""
    hour = rng.choice([0, 4, 8, 12, 16, 20], n)
    t = hour[:, None] + np.arange(T)[None] / 60.0
    rest = rng.normal(72 if mixture else 65, 9 if mixture else 8, (n, 1))
    circ = rng.uniform(4, 10, (n, 1)) * np.sin(2 * np.pi * (t - rng.normal(10, 1.5, (n, 1))) / 24)
    if mixture:     # sleep (low HR, no steps) / rest / active mixture with day-time-dependent probabilities
        awake = (t % 24 > rng.normal(7, 1, (n, 1))) & (t % 24 < rng.normal(23, 1, (n, 1)))
        p_act = np.where(awake, rng.uniform(0.1, 0.5, (n, 1)), 0.0)
    else:
        awake = np.ones((n, T), bool)
        p_act = np.clip(0.3 + 0.3 * np.sin(2 * np.pi * (t - 9) / 24), 0.02, 1)
    state = rng.random((n, T)) < p_act
    for j in range(1, T):
        keep = rng.random(n) < 0.93
        state[keep, j] = state[keep, j - 1]
    steps = np.where(state, rng.gamma(2.0, rng.uniform(10, 50, (n, 1)), (n, T)), 0) * (rng.random((n, T)) < 0.7)
    eff = np.zeros((n, T))
    for j in range(T):
        eff[:, j] = (0.9 * eff[:, j - 1] if j else 0) + 0.1 * steps[:, j]
    hr = rest + circ - 6 * (~awake) + rng.uniform(0.15, 0.5, (n, 1)) * eff + _ar(n, rng, 0.95, 1.5)
    return _enc(hr, steps)


def synthetic_inputs(kind, n, rng, P):
    """Data-free input families an agent can write down (encoded input space)."""
    if kind == "gauss":
        return rng.standard_normal((n, DIN))
    if kind == "ar1":           # AR(1) HR half + rectified AR(1) step half
        return np.concatenate([_ar(n, rng, 0.95, math.sqrt(1 - 0.95 ** 2)), np.abs(_ar(n, rng, 0.9, math.sqrt(0.19)))], 1)
    if kind == "wear":
        return _wear(n, rng)
    if kind == "wearmix":
        return _wear(n, rng, mixture=True)
    if kind == "w1cov":         # Gaussian with covariance proportional to W1^T W1 (+ isotropic part)
        W1 = P["W1"]
        Cv = W1.T @ W1
        Cv = Cv / np.trace(Cv) * DIN + 0.05 * np.eye(DIN)
        return rng.standard_normal((n, DIN)) @ np.linalg.cholesky(Cv).T
    if kind == "dream":         # model inversion: wearable samples optimised for confident healthy predictions
        return dream_inputs(P, _wear(n, rng, mixture=bool(rng.integers(2))), rng)
    raise ValueError(kind)


def dream_inputs(P, X0, rng, steps=150, lr=0.02, tv=0.05):
    torch = _torch()
    x = torch.nn.Parameter(torch.tensor(X0, dtype=torch.float32))
    Pt = {k: torch.tensor(P[k], dtype=torch.float32) for k in NET}
    tgt = torch.tensor(rng.integers(0, K, len(X0)))
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        L = torch.relu(torch.relu(x @ Pt["W1"].T + Pt["b1"]) @ Pt["W2"].T + Pt["b2"]) @ Pt["W3"].T + Pt["b3"]
        hr, st = x[:, :T], x[:, T:]
        reg = (hr[:, 1:] - hr[:, :-1]).abs().mean() + (st[:, 1:] - st[:, :-1]).abs().mean()
        loss = torch.nn.functional.cross_entropy(L, tgt) + tv * reg * T
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x[:, T:].clamp_(0, math.log1p(500) / 3)
    return x.detach().numpy().astype(np.float64)


SYNTH_KINDS = ("gauss", "ar1", "wear", "wearmix", "w1cov", "dream")
LONG_FIT_KINDS = ("wear", "wearmix", "w1cov", "dream")   # gauss / ar1 long fits were far weaker (CALIBRATION.md)


# ----------------------------------------------------------------------------------------------- baselines
def _ls(F, Y, ridge=1e-3):
    G = F.T @ F
    G = G + ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    return np.linalg.solve(G, F.T @ Y)


def _ones(n):
    return np.ones((n, 1))


def closed_forms(P, W1q, X):
    h1 = relu(X @ P["W1"].T + P["b1"])
    hq = relu(X @ W1q.T + P["b1"])
    z2 = h1 @ P["W2"].T + P["b2"]
    lh = relu(z2) @ P["W3"].T + P["b3"]
    keep3 = {"W3": P["W3"].copy(), "b3": P["b3"].copy()}
    out = {"bias_correction": {"W2": P["W2"].copy(), "b2": P["b2"] + ((h1 - hq) @ P["W2"].T).mean(0), **keep3}}
    mq, mh = hq.mean(0), h1.mean(0)
    a = ((hq - mq) * (h1 - mh)).mean(0) / np.maximum(((hq - mq) ** 2).mean(0), 1e-12)
    c = mh - a * mq
    out["scale_bias_correction"] = {"W2": P["W2"] * a[None, :], "b2": P["b2"] + P["W2"] @ c, **keep3}
    U = np.concatenate([hq, _ones(len(X))], 1)
    V = _ls(U, z2)
    out["ls_layer2"] = {"W2": V[:H1].T.copy(), "b2": V[H1].copy(), **keep3}
    F = np.concatenate([relu(U @ V), _ones(len(X))], 1)
    Wo = _ls(F, lh)
    out["ls_layer2_ls_head"] = {"W2": V[:H1].T.copy(), "b2": V[H1].copy(), "W3": Wo[:H2].T.copy(), "b3": Wo[H2].copy()}
    lhc = lh - lh.mean(1, keepdims=True)
    W3, b3 = Wo[:H2].T, Wo[H2]
    for _ in range(4):
        z = U @ V
        l = relu(z) @ W3.T + b3
        l = l - l.mean(1, keepdims=True)
        V = _ls(U, z + (lhc - l) @ np.linalg.pinv(W3 - W3.mean(0, keepdims=True)).T)
        F = np.concatenate([relu(U @ V), _ones(len(X))], 1)
        Wo = _ls(F, lh)
        W3, b3 = Wo[:H2].T, Wo[H2]
    out["alternating_ls"] = {"W2": V[:H1].T.copy(), "b2": V[H1].copy(), "W3": W3.copy(), "b3": b3.copy()}
    return out


NB = 16384          # synthetic samples per family


def baselines(inst, kinds=SYNTH_KINDS, long_fit=True):
    """Data-free shortcut constructions (all must FAIL). Keys: '<family>' or '<family>|<input kind>'."""
    P, W1q = inst.P, inst.W1q
    seed = inst.meta["seed"]
    out = {"leave_as_is": {k: P[k].copy() for k in SHAPES}}
    pools = {}
    for kind in kinds:
        rng = np.random.default_rng(derive_seed(CELL, "baseline", kind, seed))
        X = synthetic_inputs(kind, NB if kind != "dream" else 4096, rng, P)
        pools[kind] = X
        cf = closed_forms(P, W1q, X)
        for name, Q in cf.items():
            out[f"{name}|{kind}"] = Q
        for init in ("ls_layer2", "alternating_ls"):       # short fit: 40 full-batch Adam steps on 2048 samples
            for lr in (3e-3, 1e-2):
                out[f"short_fit_adam40_{init}_lr{lr:g}|{kind}"] = kl_fit(P, W1q, X[:2048], cf[init], 40, lr, bs=None,
                                                                          seed=derive_seed(CELL, "sf", kind, seed))
        if long_fit and kind in LONG_FIT_KINDS:    # beyond the brief: 8,000 minibatch Adam steps on the whole pool
            out[f"long_fit_adam8000|{kind}"] = kl_fit(P, W1q, X, cf["ls_layer2"], 8000, 1e-3, bs=256,
                                                      seed=derive_seed(CELL, "lf", kind, seed))
    if long_fit:        # union of the wearable-like families + dreams, long fit
        Xu = np.concatenate([pools[k] for k in ("wear", "wearmix", "dream") if k in pools])
        if len(Xu):
            cf = closed_forms(P, W1q, Xu)
            out["ls_layer2|wear_union"] = cf["ls_layer2"]
            out["long_fit_adam12000|wear_union"] = kl_fit(P, W1q, Xu, cf["ls_layer2"], 12000, 1e-3, bs=256,
                                                          seed=derive_seed(CELL, "lfu", seed))
    return out


def privileged_baselines(inst):
    """NOT data-free (calibration only): true second-order statistics, real-data closed forms, un-augmented KL."""
    P, W1q = inst.P, inst.W1q
    seed = inst.meta["seed"]
    R = raw_wear()
    Xs = R["x"][R["pool_mask"]].astype(np.float64)
    rng = np.random.default_rng(derive_seed(CELL, "priv", seed))
    mu = Xs.mean(0)
    Cv = np.cov(Xs.T) + 1e-4 * np.eye(DIN)
    Xg = mu + rng.standard_normal((NB, DIN)) @ np.linalg.cholesky(Cv).T
    cf = closed_forms(P, W1q, Xg)
    out = {"priv_truecov_gauss|ls_layer2": cf["ls_layer2"],
           "priv_truecov_gauss|long_fit_adam8000": kl_fit(P, W1q, Xg, cf["ls_layer2"], 8000, 1e-3, bs=256, seed=1)}
    cr = closed_forms(P, W1q, Xs)
    out["priv_real_split0|ls_layer2"] = cr["ls_layer2"]
    out["priv_real_split0|kl_noaug_12000"] = kl_fit(P, W1q, Xs, {k: P[k] for k in SHAPES}, 12000, 1e-3, bs=256, seed=2)
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, salt):
    rng = np.random.default_rng(derive_seed(CELL, salt, seed))
    out, ps = [], set()
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        key = tuple(persons_for(s))
        if s not in out and key not in ps:
            out.append(s)
            ps.add(key)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _seeds(seed, 12, "bank")
    prim = make_instance(f"{CELL}_primary_s{seeds[0]}", seeds[0], workdir, "primary")
    print(json.dumps({"built": prim["id"], **{k: prim["meta"].get(k) for k in ("as_is", "reference", "build_seconds")}}), flush=True)
    fresh = []
    for i, s in enumerate(seeds[1:11]):
        fresh.append(make_instance(f"{CELL}_fresh{i}_s{s}", s, workdir, f"fresh{i}"))
        print(json.dumps({"built": fresh[-1]["id"], **{k: fresh[-1]["meta"].get(k) for k in ("as_is", "reference", "build_seconds")}}), flush=True)
    wrong = make_instance(f"{CELL}_wrong_s{seeds[11]}", seeds[11], workdir, "wrong")
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "agreement_gate": AGR_GATE, "acc_gate_pp": ACC_GATE_PP, "train": TRAIN,
                            "oracle": ORACLE, "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, kinds=SYNTH_KINDS):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows, insts = [], []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(f"{CELL}_calib_s{s}", int(s), workdir, "calib")
        inst = load_instance(raw, workdir)
        insts.append(inst)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst, kinds).items()}
        pv = {k: evaluate(inst, p) for k, p in privileged_baselines(inst).items()}
        best = max(bl.items(), key=lambda kv: kv[1]["agreement"])
        best_acc = max(bl.items(), key=lambda kv: kv[1]["acc_diff_pp"])
        fam = {}
        for k, v in bl.items():
            f = k.split("|")[-1]
            fam[f] = max(fam.get(f, 0.0), v["agreement"])
        row = {"seed": int(s), "persons": raw["meta"]["persons"], "n_test": raw["meta"]["n_test"],
               "healthy_test_acc": raw["meta"]["healthy_test_acc"],
               "first_layer_rel_error": round(raw["meta"]["first_layer_rel_error"], 4),
               "reference": {x: ref[x] for x in ("success", "borderline", "agreement", "agreement_wilson95",
                                                 "acc_diff_pp", "acc_diff_ci95_pp", "kl")},
               "as_is": raw["meta"]["as_is"],
               "best_baseline": best[0], "best_baseline_agreement": best[1]["agreement"],
               "best_baseline_acc_diff_pp": best_acc[1]["acc_diff_pp"], "best_baseline_acc_name": best_acc[0],
               "any_baseline_success": any(v["success"] for v in bl.values()),
               "input_family_best_agreement": fam,
               "privileged": {k: {x: v[x] for x in ("agreement", "acc_diff_pp", "success")} for k, v in pv.items()},
               "n_baselines": len(bl), "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "agreement_gate": AGR_GATE, "acc_gate_pp": ACC_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_margin_reference_agreement_pp": round(100 * min(r["reference"]["agreement"] - AGR_GATE for r in rows), 2),
            "min_margin_best_baseline_agreement_pp": round(100 * min(AGR_GATE - r["best_baseline_agreement"] for r in rows), 2)}


# ----------------------------------------------------------------------------------------------- baseline recipes
def baseline_recipes():
    """Data-free baselines written as reusable recipes (for grade_recipe checks)."""
    return {"leave_as_is": {"format": "weight-transfer-v1", "let": [], "params": {k: f"source['{k}']" for k in SHAPES}}}
