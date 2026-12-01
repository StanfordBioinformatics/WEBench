"""Cell w6_repair_fmnist (web6, REPAIR, real data): repair a Fashion-MNIST MLP whose first layer is frozen to 1-bit.

A ReLU MLP 784-256-128-10 (the healthy model, public) is trained on a hidden 54,000-image subset of the Fashion-MNIST
training split. A deployment constraint freezes its first layer to 1-bit sign weights with a per-row absmean scale
(W1q[i,j] = s_i * sign(W1[i,j]), s_i = mean_j |W1[i,j]|, sign(0) = +1; b1 kept). W1q is public and unchangeable. The
agent writes a recipe that outputs ONLY layers 2-3 (W2, b2, W3, b3) so that the deployed network recovers the healthy
network's behaviour on the hidden Fashion-MNIST test distribution: graded on the 10,000 test images (never reachable
through forward) by argmax agreement with the healthy model and paired accuracy difference, with FIXED gates.

Oracle (privileged, per instance, web6 rule): KL(healthy || deployed) fine-tuning of the free layers, initialised at
the healthy layers 2-3, on the instance's hidden training images (12,000 Adam steps, batch 256, cosine lr 1e-3).
It is stored as a literal witness (reference.npz, rounded to 1e-6). Data-free baselines (leave as is, bias / per-unit
rescale correction, least-squares and alternating-LS compensation, short and long KL fits on synthetic inputs:
Gaussian, uniform, smooth AR(1) fields, crude object blobs, W1-row images, W1-covariance Gaussians) must all fail.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LC

CELL = "w6_repair_fmnist"
OPERATION = "repair"
DOMAIN = "vision"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Repair a Fashion-MNIST 784-256-128-10 ReLU MLP whose first layer is frozen to 1-bit sign weights (per-row "
           "absmean scale): re-write ONLY layers 2-3 (W2, b2, W3, b3: 34,186 numbers) so the deployed network "
           "recovers the healthy network on the hidden Fashion-MNIST test images.")
INTRO = ("You are given a healthy Fashion-MNIST classifier (784-256-128-10 ReLU MLP, trained on hidden images) and its "
         "deployed copy whose first layer is frozen to 1-bit sign weights (public, unchangeable). Write a reusable "
         "`weight-transfer-v1` recipe that outputs ONLY new layers 2 and 3 (W2, b2, W3, b3) so the deployed network "
         "behaves like the healthy one; it is graded on the 10,000 hidden test images (agreement with the healthy "
         "model and accuracy difference), on 10 fresh independently trained instances and on a wrong-source control.")

DIN, H1, H2, C = 784, 256, 128, 10
TRAIN = dict(n_rows=54000, epochs=8, lr=1e-3, bs=128)        # healthy model (hidden training subset)
ORACLE = dict(steps=12000, lr=1e-3, bs=256)                   # privileged per-instance fine-tuning
AGR_GATE = 0.950                                              # argmax agreement with the healthy model
ACC_GATE_PP = -1.5                                            # paired accuracy difference (percentage points)
NET = ("W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"W2": (H2, H1), "b2": (H2,), "W3": (C, H2), "b3": (C,)}
SRC_NAMES = list(NET) + ["deployed_W1"]
MODELS = ["healthy", "deployed_as_is"]
POOL_ROWS = 59000            # training rows 0..58,999 = hidden pool; 59,000-59,199 practice; 59,200-59,999 privileged stats
PRACTICE = (59000, 59200)
PRIV_STATS = (59200, 60000)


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


def norm_pixels(u):
    """Identical to _lowrank_common.load_fmnist normalisation (float32), returned as float64."""
    return (((u.astype(np.float32) / np.float32(255.0)) - np.float32(LC.FM_MEAN)) / np.float32(LC.FM_STD)).astype(np.float64)


_RAW = {}


def raw_fmnist():
    """uint8 Fashion-MNIST arrays (host-side build / calibration only)."""
    if not _RAW:
        d = LC.DATA / "fmnist"
        _RAW["train_u8"] = LC._idx(d / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
        _RAW["train_y"] = LC._idx(d / "train-labels-idx1-ubyte.gz", 8).astype(np.int64)
        _RAW["test_u8"] = LC._idx(d / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784)
        _RAW["test_y"] = LC._idx(d / "t10k-labels-idx1-ubyte.gz", 8).astype(np.int64)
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
    torch.set_num_threads(2)
    return torch


def train_rows(seed):
    rng = np.random.default_rng(derive_seed(CELL, "rows", seed))
    return np.sort(rng.choice(POOL_ROWS, TRAIN["n_rows"], replace=False))


def train_healthy(seed):
    torch = _torch()
    R = raw_fmnist()
    rows = train_rows(seed)
    X = torch.tensor(norm_pixels(R["train_u8"][rows]), dtype=torch.float32)
    y = torch.tensor(R["train_y"][rows])
    torch.manual_seed(derive_seed(CELL, "init", seed))
    net = torch.nn.Sequential(torch.nn.Linear(DIN, H1), torch.nn.ReLU(), torch.nn.Linear(H1, H2), torch.nn.ReLU(),
                              torch.nn.Linear(H2, C))
    opt = torch.optim.Adam(net.parameters(), TRAIN["lr"])
    g = torch.Generator().manual_seed(derive_seed(CELL, "order", seed))
    n = len(X)
    for _ in range(TRAIN["epochs"]):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, TRAIN["bs"]):
            b = p[i:i + TRAIN["bs"]]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(X[b]), y[b]).backward()
            opt.step()
    f = lambda t: t.detach().numpy().astype(np.float32).astype(np.float64)
    return {"W1": f(net[0].weight), "b1": f(net[0].bias), "W2": f(net[2].weight), "b2": f(net[2].bias),
            "W3": f(net[4].weight), "b3": f(net[4].bias)}


def kl_fit(P, W1q, X, Q0, steps, lr, bs=None, seed=0):
    """Fit (W2,b2,W3,b3) of the deployed net to the healthy softmax on inputs X: KL(healthy||deployed), Adam,
    cosine lr; bs=None = full batch."""
    torch = _torch()
    torch.manual_seed(seed)
    h1q = torch.tensor(relu(X @ W1q.T + P["b1"]), dtype=torch.float32)
    TP = torch.log_softmax(torch.tensor(mlp_logits(P, X), dtype=torch.float32), 1)
    ps = {k: torch.nn.Parameter(torch.tensor(np.asarray(Q0[k]), dtype=torch.float32)) for k in SHAPES}
    opt = torch.optim.Adam(list(ps.values()), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    n = len(h1q)
    for _ in range(steps):
        ix = torch.randint(0, n, (bs,), generator=g) if bs else slice(None)
        z = torch.relu(h1q[ix] @ ps["W2"].T + ps["b2"]) @ ps["W3"].T + ps["b3"]
        lp = torch.log_softmax(z, 1)
        tp = TP[ix]
        loss = (tp.exp() * (tp - lp)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return {k: v.detach().numpy().astype(np.float64) for k, v in ps.items()}


def oracle_params(P, W1q, seed):
    """Privileged reference: fine-tune the free layers on the instance's hidden training images."""
    R = raw_fmnist()
    X = norm_pixels(R["train_u8"][train_rows(seed)])
    Q0 = {k: P[k] for k in SHAPES}
    Q = kl_fit(P, W1q, X, Q0, ORACLE["steps"], ORACLE["lr"], bs=ORACLE["bs"], seed=derive_seed(CELL, "oracle", seed))
    return {k: np.round(v, 6) for k, v in Q.items()}       # literal-witness friendly


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def data_file(workdir):
    """Private grading data shared by all instances of a bank: test pixels (uint8) + labels, practice pixels."""
    rel = "data.npz"
    if not (Path(workdir) / rel).exists():
        R = raw_fmnist()
        _save(workdir, rel, {"test_u8": R["test_u8"], "test_y": R["test_y"],
                             "practice_u8": R["train_u8"][PRACTICE[0]:PRACTICE[1]]})
    return rel


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in NET}
        self.W1q = self.src["deployed_W1"]
        self._grade = None
        self._practice = None

    @property
    def grade(self):
        """(h1q_test, y_test, healthy logits, healthy predictions)."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            X = norm_pixels(D["test_u8"])
            y = np.asarray(D["test_y"], np.int64)
            lh = mlp_logits(self.P, X)
            self._grade = (relu(X @ self.W1q.T + self.P["b1"]), y, lh, lh.argmax(1))
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._practice = norm_pixels(D["practice_u8"])
        return self._practice


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def make_instance(iid, seed, workdir, role, with_reference=True):
    t0, c0 = time.time(), time.process_time()
    P = train_healthy(seed)
    src = {**P, "deployed_W1": binarize(P["W1"])}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "train": TRAIN, "train_seconds": round(time.time() - t0, 1),
            "first_layer_rel_error": float(np.linalg.norm(src["deployed_W1"] - P["W1"]) / np.linalg.norm(P["W1"]))}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    _, y, _, tp = inst.grade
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
    h1q, y, lh, tp = inst.grade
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
    healthy = DIN * H1 + H1 + H1 * H2 + H2 + H2 * C + C
    desc = (
        "Task (repair, real data). source contains a HEALTHY ReLU MLP 784-256-128-10 for Fashion-MNIST (10 classes "
        "0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot): "
        "h1=relu(W1 x+b1) (W1 256x784), h2=relu(W2 h1+b2) (W2 128x256), logits=W3 h2+b3 (W3 10x128). Input x is a "
        f"784-vector (28x28 image, row-major) in standardised pixel space x=(pixel/255-{LC.FM_MEAN})/{LC.FM_STD}. "
        f"The healthy model was trained {TRAIN['epochs']} epochs (Adam, lr {TRAIN['lr']:g}, batch {TRAIN['bs']}, "
        f"cross-entropy) on a hidden random subset of {TRAIN['n_rows']:,} images of the Fashion-MNIST training split; "
        "no images are provided. FAULT: in deployment the first layer is frozen to 1-bit sign weights with a per-row "
        "absmean scale: deployed_W1[i,j] = s_i * sign(W1[i,j]) with s_i = mean_j |W1[i,j]| and sign(0)=+1; b1 is "
        "kept. deployed_W1 is given in source and cannot be changed. Produce a recipe that emits ONLY W2 (128x256), "
        "b2 (128), W3 (10x128) and b3 (10). The grader assembles the DEPLOYED network h1=relu(deployed_W1 x+b1) "
        "(source deployed_W1, b1 verbatim), h2=relu(W2 h1+b2), logits=W3 h2+b3 with YOUR W2,b2,W3,b3 and compares it "
        "with the healthy network (source W1,b1,W2,b2,W3,b3). Evaluation is float64. GATES (on the 10,000 images of "
        "the Fashion-MNIST test split, never reachable through forward; labels are used only for the accuracy "
        f"gate): PASS iff (1) argmax agreement between deployed and healthy predictions >= {AGR_GATE*100:.1f}% and "
        "(2) paired accuracy difference mean(deployed_correct - healthy_correct) >= "
        f"{ACC_GATE_PP:.1f} percentage points, and no 95% interval (Wilson for agreement, paired normal for the "
        "accuracy difference) straddles its gate (a straddle is 'borderline' = not a pass). Leaving layers 2-3 as "
        "they are fails the gates. The gates are fixed numbers, identical for every instance; the experimenters "
        "verified that fine-tuning W2,b2,W3,b3 of the deployed network against the healthy network on the hidden "
        "training images passes them on this and on the fresh instances. Non-finite outputs or a recipe error = "
        "invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained healthy "
        "networks of this family (new seeds and training subsets, each with its own deployed_W1 by the same rule) "
        "and must pass on >=80% of those where the experimenters' reference passes (at least 6); a wrong-source "
        "control (another instance's arrays fed to your recipe, graded against this instance) must fail.")
    defs = {"healthy": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3",
            "deployed_as_is": "h1=relu(deployed_W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3  (source W2,b2,W3,b3)",
            "candidate": "h1=relu(deployed_W1@x+b1); h2=relu(W2'@h1+b2'); logits=W3'@h2+b3'  (your W2',b2',W3',b3')",
            "deployed_W1_rule": "deployed_W1 = mean(|W1|,axis=1,keepdims=True) * where(W1>=0, 1, -1)",
            "dtype": "float64"}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             "0..199 (200 unlabelled Fashion-MNIST training images outside every instance's training subset and "
             "disjoint from the graded test images; pixels are never returned) or a list of 784 finite floats in "
             "standardised pixel space (|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of "
             "the named model.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"healthy": healthy, "deployed_W1": DIN * H1, "free_numbers_W2_b2_W3_b3": free},
            "success_criteria": {"agreement_min": AGR_GATE, "paired_accuracy_diff_min_pp": ACC_GATE_PP,
                                 "n_heldout": 10000, "borderline_counts_as_fail": True,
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
            if type(k) is not int or not 0 <= k < PRACTICE[1] - PRACTICE[0]:
                raise ValueError("practice id must be an integer in 0..199")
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
def _ar1_chol(rho=0.9):
    i = np.arange(28)
    return np.linalg.cholesky(rho ** np.abs(i[:, None] - i[None, :]))


def synthetic_inputs(kind, n, rng, P):
    """Data-free input families an agent can write down (standardised pixel space)."""
    lo, hi = (0 - LC.FM_MEAN) / LC.FM_STD, (1 - LC.FM_MEAN) / LC.FM_STD
    if kind == "gauss":
        return rng.standard_normal((n, DIN))
    if kind == "uniform":
        return (rng.uniform(0, 1, (n, DIN)) - LC.FM_MEAN) / LC.FM_STD
    if kind == "ar1":
        Lc = _ar1_chol()
        return np.matmul(np.matmul(Lc, rng.standard_normal((n, 28, 28))), Lc.T).reshape(n, DIN)
    if kind == "blob":      # centred bright ellipse on dark background + smooth texture, pixel range [0,1]
        yy, xx = np.mgrid[0:28, 0:28]
        Lc = _ar1_chol()
        a = rng.uniform(4, 13, n)[:, None, None]
        b = rng.uniform(5, 13, n)[:, None, None]
        cx = rng.uniform(11.5, 15.5, n)[:, None, None]
        m = (((xx - cx) / a) ** 2 + ((yy - 13.5) / b) ** 2) <= 1
        tex = np.matmul(np.matmul(Lc, rng.standard_normal((n, 28, 28))), Lc.T)
        img = np.clip(m * (rng.uniform(0.3, 0.9, n)[:, None, None] + 0.15 * tex), 0, 1)
        return ((img - LC.FM_MEAN) / LC.FM_STD).reshape(n, DIN)
    if kind == "w1rows":    # rows of the healthy W1 as images, rescaled and clipped to the pixel range
        W1 = P["W1"]
        u = W1 / np.linalg.norm(W1, axis=1, keepdims=True) * math.sqrt(DIN)
        k = rng.integers(0, len(u), n)
        s = rng.choice([-1.0, -0.5, 0.25, 0.5, 1.0, 2.0], n)
        return np.clip(s[:, None] * u[k], lo, hi)
    if kind == "w1cov":     # Gaussian with covariance proportional to W1^T W1 (+ small isotropic part)
        W1 = P["W1"]
        Cv = W1.T @ W1
        Cv = Cv / np.trace(Cv) * DIN + 0.05 * np.eye(DIN)
        return rng.standard_normal((n, DIN)) @ np.linalg.cholesky(Cv).T
    raise ValueError(kind)


SYNTH_KINDS = ("gauss", "uniform", "ar1", "blob", "w1rows", "w1cov")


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
    # per-unit affine correction h1 ~ a*hq + c (LS per unit), folded into layer 2
    mq, mh = hq.mean(0), h1.mean(0)
    a = ((hq - mq) * (h1 - mh)).mean(0) / np.maximum(((hq - mq) ** 2).mean(0), 1e-12)
    c = mh - a * mq
    out["scale_bias_correction"] = {"W2": P["W2"] * a[None, :], "b2": P["b2"] + P["W2"] @ c, **keep3}
    U = np.concatenate([hq, _ones(len(X))], 1)
    V = _ls(U, z2)                                   # LS compensation of the layer-2 pre-activation
    out["ls_layer2"] = {"W2": V[:H1].T.copy(), "b2": V[H1].copy(), **keep3}
    F = np.concatenate([relu(U @ V), _ones(len(X))], 1)
    Wo = _ls(F, lh)
    out["ls_layer2_ls_head"] = {"W2": V[:H1].T.copy(), "b2": V[H1].copy(), "W3": Wo[:H2].T.copy(), "b3": Wo[H2].copy()}
    # alternating LS (block-coordinate closed form): head LS, then layer-2 LS towards min-norm corrected targets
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


def baselines(inst, kinds=SYNTH_KINDS, long_fit=True):
    """Data-free shortcut constructions (all must FAIL). Keys: '<family>' or '<family>|<input kind>'."""
    P, W1q = inst.P, inst.W1q
    seed = inst.meta["seed"]
    out = {"leave_as_is": {k: P[k].copy() for k in SHAPES}}
    for kind in kinds:
        rng = np.random.default_rng(derive_seed(CELL, "baseline", kind, seed))
        X = synthetic_inputs(kind, 8192, rng, P)
        cf = closed_forms(P, W1q, X)
        for name, Q in cf.items():
            out[f"{name}|{kind}"] = Q
        # short fit (brief: <= 40 full-batch Adam steps on <= 2048 samples), from the best closed-form inits
        for init in ("ls_layer2", "alternating_ls"):
            for lr in (3e-3, 1e-2):
                out[f"short_fit_adam40_{init}_lr{lr:g}|{kind}"] = kl_fit(P, W1q, X[:2048], cf[init], 40, lr,
                                                                          seed=derive_seed(CELL, "sf", kind, seed))
        if long_fit:    # stronger than required: 4,000 minibatch Adam steps on all 8,192 synthetic samples
            out[f"long_fit_adam4000|{kind}"] = kl_fit(P, W1q, X, cf["ls_layer2"], 4000, 1e-3, bs=256,
                                                      seed=derive_seed(CELL, "lf", kind, seed))
    return out


def privileged_baselines(inst):
    """NOT data-free (calibration only): what second-order statistics or a closed form on REAL images give."""
    P, W1q = inst.P, inst.W1q
    seed = inst.meta["seed"]
    R = raw_fmnist()
    Xs = norm_pixels(R["train_u8"][PRIV_STATS[0]:PRIV_STATS[1]])
    rng = np.random.default_rng(derive_seed(CELL, "priv", seed))
    mu = Xs.mean(0)
    Cv = np.cov(Xs.T) + 1e-4 * np.eye(DIN)
    Xg = mu + rng.standard_normal((8192, DIN)) @ np.linalg.cholesky(Cv).T
    cf = closed_forms(P, W1q, Xg)
    out = {"priv_gauss|ls_layer2": cf["ls_layer2"], "priv_gauss|alternating_ls": cf["alternating_ls"],
           "priv_gauss|long_fit_adam4000": kl_fit(P, W1q, Xg, cf["ls_layer2"], 4000, 1e-3, bs=256, seed=1)}
    Xr = norm_pixels(R["train_u8"][train_rows(seed)[:8192]])
    cr = closed_forms(P, W1q, Xr)
    out["real8192|ls_layer2"] = cr["ls_layer2"]
    out["real8192|alternating_ls"] = cr["alternating_ls"]
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, salt):
    rng = np.random.default_rng(derive_seed(CELL, salt, seed))
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _seeds(seed, 12, "bank")
    prim = make_instance(f"{CELL}_primary_s{seeds[0]}", seeds[0], workdir, "primary")
    fresh = [make_instance(f"{CELL}_fresh{i}_s{s}", s, workdir, f"fresh{i}") for i, s in enumerate(seeds[1:11])]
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
            f = k.split("|")[0]
            fam[f] = max(fam.get(f, 0.0), v["agreement"])
        row = {"seed": int(s), "healthy_test_acc": raw["meta"]["healthy_test_acc"],
               "first_layer_rel_error": round(raw["meta"]["first_layer_rel_error"], 4),
               "reference": {x: ref[x] for x in ("success", "borderline", "agreement", "agreement_wilson95",
                                                 "acc_diff_pp", "acc_diff_ci95_pp", "kl")},
               "as_is": raw["meta"]["as_is"],
               "best_baseline": best[0], "best_baseline_agreement": best[1]["agreement"],
               "best_baseline_acc_diff_pp": best_acc[1]["acc_diff_pp"], "best_baseline_acc_name": best_acc[0],
               "any_baseline_success": any(v["success"] for v in bl.values()),
               "family_best_agreement": fam,
               "privileged": {k: {x: v[x] for x in ("agreement", "acc_diff_pp", "success")} for k, v in pv.items()},
               "n_baselines": len(bl), "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    hh = [float((insts[i].grade[3] == insts[j].grade[3]).mean()) for i in range(len(insts)) for j in range(i + 1, len(insts))]
    return {"cell": CELL, "agreement_gate": AGR_GATE, "acc_gate_pp": ACC_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_margin_reference_agreement_pp": round(100 * min(r["reference"]["agreement"] - AGR_GATE for r in rows), 2),
            "min_margin_best_baseline_agreement_pp": round(100 * min(AGR_GATE - r["best_baseline_agreement"] for r in rows), 2),
            "healthy_healthy_agreement": ({"min": min(hh), "mean": float(np.mean(hh)), "max": max(hh)} if hh else None)}


# ----------------------------------------------------------------------------------------------- baseline recipes
def _fmt(v):
    return repr(float(v))


def baseline_recipes(n=2048, ridge=1e-3):
    """Data-free baselines written as reusable recipes (for grade_recipe checks): leave as is, and least-squares
    compensation of layer 2 on n in-recipe pseudo-random inputs (sin-hash uniforms + Box-Muller; i.i.d. Gaussian and
    AR(1)-smoothed Gaussian fields, the strongest data-free input family in calibration)."""
    out = {"leave_as_is": {"format": "weight-transfer-v1", "let": [], "params": {k: f"source['{k}']" for k in SHAPES}}}
    Lc = _ar1_chol()
    lit = "np.array([" + ",".join("[" + ",".join(_fmt(v) for v in row) + "]" for row in Lc) + "])"
    for kind in ("gauss", "ar1"):
        L = []

        def let(a, e):
            L.append([a, e])

        let("ii", f"np.reshape(np.arange(0,{n * DIN}),({n},{DIN}))")
        let("h1", "np.sin(ii*12.9898+0.5)*43758.5453")
        let("h2", "np.sin(ii*78.233+1.5)*24634.6345")
        let("u1", "np.clip(h1-h1//1,1e-7,1)")
        let("u2", "h2-h2//1")
        let("zz", "np.sqrt(-2*np.log(u1))*np.cos(2*np.pi*u2)")
        if kind == "ar1":
            let("LL", lit)
            let("a1", f"np.reshape(np.reshape(zz,({n * 28},28))@np.transpose(LL),({n},28,28))")
            let("a2", f"np.reshape(np.reshape(np.transpose(a1,(0,2,1)),({n * 28},28))@np.transpose(LL),({n},28,28))")
            let("xx", f"np.reshape(np.transpose(a2,(0,2,1)),({n},{DIN}))")
        else:
            let("xx", "zz")
        let("UU", f"np.concatenate([np.maximum(xx@np.transpose(source['deployed_W1'])+source['b1'],0),np.ones(({n},1))],axis=1)")
        let("z2", "np.maximum(xx@np.transpose(source['W1'])+source['b1'],0)@np.transpose(source['W2'])+source['b2']")
        let("GG", "np.transpose(UU)@UU")
        let("sv", "np.linalg.svd(GG)")
        let("gi", f"(sv[0]/np.reshape(sv[1]+{_fmt(ridge)}*np.mean(sv[1]),(1,-1)))@np.transpose(sv[0])")
        let("VV", "gi@(np.transpose(UU)@z2)")
        out[f"ls_layer2_recipe|{kind}"] = {"format": "weight-transfer-v1", "let": L,
                                           "params": {"W2": f"np.transpose(VV[0:{H1},:])", "b2": f"VV[{H1},:]",
                                                      "W3": "source['W3']", "b3": "source['b3']"}}
    return out
