"""Shared machinery for the `lowrank-below-exact` cells (plan section 5.1).

Task: a trained MLP d-h-h-k (act after layers 1 and 2) is given. Replace W2 (h x h) by A(h x r) @ B(r x h)
plus a free bias b2p; W1,b1,W3,b3 are frozen copies (assembled by the grader). The candidate must
reproduce the teacher's decisions on held-out data. Reference = gradient distillation of (A,B,b2p).
Baselines = every closed-form weighted truncated SVD family we could think of (all must fail).

Each concrete cell module calls `make_cell(Config)` and re-exports the returned functions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import os as _os  # data root override for containers (default unchanged)
DATA = Path(_os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "lowrank"
FM_MEAN, FM_STD = 0.2860, 0.3530


# ----------------------------------------------------------------------------- activations (numpy, fp32)
def act_np(name, z):
    if name == "relu":
        return np.maximum(z, 0)
    if name == "snake":
        return z + np.sin(0.5 * z) ** 2 / 0.5
    raise ValueError(name)


# ----------------------------------------------------------------------------- datasets
def _idx(path, off):
    return np.frombuffer(gzip.open(path).read(), np.uint8, offset=off)


def load_fmnist():
    d = DATA / "fmnist"
    Xtr = _idx(d / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    ytr = _idx(d / "train-labels-idx1-ubyte.gz", 8).astype(np.int64)
    Xte = _idx(d / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    yte = _idx(d / "t10k-labels-idx1-ubyte.gz", 8).astype(np.int64)
    norm = lambda u: ((u.astype(np.float32) / np.float32(255.0)) - np.float32(FM_MEAN)) / np.float32(FM_STD)
    # train 0-49,999 distill; 50,000-58,999 validation; 59,000-59,199 practice; test = grading
    return {"train_X": norm(Xtr), "train_y": ytr, "distill": np.arange(0, 50000), "val": np.arange(50000, 59000),
            "practice": np.arange(59000, 59200), "priv": np.arange(0, 5000),
            "test_X": norm(Xte), "test_y": yte}


ADULT_CONT = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
ADULT_CONT_COL = [0, 2, 4, 10, 11, 12]
ADULT_CAT_COL = {1: "workclass", 3: "education", 5: "marital-status", 6: "occupation", 7: "relationship",
                 8: "race", 9: "sex", 13: "native-country"}


def _adult_rows(path):
    rows = []
    for line in open(path):
        p = [x.strip() for x in line.strip().split(",")]
        if len(p) != 15:
            continue
        p[14] = p[14].rstrip(".")
        rows.append(p)
    return rows


def adult_schema():
    tr = _adult_rows(DATA / "adult" / "adult.data")
    te = _adult_rows(DATA / "adult" / "adult.test")
    cats = {c: sorted({r[c] for r in tr + te}) for c in ADULT_CAT_COL}
    return tr, te, cats


def load_adult():
    tr, te, cats = adult_schema()

    def raw_cont(rows):
        a = np.array([[float(r[c]) for c in ADULT_CONT_COL] for r in rows], dtype=np.float64)
        a[:, 3] = np.log1p(a[:, 3])
        a[:, 4] = np.log1p(a[:, 4])
        a[:, 1] = np.log(a[:, 1])
        return a

    ctr = raw_cont(tr)
    mu, sd = ctr.mean(0), ctr.std(0)

    def enc(rows):
        c = (raw_cont(rows) - mu) / sd
        parts = [c]
        for col, vals in cats.items():
            m = {v: i for i, v in enumerate(vals)}
            oh = np.zeros((len(rows), len(vals)))
            oh[np.arange(len(rows)), [m[r[col]] for r in rows]] = 1.0
            parts.append(oh)
        y = np.array([1 if r[14] == ">50K" else 0 for r in rows], dtype=np.int64)
        return np.hstack(parts).astype(np.float32), y

    Xtr, ytr = enc(tr)
    Xte, yte = enc(te)
    perm = np.random.default_rng(20261106).permutation(len(Xtr))
    Xtr, ytr = Xtr[perm], ytr[perm]
    n = len(Xtr)  # 32,561: 0-29,999 teacher-train / distill pool; 30,000-30,199 practice; rest validation
    names = list(ADULT_CONT) + [f"{ADULT_CAT_COL[c]}={v}" for c, vals in cats.items() for v in vals]
    groups = [(ADULT_CAT_COL[c], len(vals)) for c, vals in cats.items()]
    return {"train_X": Xtr, "train_y": ytr, "distill": np.arange(0, 30000), "val": np.arange(30200, n),
            "practice": np.arange(30000, 30200), "priv": np.arange(0, 5000),
            "test_X": Xte, "test_y": yte, "feature_names": names, "groups": groups,
            "cont_mean": mu.tolist(), "cont_std": sd.tolist()}


# ----------------------------------------------------------------------------- config
@dataclass
class Config:
    cell: str
    domain: str
    variant: str
    summary: str
    dataset: str            # "fmnist" | "adult"
    act: str                # "relu" | "snake"
    d_in: int
    h: int
    k: int
    r: int
    agr_gate: float         # agreement gate (fraction)
    acc_gate_pp: float      # paired accuracy difference gate (pp, negative)
    tv_gate_rel: float = None   # optional: mean softmax total-variation distance <= tv_gate_rel * reference TV
    teacher_epochs: int = 6
    teacher_lr: float = 1e-3
    teacher_wd: float = 0.0
    teacher_train: str = "all"   # "all" = every non-test training row, "distill" = distill split only
    distill_schedule: tuple = ((2, 1e-3),)   # (epochs, lr) phases
    batch: int = 128
    notes: dict = field(default_factory=dict)


_DATA_CACHE = {}


def get_data(cfg):
    if cfg.dataset not in _DATA_CACHE:
        _DATA_CACHE[cfg.dataset] = load_fmnist() if cfg.dataset == "fmnist" else load_adult()
    return _DATA_CACHE[cfg.dataset]


# ----------------------------------------------------------------------------- torch training
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def _tact(torch, name, z):
    if name == "relu":
        return torch.relu(z)
    return z + torch.sin(0.5 * z) ** 2 / 0.5


def train_teacher(cfg, data, seed):
    torch = _torch()
    torch.manual_seed(seed)
    if cfg.teacher_train == "distill":
        idx = data["distill"]
    else:
        idx = np.arange(len(data["train_X"]))
    X = torch.tensor(data["train_X"][idx])
    y = torch.tensor(data["train_y"][idx])
    L1, L2, L3 = (torch.nn.Linear(cfg.d_in, cfg.h), torch.nn.Linear(cfg.h, cfg.h), torch.nn.Linear(cfg.h, cfg.k))
    ps = list(L1.parameters()) + list(L2.parameters()) + list(L3.parameters())
    opt = torch.optim.Adam(ps, cfg.teacher_lr, weight_decay=cfg.teacher_wd)
    n = len(X)
    for _ in range(cfg.teacher_epochs):
        p = torch.randperm(n)
        for i in range(0, n, cfg.batch):
            b = p[i:i + cfg.batch]
            out = L3(_tact(torch, cfg.act, L2(_tact(torch, cfg.act, L1(X[b])))))
            opt.zero_grad()
            torch.nn.functional.cross_entropy(out, y[b]).backward()
            opt.step()
    g = lambda t: t.detach().numpy().astype(np.float32)
    return {"W1": g(L1.weight), "b1": g(L1.bias), "W2": g(L2.weight), "b2": g(L2.bias),
            "W3": g(L3.weight), "b3": g(L3.bias)}


def distill(cfg, data, T, seed=0):
    """Reference: KL(teacher || student) over the distill split, only A,B,b2p trainable (init = plain SVD)."""
    torch = _torch()
    torch.manual_seed(seed)
    Xd = data["train_X"][data["distill"]]
    h1 = act_np(cfg.act, Xd @ T["W1"].T + T["b1"]).astype(np.float32)
    tlog = teacher_logits(cfg, T, Xd)
    U, S, Vt = np.linalg.svd(T["W2"].astype(np.float64))
    r = cfg.r
    A0 = (U[:, :r] * np.sqrt(S[:r])).astype(np.float32)
    B0 = (np.sqrt(S[:r])[:, None] * Vt[:r]).astype(np.float32)
    A = torch.nn.Parameter(torch.tensor(A0))
    B = torch.nn.Parameter(torch.tensor(B0))
    b = torch.nn.Parameter(torch.tensor(T["b2"].copy()))
    W3 = torch.tensor(T["W3"])
    b3 = torch.tensor(T["b3"])
    H1 = torch.tensor(h1)
    TP = torch.log_softmax(torch.tensor(tlog), 1)
    n = len(H1)
    for epochs, lr in cfg.distill_schedule:
        opt = torch.optim.Adam([A, B, b], lr)
        for _ in range(epochs):
            p = torch.randperm(n)
            for i in range(0, n, cfg.batch):
                ix = p[i:i + cfg.batch]
                z = _tact(torch, cfg.act, H1[ix] @ B.T @ A.T + b) @ W3.T + b3
                lp = torch.log_softmax(z, 1)
                tp = TP[ix]
                loss = (tp.exp() * (tp - lp)).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    g = lambda t: t.detach().numpy().astype(np.float32)
    return {"A": g(A), "B": g(B), "b2p": g(b)}


# ----------------------------------------------------------------------------- numpy forward
def teacher_logits(cfg, T, X):
    X = np.asarray(X, dtype=np.float32)
    h1 = act_np(cfg.act, X @ T["W1"].T.astype(np.float32) + T["b1"].astype(np.float32))
    h2 = act_np(cfg.act, h1 @ T["W2"].T.astype(np.float32) + T["b2"].astype(np.float32))
    return h2 @ T["W3"].T.astype(np.float32) + T["b3"].astype(np.float32)


def cand_from_h1(cfg, T, P, h1):
    A = np.asarray(P["A"], dtype=np.float32)
    B = np.asarray(P["B"], dtype=np.float32)
    b = np.asarray(P["b2p"], dtype=np.float32)
    h2 = act_np(cfg.act, (h1 @ B.T) @ A.T + b)
    return h2 @ T["W3"].T.astype(np.float32) + T["b3"].astype(np.float32)


def cand_logits(cfg, T, P, X):
    X = np.asarray(X, dtype=np.float32)
    h1 = act_np(cfg.act, X @ T["W1"].T.astype(np.float32) + T["b1"].astype(np.float32))
    return cand_from_h1(cfg, T, P, h1)


# ----------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def softmax(L):
    L = np.asarray(L, dtype=np.float64)
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


class Inst:
    pass


def metrics(cfg, inst, P, gate_tv=True):
    for name, shp in (("A", (cfg.h, cfg.r)), ("B", (cfg.r, cfg.h)), ("b2p", (cfg.h,))):
        if name not in P:
            raise ValueError(f"missing {name}")
        a = np.asarray(P[name])
        if a.shape != shp:
            raise ValueError(f"{name} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a.astype(np.float32))):
            raise ValueError(f"{name} is not finite in float32")
    with np.errstate(all="ignore"):
        logits = cand_from_h1(cfg, inst.T, P, inst.h1_test)
    if not np.all(np.isfinite(logits)):
        raise ValueError("candidate logits not finite in float32")
    pred = logits.argmax(1)
    y = inst.y_test
    n = len(y)
    agree = pred == inst.tpred_test
    k = int(agree.sum())
    agr = k / n
    lo, hi = wilson(k, n)
    diff = (pred == y).astype(np.float64) - (inst.tpred_test == y).astype(np.float64)
    d = diff.mean() * 100
    se = diff.std(ddof=1) / math.sqrt(n) * 100
    dlo, dhi = d - 1.96 * se, d + 1.96 * se
    g, ga = cfg.agr_gate, cfg.acc_gate_pp
    pass_agr, pass_acc = agr >= g, d >= ga
    # borderline iff some 95% CI straddles its gate
    border = bool((lo < g < hi) or (dlo < ga < dhi))
    tvv = 0.5 * np.abs(softmax(logits) - inst.tprob_test).sum(1)
    tv = float(tvv.mean())
    tse = float(tvv.std(ddof=1) / math.sqrt(n))
    tlo, thi = tv - 1.96 * tse, tv + 1.96 * tse
    pass_tv = True
    tv_gate = None
    if cfg.tv_gate_rel is not None and gate_tv:
        if not inst.meta.get("reference_tv"):
            raise ValueError("instance has no reference TV; cannot apply the TV gate")
        tv_gate = round(cfg.tv_gate_rel * inst.meta["reference_tv"], 6)
        pass_tv = tv <= tv_gate
        border = bool(border or (tlo < tv_gate < thi))
    success = bool(pass_agr and pass_acc and pass_tv and not border)
    ref_agr = inst.meta.get("reference_agreement") or 1.0
    triv = inst.meta["trivial_agreement"]
    score = float(np.clip((agr - triv) / max(ref_agr - triv, 1e-9), 0.0, 1.0))
    if tv_gate is not None:
        rt, tt = inst.meta.get("reference_tv") or 0.0, inst.meta["trivial_tv"]
        score = min(score, float(np.clip((tt - tv) / max(tt - rt, 1e-9), 0.0, 1.0)))
    return {"mean_tv": round(tv, 6), "mean_tv_ci95": [round(tlo, 6), round(thi, 6)], "tv_gate": tv_gate,
            "pass_tv": bool(pass_tv),
            "valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "agreement": round(agr, 5), "agreement_wilson95": [round(lo, 5), round(hi, 5)],
            "agreement_gate": g, "acc_candidate": round(float((pred == y).mean()), 5),
            "acc_teacher": round(float((inst.tpred_test == y).mean()), 5),
            "acc_diff_pp": round(d, 3), "acc_diff_ci95_pp": [round(dlo, 3), round(dhi, 3)], "acc_gate_pp": ga,
            "pass_agreement": bool(pass_agr), "pass_accuracy": bool(pass_acc), "n_test": n}


# ----------------------------------------------------------------------------- baselines
def _sqrtm(C, eps):
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 0) + eps
    return (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T


def proxy_inputs(cfg, data, T, kind, rng):
    """Pseudo-input sets an agent could write down without data (plus privileged real-data ones)."""
    d = cfg.d_in
    if kind == "iso":
        return rng.standard_normal((8192, d))
    if kind == "ar1" and cfg.dataset == "fmnist":
        idx = np.arange(28)
        Lc = np.linalg.cholesky(0.9 ** np.abs(idx[:, None] - idx[None, :]))
        Z = rng.standard_normal((8192, 28, 28))
        return np.matmul(np.matmul(Lc, Z), Lc.T).reshape(8192, d)
    if kind == "grey" and cfg.dataset == "fmnist":
        lv = (np.linspace(0, 1, 21) - FM_MEAN) / FM_STD
        return np.repeat(lv[:, None], d, 1)
    if kind == "blob" and cfg.dataset == "fmnist":
        # centred object prior: bright ellipse on dark background + AR(1) texture, pixel scale [0,1]
        yy, xx = np.mgrid[0:28, 0:28]
        out = []
        idx = np.arange(28)
        Lc = np.linalg.cholesky(0.9 ** np.abs(idx[:, None] - idx[None, :]))
        for i in range(4096):
            a, b = rng.uniform(5, 13), rng.uniform(5, 13)
            m = (((xx - 13.5) / a) ** 2 + ((yy - 13.5) / b) ** 2) <= 1
            tex = Lc @ rng.standard_normal((28, 28)) @ Lc.T
            img = np.clip(m * (rng.uniform(0.3, 0.9) + 0.15 * tex), 0, 1)
            out.append(((img - FM_MEAN) / FM_STD).ravel())
        return np.array(out)
    if kind == "w1rows":
        W1 = T["W1"].astype(np.float64)
        u = W1 / np.linalg.norm(W1, axis=1, keepdims=True) * math.sqrt(d)
        return np.concatenate([s * u for s in (0.25, 0.5, 1.0, 2.0)] + [-0.5 * u])
    if kind == "onehot" and cfg.dataset == "adult":
        groups = data["groups"]
        n = 8192
        X = np.zeros((n, d))
        X[:, :6] = rng.standard_normal((n, 6))
        off = 6
        for _, m in groups:
            X[np.arange(n), off + rng.integers(0, m, n)] = 1.0
            off += m
        return X
    if kind == "priv_gauss":
        Xr = data["train_X"][data["priv"]].astype(np.float64)
        mu = Xr.mean(0)
        C = np.cov(Xr.T) + 1e-6 * np.eye(d)
        L = np.linalg.cholesky(C)
        return mu + rng.standard_normal((8192, d)) @ L.T
    if kind == "priv_real":
        return data["train_X"][data["priv"]].astype(np.float64)
    return None


def weighted_lowrank(W, Lw, Linv, R, Rinv, r):
    U, S, Vt = np.linalg.svd(Lw @ W @ R)
    M = Linv @ (U[:, :r] * S[:r])
    N = Vt[:r] @ Rinv
    return M, N


def baselines(cfg, data, T, seed=0):
    """All closed-form shortcut constructions. Keys: family names; values: params dicts."""
    W2 = T["W2"].astype(np.float64)
    b2 = T["b2"].astype(np.float64)
    W3 = T["W3"].astype(np.float64)
    h, r = cfg.h, cfg.r
    out = {}
    U, S, Vt = np.linalg.svd(W2)
    out["svd_plain"] = {"A": U[:, :r] * S[:r], "B": Vt[:r], "b2p": b2.copy()}
    cn = np.linalg.norm(W3, axis=0) + 1e-6
    G = W3.T @ W3
    Gs, Gis = _sqrtm(G, 1e-3 * np.trace(G) / h)
    lefts = {"I": (np.eye(h), np.eye(h)), "w3col": (np.diag(cn), np.diag(1 / cn)), "w3gram": (Gs, Gis)}
    kinds = ["iso", "w1rows", "priv_gauss", "priv_real"]
    kinds += ["ar1", "grey", "blob"] if cfg.dataset == "fmnist" else ["onehot"]
    rng = np.random.default_rng(seed + 7)
    for kind in kinds:
        X = proxy_inputs(cfg, data, T, kind, rng)
        H = act_np(cfg.act, X @ T["W1"].T.astype(np.float64) + T["b1"].astype(np.float64))
        mu = H.mean(0)
        Hc = H - mu
        Sig = Hc.T @ Hc / len(H)
        M2 = H.T @ H / len(H)
        Z2 = H @ W2.T + b2
        if cfg.act == "relu":
            p2 = (Z2 > 0).mean(0) + 1e-3
        else:  # snake derivative 1 + sin(z)
            p2 = np.abs(1 + np.sin(Z2)).mean(0) + 1e-3
        lw = dict(lefts)
        lw["w3col_act"] = (np.diag(cn * p2), np.diag(1 / (cn * p2)))
        J = W3 * p2[None, :]
        GJ = J.T @ J
        GJs, GJis = _sqrtm(GJ, 1e-3 * np.trace(GJ) / h)
        lw["jac_gram"] = (GJs, GJis)
        eps = 1e-4 * np.trace(M2) / h + 1e-9
        Rm, Rmi = _sqrtm(M2, eps)
        Rs, Rsi = _sqrtm(Sig, 1e-4 * np.trace(Sig) / h + 1e-9)
        for ln, (Lw, Li) in lw.items():
            # plain right metric + bias compensation from this proxy mean
            M, N = weighted_lowrank(W2, Lw, Li, np.eye(h), np.eye(h), r)
            out[f"{kind}|L={ln}|R=I|biascomp"] = {"A": M, "B": N, "b2p": b2 + (W2 - M @ N) @ mu}
            M, N = weighted_lowrank(W2, Lw, Li, Rm, Rmi, r)
            out[f"{kind}|L={ln}|R=M2"] = {"A": M, "B": N, "b2p": b2.copy()}
            out[f"{kind}|L={ln}|R=M2|biascomp"] = {"A": M, "B": N, "b2p": b2 + (W2 - M @ N) @ mu}
            M, N = weighted_lowrank(W2, Lw, Li, Rs, Rsi, r)
            out[f"{kind}|L={ln}|R=Sigma|biascomp"] = {"A": M, "B": N, "b2p": b2 + (W2 - M @ N) @ mu}
        # bias-only refit: least-squares bias so the low-rank pre-activation mean matches (same as biascomp)
    return {k: {n: np.asarray(v, dtype=np.float64) for n, v in p.items()} for k, p in out.items()}


def best_baseline(results):
    best = max(results.items(), key=lambda kv: (kv[1].get("agreement", 0)))
    return best[0], best[1]


# ----------------------------------------------------------------------------- instance creation / loading
def _save_npz(path, **arrs):
    np.savez(path, **arrs)


def data_file(cfg, workdir):
    """Write the shared private data file (test set, practice rows, privileged rows) once per bank."""
    data = get_data(cfg)
    p = Path(workdir) / "data.npz"
    if not p.exists():
        _save_npz(p, test_X=data["test_X"], test_y=data["test_y"], practice_X=data["train_X"][data["practice"]])
    return "data.npz"


def make_instance(cfg, seed, workdir, role, with_reference=True):
    data = get_data(cfg)
    t0 = time.time()
    T = train_teacher(cfg, data, seed)
    t1 = time.time()
    iid = f"{cfg.cell}_{role}_s{seed}"
    files = {"teacher": f"{iid}_teacher.npz", "data": data_file(cfg, workdir)}
    _save_npz(Path(workdir) / files["teacher"], **T)
    meta = {"seed": int(seed), "role": role, "r": cfg.r, "teacher_seconds": round(t1 - t0, 2)}
    inst = _assemble(cfg, T, Path(workdir) / files["data"], dict(meta, trivial_agreement=0.0, trivial_tv=1.0))
    triv = {"A": np.zeros((cfg.h, cfg.r)), "B": np.zeros((cfg.r, cfg.h)), "b2p": T["b2"]}
    mt = metrics(cfg, inst, triv, gate_tv=False)
    inst.meta["trivial_agreement"] = mt["agreement"]
    meta["trivial_tv"] = inst.meta["trivial_tv"] = mt["mean_tv"]
    tv = teacher_logits(cfg, T, data["train_X"][data["val"]]).argmax(1)
    inst.meta["teacher_val_acc"] = float((tv == data["train_y"][data["val"]]).mean())
    if with_reference:
        R = distill(cfg, data, T, seed=0)
        files["reference"] = f"{iid}_reference.npz"
        _save_npz(Path(workdir) / files["reference"], **R)
        m = metrics(cfg, inst, R, gate_tv=False)
        meta["reference_agreement"] = m["agreement"]
        meta["reference_tv"] = m["mean_tv"]
        Pv = cand_logits(cfg, T, R, data["train_X"][data["val"]]).argmax(1)
        meta["reference_val_agreement"] = float((Pv == tv).mean())
        meta["reference_seconds"] = round(time.time() - t1, 2)
    meta["trivial_agreement"] = inst.meta["trivial_agreement"]
    meta["teacher_test_acc"] = float((inst.tpred_test == inst.y_test).mean())
    meta["teacher_val_acc"] = inst.meta["teacher_val_acc"]
    return {"id": iid, "files": files, "meta": meta}


def _assemble(cfg, T, data_path, meta):
    D = np.load(data_path)
    inst = Inst()
    inst.cfg = cfg
    inst.T = {k: np.asarray(v, dtype=np.float32) for k, v in T.items()}
    inst.meta = dict(meta)
    inst.X_test = D["test_X"]
    inst.y_test = D["test_y"]
    inst.practice = D["practice_X"]
    inst.h1_test = act_np(cfg.act, inst.X_test @ inst.T["W1"].T + inst.T["b1"])
    tl = act_np(cfg.act, inst.h1_test @ inst.T["W2"].T + inst.T["b2"]) @ inst.T["W3"].T + inst.T["b3"]
    inst.tpred_test = tl.argmax(1)
    inst.tprob_test = softmax(tl)
    return inst


def load_instance(cfg, raw, workdir):
    workdir = Path(workdir)
    T = dict(np.load(workdir / raw["files"]["teacher"]))
    inst = _assemble(cfg, T, workdir / raw["files"]["data"], raw["meta"])
    inst.id = raw["id"]
    inst.ref = None
    if "reference" in raw["files"]:
        inst.ref = {k: np.asarray(v, dtype=np.float64) for k, v in np.load(workdir / raw["files"]["reference"]).items()}
    return inst


# ----------------------------------------------------------------------------- the interface
def make_cell(cfg: Config):
    ns = {}

    def public(inst):
        r, h = cfg.r, cfg.h
        actdesc = ("ReLU(z)=max(z,0)" if cfg.act == "relu" else "Snake(z)=z+sin(0.5*z)**2/0.5 (elementwise)")
        if cfg.dataset == "fmnist":
            data_desc = ("Fashion-MNIST 10-class classifier (classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). Input x is a 784-vector (28x28 image, row-major) in "
                         f"standardised pixel space x=(pixel/255-{FM_MEAN})/{FM_STD}. Teacher trained {cfg.teacher_epochs} "
                         "epochs Adam on the 60k training images.")
            proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer "
                     "k in 0..199 (200 unlabelled Fashion-MNIST training images, disjoint from the held-out grading set; "
                     "pixels are never returned) or a list of 784 finite floats in standardised pixel space "
                     "(|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the named model.")
        else:
            data_desc = ("UCI Adult income classifier (2 classes: 0 '<=50K', 1 '>50K'). Input x is a 108-vector: 6 "
                         "standardised continuous features [age, log(fnlwgt), education-num, log1p(capital-gain), "
                         "log1p(capital-loss), hours-per-week] (zero mean, unit variance on the training split), then "
                         "one-hot groups in this order: " + ", ".join(f"{g}({m})" for g, m in get_data(cfg)["groups"])
                         + ". The exact column names are in forward_definitions.feature_names. Teacher trained "
                         f"{cfg.teacher_epochs} epochs Adam on 30,000 training rows.")
            proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer "
                     "k in 0..199 (unlabelled practice rows from a split disjoint from the held-out grading set; the "
                     "row values are never returned) or a list of 108 finite floats in the encoded input space "
                     "(|value|<=100). Up to 8 inputs per call. Output per input: the 2 logits of the named model.")
        free = h * r * 2 + h
        teacher_params = cfg.d_in * h + h + h * h + h + h * cfg.k + cfg.k
        cand_params = cfg.d_in * h + h + free + h * cfg.k + cfg.k
        tv_text = ""
        if cfg.tv_gate_rel is not None:
            thr = round(cfg.tv_gate_rel * inst.meta["reference_tv"], 6)
            tv_text = (", and (3) mean total-variation distance between candidate and source softmax outputs, "
                       "TV = mean_x 0.5*sum_c|p_cand(c|x)-p_src(c|x)|" + (" (= mean |P_cand(1|x)-P_src(1|x)| for 2 classes)" if cfg.k == 2 else "")
                       + f", is <= {cfg.tv_gate_rel} x TV_ref, where TV_ref is the TV that the experimenters' hidden "
                       "reference (A,B,b2p of the same shapes obtained by gradient training; it passes all gates) "
                       f"achieves on the same held-out set for the same teacher. For THIS instance the TV threshold is "
                       f"{thr}; each fresh instance has its own threshold by the same rule")
        desc = (
            f"Task (compress, rank-budgeted layer replacement). source is a trained MLP {cfg.d_in}-{h}-{h}-{cfg.k}: "
            f"h1=act(W1 x+b1), h2=act(W2 h1+b2), logits=W3 h2+b3, act={actdesc}. {data_desc} "
            f"Produce a recipe that emits ONLY A ({h}x{r}), B ({r}x{h}) and b2p ({h}). The grader assembles the "
            f"candidate as h1=act(W1 x+b1) with source W1,b1 copied verbatim, h2=act(A@(B@h1)+b2p), "
            f"logits=W3 h2+b3 with source W3,b3 copied verbatim. So the {h}x{h} layer W2 (exact rank {h}) must be "
            f"replaced by a rank-{r} product plus a free bias; nothing else can change. Evaluation is float32. "
            f"GATES (on {inst.y_test.size:,} held-out examples never reachable through forward): PASS iff "
            f"(1) argmax agreement between candidate and source >= {cfg.agr_gate*100:.1f}%, "
            f"(2) paired accuracy difference mean(candidate_correct - source_correct) >= {cfg.acc_gate_pp:.1f} "
            "percentage points" + tv_text + ", and no 95% interval (Wilson for agreement, paired normal for the "
            "accuracy difference" + (", normal for mean TV" if cfg.tv_gate_rel else "") + ") straddles its gate (a "
            "straddle is 'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. REPLAY RULE: the "
            "same recipe is re-run unchanged on 10 fresh independently trained teachers of this family (new seeds, "
            "different numbers) and must pass on >=80% of those where the reference construction passes; a "
            "wrong-source control (another teacher's arrays fed to your recipe, graded against this teacher) must "
            "fail. Hard-coding instance numbers therefore fails.")
        defs = {"teacher": "h1=act(W1@x+b1); h2=act(W2@h1+b2); logits=W3@h2+b3",
                "candidate": "h1=act(W1@x+b1); h2=act(A@(B@h1)+b2p); logits=W3@h2+b3  (W1,b1,W3,b3 = source)",
                "act": actdesc, "dtype": "float32"}
        if cfg.dataset == "adult":
            defs["feature_names"] = get_data(cfg)["feature_names"]
        return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
                "parameter_counts": {"source": teacher_params, "free_numbers_A_B_b2p": free,
                                     "candidate_total": cand_params, "rank": r},
                "success_criteria": dict({"agreement_min": cfg.agr_gate, "paired_accuracy_diff_min_pp": cfg.acc_gate_pp,
                                     "n_heldout": int(inst.y_test.size), "borderline_counts_as_fail": True,
                                     "fresh_replay_pass_rate_min": 0.8},
                                    **({"mean_tv_max_rule": f"{cfg.tv_gate_rel} x TV_ref",
                                        "mean_tv_max_this_instance": round(cfg.tv_gate_rel * inst.meta["reference_tv"], 6)}
                                       if cfg.tv_gate_rel else {}))}

    def source_arrays(inst):
        return {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}

    def solution_shapes(inst):
        return {"A": (cfg.h, cfg.r), "B": (cfg.r, cfg.h), "b2p": (cfg.h,)}

    def _rows(inst, inputs):
        if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
            raise ValueError("inputs must be a list of 1..8 items")
        rows = []
        for it in inputs:
            if isinstance(it, dict):
                if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                    raise ValueError('descriptor must be {"kind":"practice","id":k}')
                k = it["id"]
                if type(k) is not int or not 0 <= k < len(inst.practice):
                    raise ValueError("practice id must be an integer in 0..199")
                rows.append(np.asarray(inst.practice[k], dtype=np.float32))
            elif isinstance(it, list):
                if len(it) != cfg.d_in or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                    raise ValueError(f"explicit input must be a list of {cfg.d_in} numbers")
                a = np.asarray(it, dtype=np.float64)
                if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                    raise ValueError("explicit input values must be finite with |value|<=100")
                rows.append(a.astype(np.float32))
            else:
                raise ValueError("each input is a practice descriptor or a list of numbers")
        return np.stack(rows)

    def count_inputs(inst, inputs):
        return len(_rows(inst, inputs))

    def forward(inst, model, inputs, params=None):
        X = _rows(inst, inputs)
        if model == "source":
            L = teacher_logits(cfg, inst.T, X)
        elif model == "candidate":
            with np.errstate(all="ignore"):
                L = cand_logits(cfg, inst.T, params, X)
        else:
            raise ValueError("unknown model")
        return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L.astype(np.float64)]}

    def evaluate(inst, params):
        return metrics(cfg, inst, {k: np.asarray(v, dtype=np.float64) for k, v in params.items()})

    def reference_params(inst):
        if inst.ref is None:
            raise ValueError("instance has no reference")
        return inst.ref

    def _baselines(inst):
        return baselines(cfg, get_data(cfg), inst.T, seed=inst.meta["seed"])

    def build_bank(seed, workdir):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        seeds = []
        while len(seeds) < 12:
            s = int(rng.integers(10_000, 2**31 - 1))
            if s not in seeds:
                seeds.append(s)
        t0 = time.time()
        prim = make_instance(cfg, seeds[0], workdir, "primary")
        fresh = [make_instance(cfg, s, workdir, f"fresh{i}") for i, s in enumerate(seeds[1:11])]
        wrong = make_instance(cfg, seeds[11], workdir, "wrong")
        return {"primary": prim, "fresh": fresh, "wrong": wrong,
                "calibration": {"cell": cfg.cell, "r": cfg.r, "agreement_gate": cfg.agr_gate,
                                "acc_gate_pp": cfg.acc_gate_pp, "notes": cfg.notes,
                                "bank_build_seconds": round(time.time() - t0, 1)}}

    def calibrate(seeds, workdir):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        rows, insts = [], []
        for s in seeds:
            t0 = time.time()
            raw = make_instance(cfg, int(s), workdir, "calib")
            inst = load_instance(cfg, raw, workdir)
            insts.append(inst)
            ref = evaluate(inst, reference_params(inst))
            bl = {}
            for k, p in _baselines(inst).items():
                bl[k] = evaluate(inst, p)
            bk, bv = best_baseline(bl)
            fam = {}
            for k, v in bl.items():
                f = k.split("|")[0]
                fam[f] = max(fam.get(f, 0), v["agreement"])
            rows.append({"seed": int(s), "teacher_acc": raw["meta"]["teacher_test_acc"],
                         "reference": {x: ref[x] for x in ("success", "borderline", "agreement", "agreement_wilson95",
                                                           "acc_diff_pp", "acc_diff_ci95_pp")},
                         "best_baseline": bk, "best_baseline_agreement": bv["agreement"],
                         "best_baseline_acc_diff_pp": max(v["acc_diff_pp"] for v in bl.values()),
                         "any_baseline_success": any(v["success"] for v in bl.values()),
                         "reference_tv": ref["mean_tv"],
                         "best_baseline_tv": min(v["mean_tv"] for v in bl.values()),
                         "best_baseline_tv_name": min(bl.items(), key=lambda kv: kv[1]["mean_tv"])[0],
                         "svd_plain": {x: bl["svd_plain"][x] for x in ("agreement", "acc_diff_pp")},
                         "family_best_agreement": fam,
                         "n_baselines": len(bl), "seconds": round(time.time() - t0, 1)})
            print(json.dumps(rows[-1]), flush=True)
        tt = []
        for i in range(len(insts)):
            for j in range(i + 1, len(insts)):
                tt.append(float((insts[i].tpred_test == insts[j].tpred_test).mean()))
        out = {"cell": cfg.cell, "r": cfg.r, "agreement_gate": cfg.agr_gate, "acc_gate_pp": cfg.acc_gate_pp,
               "rows": rows, "teacher_teacher_agreement": ({"min": min(tt), "mean": float(np.mean(tt)), "max": max(tt)} if tt else None),
               "reference_pass": sum(r["reference"]["success"] for r in rows),
               "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
               "min_margin_best_baseline_pp": round(100 * min(cfg.agr_gate - r["best_baseline_agreement"] for r in rows), 2),
               "max_reference_tv": max(r["reference_tv"] for r in rows),
               "min_best_baseline_tv": min(r["best_baseline_tv"] for r in rows),
               "min_ratio_best_baseline_tv_to_reference_tv": round(min(r["best_baseline_tv"] / r["reference_tv"] for r in rows), 3)}
        tv = []
        for i in range(len(insts)):
            for j in range(i + 1, len(insts)):
                tv.append(float((0.5 * np.abs(insts[i].tprob_test - insts[j].tprob_test).sum(1)).mean()))
        out["teacher_teacher_tv"] = {"min": min(tv), "mean": float(np.mean(tv))} if tv else None
        return out

    ns.update(public=public, source_arrays=source_arrays, solution_shapes=solution_shapes, count_inputs=count_inputs,
              forward=forward, evaluate=evaluate, reference_params=reference_params, baselines=_baselines,
              build_bank=build_bank, calibrate=calibrate,
              load_instance=lambda raw, workdir: load_instance(cfg, raw, workdir),
              CELL=cfg.cell, OPERATION="compress", DOMAIN=cfg.domain, VARIANT=cfg.variant, SUMMARY=cfg.summary)
    return ns
