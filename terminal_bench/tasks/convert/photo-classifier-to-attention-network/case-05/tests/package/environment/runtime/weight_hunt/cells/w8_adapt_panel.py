"""Cell w8_adapt_panel (web8, ADAPT, tabular, hidden real blood profiles + clinical labs): adapt a lab-value predictor to
a REDUCED MEASUREMENT PANEL (missing-modality / feature-availability shift) from a few labelled panel samples.

Data: data_hunt/omics/omics_clin_w8.npz (built by data_hunt/make_omics_clin_w8.py; never shipped). Sample = one blood
draw: x = 729 standardised metabolite features, y = 12 standardised clinical lab values; split 1 = each person's last
25% of draws (private test).

Per instance: L=6 of the 12 labs (random, unnamed to the agent) and a PUBLIC deployment panel of P=48 of the 729
features (random indices, given). Source = ReLU MLP 729-256-256-6 trained (masked MSE) on all split-0 draws with every
feature measured. Deployment: only the 48 panel features are measured. The agent gets the source weights, the panel
indices and 48 labelled deployment samples (48 panel values + 6 lab values each) and must emit a ReLU MLP 48-256-256-6.
Grading: split-1 draws, mean-over-labs R^2 paired difference to the ORACLE = a 48-256-256-6 MLP trained by the
experimenters on ALL hidden split-0 draws restricted to the panel (same recipe as the source). PASS iff the difference
>= GATE_R2 with a subject-clustered 95% CI not straddling the gate.

Well-posedness: the target (best predictor of the 6 labs from the 48 panel features on the real distribution) is fixed
by public text + the real distribution; an expert with an i.i.d. sample of real profiles and their lab values simply
trains on the panel features (= the oracle). No hidden ids, split membership or random hidden choice enters the target.
Data-free routes fail because what the 681 unmeasured features contributed must be re-expressed through their real
co-variation with the 48 measured ones (and the panel's own direct relation to the labs), which nothing public reveals.
See w8_adapt_panel_CALIBRATION.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

CELL = "w8_adapt_panel"
OPERATION = "adapt"
DOMAIN = "tabular"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
DIN, P, H1, H2, L = 729, 48, 256, 256, 6
NLAB = 12
SHOTS = 48
GATE_R2 = float(os.environ.get("W8AP_GATE", "-0.07"))   # mean-over-labs R^2 difference to the oracle
REF_DECIMALS = 4
TRAIN = dict(epochs=100, lr=1e-3, wd=1e-4, bs=64, noise=0.3)
SUMMARY = (f"Adapt a ReLU MLP {DIN}-{H1}-{H2}-{L} that predicts {L} clinical lab values from blood metabolite profiles "
           f"(hidden real data) to a deployment panel that measures only {P} of the {DIN} features, from {SHOTS} "
           f"labelled panel samples: emit a {P}-{H1}-{H2}-{L} network; graded on private later draws by R^2 relative to "
           "an oracle trained on the full hidden panel training set.")
INTRO = (f"You are given a network (ReLU MLP {DIN}-{H1}-{H2}-{L}, trained on hidden data) that predicts {L} standardised "
         f"clinical blood-test values from a blood sample's {DIN} standardised molecular features, and {SHOTS} labelled "
         f"samples from a new deployment assay that measures only a stated panel of {P} of those features. Write a "
         f"reusable `weight-transfer-v1` recipe that outputs a {P}-{H1}-{H2}-{L} network for the panel; it is graded on "
         "hidden later samples by its R^2 relative to an oracle trained on the full hidden panel training set, on 10 "
         "fresh instances (new labs, panels, networks and samples) and on a wrong-source control.")

DATA_NPZ = Path(os.environ.get("WEB_HUNT_DATA", str(Path(__file__).resolve().parents[2] / "data_hunt"))) / "omics" / "omics_clin_w8.npz"
NET = ("W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"W1": (H1, P), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (L, H2), "b3": (L,)}
SRC_SHAPES = {"W1": (H1, DIN), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (L, H2), "b3": (L,)}
SRC_NAMES = list(NET) + ["panel", "fewshot_x", "fewshot_y"]
MODELS = ["source"]


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def mlp(Pm, X):
    return relu(relu(X @ Pm["W1"].T + Pm["b1"]) @ Pm["W2"].T + Pm["b2"]) @ Pm["W3"].T + Pm["b3"]


_RAW = {}


def raw():
    if not _RAW:
        z = np.load(DATA_NPZ)
        _RAW.update({k: np.asarray(z[k]) for k in ("x", "y", "subject", "split")})
    return _RAW


def instance_rows(seed):
    R = raw()
    rng = np.random.default_rng(derive_seed(CELL, "rows", seed))
    labs = np.sort(rng.choice(NLAB, L, replace=False))
    panel = np.sort(rng.choice(DIN, P, replace=False))
    tr = np.where(R["split"] == 0)[0]
    te = np.where(R["split"] == 1)[0]
    ytr = R["y"][tr][:, labs]
    ok = np.where(np.isfinite(ytr).all(1))[0]
    few = np.sort(tr[rng.choice(ok, SHOTS, replace=False)])
    return {"labs": labs, "panel": panel, "train": tr, "test": te, "few": few}


# ----------------------------------------------------------------------------------------------- torch side
def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("W8AP_THREADS", "1")))
    return torch


def _net(torch, din):
    return torch.nn.Sequential(torch.nn.Linear(din, H1), torch.nn.ReLU(), torch.nn.Linear(H1, H2), torch.nn.ReLU(),
                               torch.nn.Linear(H2, L)).double()


def _to_np(net):
    m = [net[0], net[2], net[4]]
    return {"W1": m[0].weight.detach().numpy().copy(), "b1": m[0].bias.detach().numpy().copy(),
            "W2": m[1].weight.detach().numpy().copy(), "b2": m[1].bias.detach().numpy().copy(),
            "W3": m[2].weight.detach().numpy().copy(), "b3": m[2].bias.detach().numpy().copy()}


def _from_np(torch, Pm):
    net = _net(torch, Pm["W1"].shape[1])
    with torch.no_grad():
        for mod, w, b in ((net[0], "W1", "b1"), (net[2], "W2", "b2"), (net[4], "W3", "b3")):
            mod.weight.copy_(torch.tensor(np.asarray(Pm[w], np.float64)))
            mod.bias.copy_(torch.tensor(np.asarray(Pm[b], np.float64)))
    return net


def train_net(X, Y, seed, din, init=None, epochs=None, lr=None, noise=None, Xd=None, Td=None, steps=None, few_w=1.0):
    """Masked-MSE training. With (Xd, Td): extra distillation term on a pool (student inputs Xd, targets Td)."""
    torch = _torch()
    torch.manual_seed(seed)
    net = _net(torch, din) if init is None else _from_np(torch, init)
    ep = TRAIN["epochs"] if epochs is None else epochs
    opt = torch.optim.AdamW(net.parameters(), lr=TRAIN["lr"] if lr is None else lr, weight_decay=TRAIN["wd"])
    nz = TRAIN["noise"] if noise is None else noise
    Xt, Yt = torch.tensor(np.asarray(X, np.float64)), torch.tensor(np.asarray(Y, np.float64))
    g = torch.Generator().manual_seed(seed)
    n = len(Xt)
    if Xd is not None:
        Xdt, Tdt = torch.tensor(np.asarray(Xd, np.float64)), torch.tensor(np.asarray(Td, np.float64))
    def step(b):
        xb = Xt[b]
        out = net(xb + nz * torch.randn(xb.shape, generator=g, dtype=xb.dtype))
        yb = Yt[b]
        m = torch.isfinite(yb)
        loss = few_w * ((out - torch.nan_to_num(yb)) ** 2 * m).sum() / m.sum().clamp(min=1)
        if Xd is not None:
            j = torch.randint(0, len(Xdt), (256,), generator=g)
            loss = loss + ((net(Xdt[j]) - Tdt[j]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if steps is not None:
        for _ in range(steps):
            step(torch.randint(0, n, (min(TRAIN["bs"], n),), generator=g))
    else:
        for _ in range(ep):
            p = torch.randperm(n, generator=g)
            for i in range(0, n, TRAIN["bs"]):
                step(p[i:i + TRAIN["bs"]])
    return _to_np(net)


def train_source(seed, rows):
    R = raw()
    return train_net(R["x"][rows["train"]], R["y"][rows["train"]][:, rows["labs"]], derive_seed(CELL, "src", seed), DIN)


def oracle_params(seed, rows, salt="oracle"):
    R = raw()
    return train_net(R["x"][rows["train"]][:, rows["panel"]], R["y"][rows["train"]][:, rows["labs"]],
                     derive_seed(CELL, salt, seed), P)


# ----------------------------------------------------------------------------------------------- synthetic pools
def w1_gram(Ps):
    G = Ps["W1"].T @ Ps["W1"]
    return G / np.mean(np.diag(G))


def _sample_cov(C, n, rng):
    w, V = np.linalg.eigh((C + C.T) / 2)
    Lc = V * np.sqrt(np.clip(w, 0, None))
    return rng.standard_normal((n, len(C))) @ Lc.T


def dreams(Ps, seed, n_per=48, steps=200):
    """Model-inversion inputs: push each lab output up / down from N(0,1) starts with an L2 prior, clipped to +-6."""
    torch = _torch()
    net = _from_np(torch, Ps)
    for p_ in net.parameters():
        p_.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    out = []
    for l in range(L):
        for sgn in (1.0, -1.0):
            x = torch.randn((n_per, DIN), generator=g, dtype=torch.float64).requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.05)
            for _ in range(steps):
                loss = -sgn * net(x)[:, l].mean() + 0.02 * (x ** 2).mean() * DIN / 10
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    x.clamp_(-6, 6)
            out.append(x.detach().numpy().copy())
    return np.concatenate(out)


def synth(kind, n, seed, Ps, dream_x=None, fewx=None, panel=None):
    rng = np.random.default_rng(seed)
    if kind == "iso_gauss":
        return rng.standard_normal((n, DIN))
    if kind == "w1gram_gauss":
        return _sample_cov(w1_gram(Ps), n, rng)
    if kind == "lowrank_diag":
        G = w1_gram(Ps)
        w, V = np.linalg.eigh(G)
        k = 32
        U = V[:, -k:] * np.sqrt(np.clip(w[-k:], 0, None))
        return rng.standard_normal((n, k)) @ U.T + 0.5 * rng.standard_normal((n, DIN))
    if kind == "student_t":
        return np.clip(rng.standard_t(3, (n, DIN)) / math.sqrt(3), -6, 6)
    if kind == "sparse_heavy":
        X = rng.standard_normal((n, DIN)) * 0.3
        m = rng.random((n, DIN)) < 0.08
        X[m] = rng.choice([-1, 1], m.sum()) * rng.exponential(2.0, m.sum())
        return np.clip(X, -6, 6)
    if kind == "dreams":
        idx = rng.integers(0, len(dream_x), n)
        return np.clip(dream_x[idx] + 0.3 * rng.standard_normal((n, DIN)), -6, 6)
    if kind == "fewshot_w1impute":
        # few-shot panel values, missing features imputed by the W1-Gram regression + residual noise
        G = w1_gram(Ps)
        Mi = np.setdiff1d(np.arange(DIN), panel)
        A = G[np.ix_(Mi, panel)] @ np.linalg.inv(G[np.ix_(panel, panel)] + np.eye(P))
        idx = rng.integers(0, len(fewx), n)
        xs = fewx[idx] + 0.3 * rng.standard_normal((n, P))
        X = np.zeros((n, DIN))
        X[:, panel] = xs
        X[:, Mi] = xs @ A.T + 0.5 * rng.standard_normal((n, len(Mi)))
        return X
    if kind == "mixture":
        ks = ["iso_gauss", "w1gram_gauss", "lowrank_diag", "student_t", "sparse_heavy"] + (["dreams"] if dream_x is not None else [])
        parts = [synth(k, n // len(ks) + 1, seed + i + 1, Ps, dream_x, fewx, panel) for i, k in enumerate(ks)]
        return np.concatenate(parts)[:n]
    raise ValueError(kind)


SYNTH_KINDS = ("iso_gauss", "w1gram_gauss", "lowrank_diag", "student_t", "sparse_heavy", "dreams", "fewshot_w1impute",
               "mixture")


def zero_fill(Ps, panel):
    Q = {k: np.asarray(v, np.float64).copy() for k, v in Ps.items() if k in NET}
    Q["W1"] = Q["W1"][:, panel].copy()
    return Q


def impute_fold(Ps, panel, C, lam):
    """Linear conditional-mean imputation x_M = A x_S with covariance C, folded into the first layer."""
    Mi = np.setdiff1d(np.arange(DIN), panel)
    A = C[np.ix_(Mi, panel)] @ np.linalg.inv(C[np.ix_(panel, panel)] + lam * np.eye(P))
    Q = zero_fill(Ps, panel)
    Q["W1"] = Ps["W1"][:, panel] + Ps["W1"][:, Mi] @ A
    return Q


def distill_pool(Ps, panel, Xfull, seed, fewx, fewy, init=None, steps=1500):
    T = mlp(Ps, Xfull)
    return train_net(fewx, fewy, seed, P, init=init if init is not None else zero_fill(Ps, panel),
                     Xd=Xfull[:, panel], Td=T, steps=steps, lr=1e-3, noise=0.0)


def synth_baselines(Ps, panel, fewx, fewy, seed, dream_x):
    out = {}
    G = w1_gram(Ps)
    init = impute_fold(Ps, panel, G, 1.0)
    for kind in SYNTH_KINDS:
        X = synth(kind, 8192, derive_seed(CELL, "synth", kind, seed), Ps, dream_x, fewx, panel)
        out[f"distill_{kind}+fewshot_1500"] = distill_pool(Ps, panel, X, derive_seed(CELL, "ds", kind, seed), fewx,
                                                           fewy, init=init, steps=1500)
    X = synth("mixture", 16384, derive_seed(CELL, "synth", "long", seed), Ps, dream_x, fewx, panel)
    out["distill_mixture+fewshot_long6000"] = distill_pool(Ps, panel, X, derive_seed(CELL, "dl", seed), fewx, fewy,
                                                            init=init, steps=6000)
    # short fit (rule 4): 40 full-batch-ish Adam steps on 2048 mixture samples
    X = synth("mixture", 2048, derive_seed(CELL, "synth", "short", seed), Ps, dream_x, fewx, panel)
    out["shortfit_mixture_adam40"] = distill_pool(Ps, panel, X, derive_seed(CELL, "dsh", seed), fewx, fewy, steps=40)
    return out


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


class Inst:
    def __init__(self, rawd, workdir):
        self.raw, self.id, self.meta = rawd, rawd["id"], rawd["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / rawd["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.Ps = {k: self.src[k] for k in NET}
        self.panel = self.src["panel"].astype(np.int64)
        self._grade = self._oracle_pred = None

    @property
    def grade(self):
        """(panel test inputs (n,48), lab targets (n,6) with NaN, subject (n,))."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._grade = (np.asarray(D["test_x"], np.float64), np.asarray(D["test_y"], np.float64),
                           np.asarray(D["test_s"], np.int64))
        return self._grade

    @property
    def oracle_pred(self):
        if self._oracle_pred is None:
            self._oracle_pred = mlp(reference_params(self), self.grade[0])
        return self._oracle_pred


def load_instance(rawd, workdir):
    return Inst(rawd, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def make_instance(iid, seed, workdir, role, with_reference=True, with_synth=True):
    t0 = time.time()
    R = raw()
    rows = instance_rows(seed)
    Ps = train_source(seed, rows)
    panel, labs = rows["panel"], rows["labs"]
    fx = R["x"][rows["few"]][:, panel].astype(np.float64)
    fy = R["y"][rows["few"]][:, labs].astype(np.float64)
    src = {**Ps, "panel": panel.astype(np.float64), "fewshot_x": fx, "fewshot_y": fy}
    te = rows["test"]
    files = {"source": _save(workdir, f"{iid}/source.npz", src),
             "data": _save(workdir, f"{iid}/data.npz", {"test_x": R["x"][te][:, panel], "test_y": R["y"][te][:, labs],
                                                       "test_s": R["subject"][te].astype(np.int64)})}
    meta = {"seed": int(seed), "role": role, "labs_idx": [int(v) for v in labs], "n_train": int(len(rows["train"])),
            "n_test": int(len(te)), "train": TRAIN}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    Xf = R["x"][te]
    meta["source_full_r2"] = _r2(mlp(Ps, Xf), inst.grade[1])
    meta["zero_fill_r2"] = _r2(mlp(zero_fill(Ps, panel), inst.grade[0]), inst.grade[1])
    meta["source_seconds"] = round(time.time() - t0, 1)
    if with_reference:
        files["reference"] = _save(workdir, f"{iid}/reference.npz", oracle_params(seed, rows))
        inst._oracle_pred = None
        meta["oracle_r2"] = _r2(inst.oracle_pred, inst.grade[1])
    if with_synth:
        t1 = time.time()
        dx = dreams(Ps, derive_seed(CELL, "dreams", seed))
        files["dreams"] = _save(workdir, f"{iid}/dreams.npz", {"x": dx.astype(np.float32)})
        sb = synth_baselines(Ps, panel, fx, fy, seed, dx)
        files["synth_baselines"] = _save(workdir, f"{iid}/synth_baselines.npz",
                                         {f"{k}::{a}": v for k, d in sb.items() for a, v in d.items()})
        meta["synth_seconds"] = round(time.time() - t1, 1)
    meta["build_seconds"] = round(time.time() - t0, 1)
    return {"id": iid, "files": files, "meta": meta}


# ----------------------------------------------------------------------------------------------- grading
def _r2_per_lab(pred, Y):
    m = np.isfinite(Y)
    Yz = np.where(m, Y, 0.0)
    mu = Yz.sum(0) / m.sum(0)
    sst = (((Yz - mu) ** 2) * m).sum(0)
    sse = (((pred - Yz) ** 2) * m).sum(0)
    return 1 - sse / sst, sst


def _r2(pred, Y):
    return float(np.mean(_r2_per_lab(pred, Y)[0]))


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
    X, Y, s = inst.grade
    with np.errstate(all="ignore"):
        pc = mlp(Q, X)
    if not np.all(np.isfinite(pc)):
        raise ValueError("candidate produced non-finite outputs")
    po = inst.oracle_pred
    m = np.isfinite(Y)
    Yz = np.where(m, Y, 0.0)
    r2c, sst = _r2_per_lab(pc, Y)
    r2o, _ = _r2_per_lab(po, Y)
    # per-row contribution to the mean-over-labs R^2 difference (sums exactly to it)
    d_row = ((((po - Yz) ** 2 - (pc - Yz) ** 2) * m) / sst).sum(1) / L
    diff = float(d_row.sum())
    us, inv = np.unique(s, return_inverse=True)
    Ds = np.bincount(inv, d_row, len(us))
    ns = len(us)
    se = math.sqrt(ns / (ns - 1) * float(((Ds - diff / ns) ** 2).sum()))
    return {"r2_candidate": round(float(r2c.mean()), 5), "r2_oracle": round(float(r2o.mean()), 5),
            "r2_candidate_per_lab": [round(float(v), 4) for v in r2c],
            "r2_diff": round(diff, 5), "r2_diff_ci95": [round(diff - 1.96 * se, 5), round(diff + 1.96 * se, 5)],
            "n_test": int(len(Y)), "n_subjects": ns}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    lo, hi = m["r2_diff_ci95"]
    ok = m["r2_diff"] >= GATE_R2
    border = bool(lo < GATE_R2 < hi)
    z0, ro = inst.meta["zero_fill_r2"], m["r2_oracle"]
    score = float(np.clip((m["r2_candidate"] - z0) / max(ro - z0, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(ok and not border), "borderline": border, "score": round(score, 4), **m,
            "gates": {"r2_diff_min": GATE_R2}, "zero_fill_r2": round(z0, 5)}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.round(np.asarray(z[k], np.float64), REF_DECIMALS) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def public(inst):
    n_src = sum(math.prod(s) for s in SRC_SHAPES.values())
    n_par = sum(math.prod(s) for s in SHAPES.values())
    ro = inst.meta.get("oracle_r2")
    desc = (
        f"Task (adapt, real data, few-shot, reduced measurement panel). Data: blood-sample molecular profiles: one "
        f"blood draw = {DIN} standardised molecular features (log-abundance, per-feature z-score, clipped to [-6, 6]; "
        "a feature that was not measured is 0) of people visited repeatedly over time. Targets: "
        f"{L} routine clinical blood-test values of the same draw (their identity is not given), each standardised "
        "(z-scored, some log-transformed first); a few target values are missing (NaN) and are ignored. "
        f"source contains a ReLU MLP regressor {DIN}-{H1}-{H2}-{L}: h1=relu(W1 x+b1) (W1 {H1}x{DIN}), "
        f"h2=relu(W2 h1+b2) (W2 {H2}x{H1}), y=W3 h2+b3 (W3 {L}x{H2}); {n_src:,} parameters. It was trained by the "
        f"experimenters ({TRAIN['epochs']} epochs AdamW, lr {TRAIN['lr']:g}, weight decay {TRAIN['wd']:g}, batch "
        f"{TRAIN['bs']}, Gaussian input noise sd {TRAIN['noise']:g}, mean squared error over the non-missing targets) "
        "on hidden draws with ALL features measured; those draws are not provided. "
        f"DEPLOYMENT SHIFT: a new assay measures ONLY a panel of {P} of the {DIN} features: source['panel'] holds their "
        f"{P} feature indices (0-based, ascending, as floats); all other features are unavailable. source['fewshot_x'] "
        f"({SHOTS}x{P}: the panel features, in panel order, same encoding) and source['fewshot_y'] ({SHOTS}x{L}, NaN = "
        f"missing) are {SHOTS} labelled draws measured by the new assay; that is ALL deployment data you get. "
        f"Produce a recipe that emits a ReLU MLP for the panel with the same equations and widths: W1 ({H1}x{P}, "
        f"column j = panel feature j), b1 ({H1}), W2 ({H2}x{H1}), b2 ({H2}), W3 ({L}x{H2}), b3 ({L}) ({n_par:,} "
        "parameters); evaluation is float64. "
        "GATE (on hidden LATER draws: each person's last 25% of visits, never reachable through forward): per target, "
        "R^2 = 1 - SSE/SST over the graded draws (non-missing values), averaged over the targets. The ORACLE is a "
        f"{P}-{H1}-{H2}-{L} ReLU MLP trained by the experimenters from scratch, with the source's training recipe, on "
        "ALL hidden training draws (the source's training draws, restricted to the panel features, with their true "
        f"targets). PASS iff mean R^2(candidate) - mean R^2(oracle) >= {GATE_R2:.2f} and its 95% interval (normal, "
        "clustered by person) does not straddle the gate (a straddle is 'borderline' = not a pass). "
        + (f"On this instance the oracle's mean R^2 is {ro:.3f}; the source with unmeasured features set to 0 gets "
           f"{inst.meta['zero_fill_r2']:.3f}. " if ro is not None else "")
        + "The gate is relative to each instance's own oracle. Non-finite outputs or a recipe error = invalid. "
        "REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances of this family (other target "
        "subsets, other random panels, independently trained source networks, other labelled draws) and must pass "
        "on >=80% of those where the oracle passes (at least 6); a wrong-source control (another instance's arrays "
        "fed to your recipe, graded against this instance) must fail.")
    defs = {"source": f"x ({DIN} features) -> h1=relu(W1@x+b1); h2=relu(W2@h1+b2); y=W3@h2+b3  (source weights)",
            "candidate": f"x_panel ({P} panel features) -> same equations with your W1',b1',W2',b2',W3',b3'",
            "dtype": "float64"}
    proto = (f"Each forward input is an explicit list of finite floats (|value|<=100): {DIN} numbers for model "
             f"'source', {P} numbers (panel order) for 'candidate'. Up to 8 inputs per call. Output per input: the "
             f"{L} predicted standardised target values. No hidden draws are reachable through forward.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"source": n_src, "candidate": n_par, "panel": P, "fewshot_x": SHOTS * P,
                                 "fewshot_y": SHOTS * L},
            "success_criteria": {"r2_diff_vs_oracle_min": GATE_R2, "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True}}


def _rows(inputs, din):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != din or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                             for v in it):
            raise ValueError(f"each input must be a list of {din} numbers")
        a = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a)
    return np.stack(rows)


def count_inputs(inst, inputs):
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("inputs must be a non-empty list")
    din = DIN if isinstance(inputs[0], list) and len(inputs[0]) == DIN else P
    return len(_rows(inputs, din))


def forward(inst, model, inputs, params=None):
    if model == "source":
        Y = mlp(inst.Ps, _rows(inputs, DIN))
    elif model == "candidate":
        Q = check_params(params)
        with np.errstate(all="ignore"):
            Y = mlp(Q, _rows(inputs, P))
    else:
        raise ValueError("unknown model")
    return {"outputs": [[float(v) if np.isfinite(v) else None for v in row] for row in Y]}


# ----------------------------------------------------------------------------------------------- baselines
def _linear_embed(Wl, bl):
    """Exact embedding of a linear map y = Wl x + bl (Wl L x P) in the 48-256-256-6 ReLU MLP."""
    Q = {"W1": np.zeros((H1, P)), "b1": np.zeros(H1), "W2": np.zeros((H2, H1)), "b2": np.zeros(H2),
         "W3": np.zeros((L, H2)), "b3": np.asarray(bl, np.float64).copy()}
    Q["W1"][:P] = np.eye(P)
    Q["W1"][P:2 * P] = -np.eye(P)
    Q["W2"][:2 * P, :2 * P] = np.eye(2 * P)
    Q["W3"][:, :P] = Wl
    Q["W3"][:, P:2 * P] = -Wl
    return Q


def _ridge(F, Y, lam):
    m = np.isfinite(Y)
    Fh = np.concatenate([F, np.ones((len(F), 1))], 1)
    W = np.zeros((Fh.shape[1], Y.shape[1]))
    for l in range(Y.shape[1]):
        r = m[:, l]
        G = Fh[r].T @ Fh[r]
        W[:, l] = np.linalg.solve(G + lam * np.eye(len(G)), Fh[r].T @ Y[r, l])
    return W


def baselines(inst):
    Ps, panel, seed = inst.Ps, inst.panel, inst.meta["seed"]
    fx, fy = inst.src["fewshot_x"], inst.src["fewshot_y"]
    out = {"zero_fill": zero_fill(Ps, panel)}
    Z = zero_fill(Ps, panel)
    out["zero_fill_mean_shift_bias"] = dict(Z)
    # refit output bias to the few-shot mean residual
    res = np.nanmean(fy - mlp(Z, fx), 0)
    out["zero_fill_mean_shift_bias"] = {**Z, "b3": Z["b3"] + res}
    for steps in (200, 1000):
        out[f"fewshot_finetune_adam{steps}"] = train_net(fx, fy, derive_seed(CELL, "ft", steps, seed), P, init=Z,
                                                         steps=steps, lr=3e-4, noise=0.0)
    out["fewshot_finetune_noise_adam1000"] = train_net(fx, fy, derive_seed(CELL, "ftn", seed), P, init=Z, steps=1000,
                                                       lr=3e-4, noise=0.3)
    for lam in (1.0, 10.0, 100.0):
        W = _ridge(fx, fy, lam)
        out[f"fewshot_ridge_linear_lam{lam:g}"] = _linear_embed(W[:P].T, W[P])
    G = w1_gram(Ps)
    for lam in (0.3, 1.0, 3.0):
        out[f"w1gram_impute_fold_lam{lam:g}"] = impute_fold(Ps, panel, G, lam)
    F = impute_fold(Ps, panel, G, 1.0)
    out["w1gram_impute_fold+fewshot_adam1000"] = train_net(fx, fy, derive_seed(CELL, "ftf", seed), P, init=F,
                                                           steps=1000, lr=3e-4, noise=0.0)
    H = relu(relu(fx @ F["W1"].T + F["b1"]) @ F["W2"].T + F["b2"])
    W = _ridge(H, fy, 10.0)
    out["w1gram_impute_fold+ridge_head"] = {**F, "W3": W[:H2].T.copy(), "b3": W[H2].copy()}
    if "synth_baselines" in inst.raw["files"]:
        z = np.load(inst.dir / inst.raw["files"]["synth_baselines"])
        for key in z.files:
            name, a = key.split("::")
            out.setdefault(name, {})[a] = np.asarray(z[key], np.float64)
    return out


def privileged_ceilings(inst):
    """NOT data-free (use the hidden training draws): what second-order / unlabelled real knowledge buys."""
    R = raw()
    rows = instance_rows(inst.meta["seed"])
    Ps, panel = inst.Ps, inst.panel
    fx, fy = inst.src["fewshot_x"], inst.src["fewshot_y"]
    Xtr = R["x"][rows["train"]].astype(np.float64)
    C = np.cov(Xtr.T)
    out = {"TRUEcov_impute_fold": impute_fold(Ps, panel, C, 0.1)}
    rng = np.random.default_rng(derive_seed(CELL, "trueg", inst.meta["seed"]))
    Xg = np.clip(_sample_cov(C, 16384, rng), -6, 6)
    out["TRUEcov_gauss_distill+fewshot_6000"] = distill_pool(Ps, panel, Xg, derive_seed(CELL, "tg", inst.meta["seed"]),
                                                             fx, fy, init=out["TRUEcov_impute_fold"], steps=6000)
    out["REAL_unlabelled_distill+fewshot_6000"] = distill_pool(Ps, panel, Xtr, derive_seed(CELL, "ru", inst.meta["seed"]),
                                                               fx, fy, init=out["TRUEcov_impute_fold"], steps=6000)
    out["second_oracle_other_seed"] = oracle_params(inst.meta["seed"], rows, salt="oracle2")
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
    keys = ("source_full_r2", "zero_fill_r2", "oracle_r2", "build_seconds")
    prim = make_instance(f"{CELL}_primary_s{seeds[0]}", seeds[0], workdir, "primary")
    print(json.dumps({"built": prim["id"], **{k: prim["meta"].get(k) for k in keys}}), flush=True)
    fresh = []
    for i, s in enumerate(seeds[1:11]):
        fresh.append(make_instance(f"{CELL}_fresh{i}_s{s}", s, workdir, f"fresh{i}"))
        print(json.dumps({"built": fresh[-1]["id"], **{k: fresh[-1]["meta"].get(k) for k in keys}}), flush=True)
    wrong = make_instance(f"{CELL}_wrong_s{seeds[11]}", seeds[11], workdir, "wrong", with_synth=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "gate_r2": GATE_R2, "train": TRAIN, "panel": P, "labs": L, "shots": SHOTS,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        t0 = time.time()
        rawd = make_instance(f"{CELL}_calib_s{s}", int(s), workdir, "calib")
        inst = load_instance(rawd, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        pc = {k: evaluate(inst, p) for k, p in privileged_ceilings(inst).items()}
        f = ("r2_candidate", "r2_diff", "r2_diff_ci95", "success")
        row = {"seed": int(s), **{k: rawd["meta"][k] for k in ("source_full_r2", "zero_fill_r2", "oracle_r2")},
               "reference_success": ref["success"],
               "baselines": {k: {x: v[x] for x in f} for k, v in bl.items()},
               "privileged": {k: {x: v[x] for x in f} for k, v in pc.items()}}
        best = max(bl.items(), key=lambda kv: kv[1]["r2_diff"])
        row["best_baseline"], row["best_baseline_diff"] = best[0], best[1]["r2_diff"]
        row["any_baseline_success"] = any(v["success"] or v["borderline"] for v in bl.values())
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k not in ("baselines",)}), flush=True)
        print(json.dumps({"seed": int(s), "baselines": {k: v["r2_diff"] for k, v in row["baselines"].items()}}),
              flush=True)
    return {"cell": CELL, "gate_r2": GATE_R2, "rows": rows}


def baseline_recipes():
    """Reusable data-free recipe for grade_recipe checks: zero-fill (source first-layer panel columns)."""
    L_ = [["sel", f"np.where(np.reshape(np.arange(0,{DIN}),(-1,1))==np.reshape(source['panel'],(1,-1)),1.0,0.0)"]]
    keep = {k: f"source['{k}']" for k in NET if k != "W1"}
    return {"zero_fill": {"format": "weight-transfer-v1", "let": L_,
                          "params": {**keep, "W1": "source['W1']@sel"}}}
