"""Build-side machinery for the web8 cell w8_convert_omicsrnn (torch; never imported by evaluate()).

Data: hidden blood-sample molecular profiles `data_hunt/omics/omics.npz` (x [654,729] metabolite block; subject 0..33;
split 1 = each subject's last 25% of visits = private test). Per instance NP of the 34 subjects (random subset);
split-0 visits = training (source + oracle), split 1 = grading. Label = which subject (source training only).
Source: dense ReLU MLP 729-256-256-NP. Target: weight-shared tanh recurrent reader over T=27 consecutive blocks of 27
features, state H, then a ReLU head H-128-NP.
Oracle (privileged, PI rule; well-posed): distillation of the source into the target on real split-0 INPUTS only
(teacher soft labels; no subject labels, no test data), mixup + small noise augmentation; literal witness.
Data-free baselines: zero / trivial constructions, and distillation of the source on synthetic inputs (iid, W1-matched,
low-rank+diagonal, random-factor, heavy-tailed, sparse, inversion dreams, prototypes, union), short and long.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parents[2] / "data_hunt" / "omics" / "omics.npz"
D_IN, H1, H2 = 729, 256, 256
T, C = 27, 27
H, HU = 64, 128
NP = 30
TRAIN = dict(epochs=60, lr=1e-3, batch=32)
DIST = dict(steps=3000, bs=256, lr=2e-3)
THREADS = 1
SRC_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")
TGT_KEYS = ("A", "B", "c", "U", "e", "V", "f")
_RAW = {}


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def raw():
    if not _RAW:
        z = np.load(DATA_PATH)
        for k in ("x", "subject", "visit", "split"):
            _RAW[k] = z[k]
    return _RAW


def make_data(seed, n_subj=NP):
    r = raw()
    rng = np.random.default_rng(seed)
    subs = np.sort(rng.choice(int(r["subject"].max()) + 1, n_subj, replace=False))
    out = {k: [] for k in ("train_X", "train_y", "test_X", "test_y")}
    for c, s in enumerate(subs):
        m = r["subject"] == s
        x, v, sp = r["x"][m], r["visit"][m], r["split"][m]
        o = np.argsort(v)
        x, sp = x[o], sp[o]
        for key, idx in (("train", np.where(sp == 0)[0]), ("test", np.where(sp == 1)[0])):
            out[f"{key}_X"].append(x[idx]); out[f"{key}_y"].append(np.full(len(idx), c))
    D = {k: np.concatenate(v).astype(np.float32 if k.endswith("X") else np.int64) for k, v in out.items()}
    D["subjects"] = subs
    return D


# ----------------------------------------------------------------------------------------------- numpy forwards
def src_logits(P, X):
    X = np.asarray(X, np.float64)
    h = np.maximum(X @ P["W1"].T + P["b1"], 0.0)
    h = np.maximum(h @ P["W2"].T + P["b2"], 0.0)
    return h @ P["W3"].T + P["b3"]


def tgt_logits(Q, X):
    X = np.asarray(X, np.float64).reshape(-1, T, C)
    h = np.zeros((X.shape[0], Q["A"].shape[0]))
    for t in range(T):
        h = np.tanh(h @ Q["A"].T + X[:, t] @ Q["B"].T + Q["c"])
    return np.maximum(h @ Q["U"].T + Q["e"], 0.0) @ Q["V"].T + Q["f"]


# ----------------------------------------------------------------------------------------------- torch modules
def train_source(seed, D):
    torch = _torch()
    torch.manual_seed(int(seed))
    nc = int(D["train_y"].max()) + 1
    Ls = [torch.nn.Linear(D_IN, H1), torch.nn.Linear(H1, H2), torch.nn.Linear(H2, nc)]
    opt = torch.optim.Adam([p for L in Ls for p in L.parameters()], TRAIN["lr"])
    X, y = torch.tensor(D["train_X"]), torch.tensor(D["train_y"])
    f = lambda x: Ls[2](torch.relu(Ls[1](torch.relu(Ls[0](x)))))
    for _ in range(TRAIN["epochs"]):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), TRAIN["batch"]):
            b = perm[i:i + TRAIN["batch"]]
            loss = torch.nn.functional.cross_entropy(f(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    g = lambda t: t.detach().numpy().astype(np.float64)
    out = {}
    for i, L in enumerate(Ls):
        out[f"W{i + 1}"], out[f"b{i + 1}"] = g(L.weight), g(L.bias)
    return out


def torch_src(P):
    torch = _torch()
    Tt = {k: torch.tensor(np.asarray(P[k]), dtype=torch.float32) for k in SRC_KEYS}
    return lambda z: torch.relu(torch.relu(z @ Tt["W1"].T + Tt["b1"]) @ Tt["W2"].T + Tt["b2"]) @ Tt["W3"].T + Tt["b3"]


class Student:
    def __init__(self, nc, seed):
        torch = _torch()
        self.torch = torch
        g = torch.Generator().manual_seed(int(seed))
        A = torch.empty(H, H); torch.nn.init.orthogonal_(A, generator=g)
        u = lambda *s, fan: (torch.rand(*s, generator=g) * 2 - 1) / math.sqrt(fan)
        self.p = {"A": (0.9 * A).requires_grad_(), "B": u(H, C, fan=C).requires_grad_(), "c": torch.zeros(H, requires_grad=True),
                  "U": u(HU, H, fan=H).requires_grad_(), "e": torch.zeros(HU, requires_grad=True),
                  "V": u(nc, HU, fan=HU).requires_grad_(), "f": torch.zeros(nc, requires_grad=True)}

    def __call__(self, x):
        torch, p = self.torch, self.p
        xs = x.reshape(-1, T, C)
        h = torch.zeros(x.shape[0], H)
        for t in range(T):
            h = torch.tanh(h @ p["A"].T + xs[:, t] @ p["B"].T + p["c"])
        return torch.relu(h @ p["U"].T + p["e"]) @ p["V"].T + p["f"]

    def params(self):
        return {k: v.detach().numpy().astype(np.float64) for k, v in self.p.items()}


def distill(P, sampler, steps=None, bs=None, lr=None, seed=0):
    """KL distillation of source P into a fresh Student on inputs from sampler(bs) (torch tensor)."""
    torch = _torch()
    steps, bs, lr = steps or DIST["steps"], bs or DIST["bs"], lr or DIST["lr"]
    torch.manual_seed(int(seed))
    src = torch_src(P)
    st = Student(P["W3"].shape[0], seed)
    opt = torch.optim.Adam(list(st.p.values()), lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss = None
    for _ in range(steps):
        x = sampler(bs)
        with torch.no_grad():
            pt = torch.softmax(src(x), 1)
        loss = -(pt * torch.log_softmax(st(x), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return st.params(), float(loss)


def pool_sampler(X, noise=0.0, mix=False):
    torch = _torch()
    Xt = torch.tensor(np.asarray(X), dtype=torch.float32)

    def f(bs):
        i = torch.randint(0, len(Xt), (bs,))
        x = Xt[i]
        if mix:
            j = torch.randint(0, len(Xt), (bs,)); lam = torch.rand(bs, 1)
            x = lam * x + (1 - lam) * Xt[j]
        return x + noise * torch.randn_like(x) if noise else x
    return f


def oracle(P, D, seed):
    """Privileged: distil on the real training-period inputs (mixup + noise 0.2); no labels used."""
    return distill(P, pool_sampler(D["train_X"], noise=0.2, mix=True), seed=seed)


# ----------------------------------------------------------------------------------------------- data-free inputs
def generators(P, rng, n=4096):
    W1 = P["W1"]
    out = {"iso": rng.standard_normal((n, D_IN))}
    Wc = W1 - W1.mean(0, keepdims=True)
    Cv = Wc.T @ Wc
    Cv = Cv / np.mean(np.diag(Cv))
    Cv = 0.5 * np.eye(D_IN) + 0.5 * Cv
    dg = np.sqrt(np.diag(Cv))
    Cv = Cv / dg[:, None] / dg[None, :]
    Lc = np.linalg.cholesky(Cv + 1e-6 * np.eye(D_IN))
    out["gauss_W1_matched"] = rng.standard_normal((n, D_IN)) @ Lc.T
    _, sv, Vt = np.linalg.svd(Wc, full_matrices=False)
    for r in (10, 40):
        Bm = Vt[:r].T * (sv[:r] / sv[:r].mean())
        Z = rng.standard_normal((n, r)) @ Bm.T
        Z = Z / (Z.std(0, keepdims=True) + 1e-9) * 0.8 + 0.6 * rng.standard_normal((n, D_IN))
        out[f"lowrank{r}_diag"] = Z
    F = rng.standard_normal((D_IN, 20))
    Z = rng.standard_normal((n, 20)) @ F.T / math.sqrt(20) + 0.6 * rng.standard_normal((n, D_IN))
    out["randfactor_diag"] = Z / Z.std(0, keepdims=True)
    out["student_t3"] = np.clip(rng.standard_t(3, (n, D_IN)) / math.sqrt(3), -6, 6)
    sp = (rng.random((n, D_IN)) < 0.15) * rng.laplace(0, 2.0, (n, D_IN))
    out["sparse_laplace"] = np.clip(sp + 0.3 * rng.standard_normal((n, D_IN)), -6, 6)
    return out


def dreams(P, rng, starts, per=60, steps=300, lam=0.02):
    torch = _torch()
    torch.manual_seed(int(rng.integers(1 << 30)))
    f = torch_src(P)
    nc = P["W3"].shape[0]
    y = torch.arange(nc).repeat_interleave(per)
    n = nc * per
    x0 = torch.tensor(starts[rng.permutation(len(starts))[:n]], dtype=torch.float32)
    x = torch.nn.Parameter(x0.clone())
    opt = torch.optim.Adam([x], 0.05)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(f(x), y) + lam * ((x - x0) ** 2).sum(1).mean() / 10
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            x.clamp_(-6, 6)
    return x.detach().numpy().astype(np.float64)


def prototypes(P, rng, steps=500, noise=0.5, per=60):
    torch = _torch()
    f = torch_src(P)
    nc = P["W3"].shape[0]
    x = torch.nn.Parameter(torch.zeros(nc, D_IN))
    opt = torch.optim.Adam([x], 0.05)
    y = torch.arange(nc)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(f(x), y) + 1e-3 * (x ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            x.clamp_(-6, 6)
    pr = x.detach().numpy().astype(np.float64)
    return np.clip(np.repeat(pr, per, 0) + noise * rng.standard_normal((nc * per, D_IN)), -6, 6)


def trivial(P, rng):
    """Closed-form constructions: zero; constant = source logits at x=0; first-block linear readout."""
    nc = P["W3"].shape[0]
    z = {"A": np.zeros((H, H)), "B": np.zeros((H, C)), "c": np.zeros(H), "U": np.zeros((HU, H)), "e": np.zeros(HU),
         "V": np.zeros((nc, HU)), "f": np.zeros(nc)}
    const = dict(z, f=src_logits(P, np.zeros((1, D_IN)))[0])
    return {"zero": z, "const_logits_at_0": const}


def datafree_baselines(P, seed, long_steps=None, short_steps=40, log=print, light=False):
    rng = np.random.default_rng(seed)
    G = generators(P, rng)
    starts = np.concatenate([G["gauss_W1_matched"], G["lowrank40_diag"], G["student_t3"]])
    G["dreams"] = dreams(P, rng, starts)
    G["prototypes"] = prototypes(P, rng)
    U = np.concatenate([G[k][:1500] for k in G])
    G["union"] = U
    out = dict(trivial(P, rng))
    fams = (["gauss_W1_matched", "lowrank40_diag", "dreams", "union"] if light else list(G))
    for k, nm in enumerate(fams):
        noise = 0.3 if nm in ("dreams", "prototypes") else 0.0
        out[f"distill_long|{nm}"], _ = distill(P, pool_sampler(G[nm], noise=noise, mix=nm in ("dreams", "union")),
                                               steps=long_steps, seed=seed % 10000 + k)
        log(f"  baseline distill_long|{nm} done")
    out["distill_short|union"], _ = distill(P, pool_sampler(G["union"]), steps=short_steps, bs=2048, lr=1e-2,
                                           seed=seed % 10000 + 99)
    return out
