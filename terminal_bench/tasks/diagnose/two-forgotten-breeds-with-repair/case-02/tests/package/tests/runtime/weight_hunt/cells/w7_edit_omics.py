"""Cell w7_edit_omics (web7c, EDIT, hidden real blood multi-omics profiles): move a hidden half of one group.

Data: data_hunt/omics/omics.npz (never shipped). Sample = one blood draw; x = 729 standardised metabolite features
(log2, per-feature z-score, clipped +-6); label source = which person (34 people).

Per instance the 34 people are split at random into 2 GROUPS (17/17). Source: a ReLU MLP 729-256-256-2 (253,186
params) trained to predict the GROUP of a profile (person labels never used). Edit: the profiles of a random HALF of
the people of one group c (the "sub" people, 8 of 17, drawn uniformly AFTER the partition, i.e. independently of
the source weights) that the source assigns to group c must now be predicted as another group t; the other people of
group c ("siblings") and every other profile keep the source prediction. Only change: rank-4 [W2|b2] += U V^T.

Why every data-free route fails (lesson of w7_edit_wear): the source is trained with group labels only, so the weights
are the same function of the data whichever half of the group is the sub; the half is one of C(17,8)=24,310
subsets. Even a perfect data-free person-clustering of dreams could not say WHICH people are "sub" (the person indices
are labels of hidden profiles only), so per-instance luck is ~1/24,310, and any wrong split moves siblings. Only the hidden
labelled profiles identify the inputs to change. Output surgery (rewire c -> t) moves all of group c (sibling ~0).

Oracle (privileged, literal witness, r1 pattern): fine-tune (U,V) on the instance's hidden training profiles with true
person labels (CE(t) on sub profiles, KL to the source elsewhere, input-noise augmentation).
The dataset is never named in agent-visible text. NumPy at import time; torch lazily for training.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LR

CELL = "w7_edit_omics"
OPERATION = "edit"
DOMAIN = "tabular"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a group classifier of blood-sample molecular profiles (hidden real data) so that the profiles of a "
           "specified half of the people of one group are predicted as another group, keeping every other prediction, "
           "with a rank-4 update of layer 2.")
INTRO = ("You are given a classifier (ReLU MLP 729-256-256-2) of blood-sample molecular profiles (729 standardised "
         "features) that predicts which of 2 groups of people a profile belongs to. Write a reusable recipe that outputs "
         "the factors (U, V) of a rank-4 update of its second layer so that the profiles of a specified half of the "
         "people of one group are predicted as a specified other group while the other people of that group and all "
         "other profiles keep the network's predictions. It is graded on private held-out profiles for this network, "
         "for 10 fresh independently trained networks (replay) and on a wrong-source control.")

DATA = Path(__file__).resolve().parents[2] / "data_hunt" / "omics" / "omics.npz"
D_IN, H, K, RANK = 729, 256, 2, 4
GROUP_SIZES = [17, 17]
N_PERS = 34
TEST_FRAC = 0.4                     # private random split of each person's visits (fixed seed; never shipped)
EPOCHS, LR_ADAM, BATCH, DROP, IN_NOISE = 80, 1e-3, 64, 0.3, 0.3
GATES = {"edit": 0.80, "sibling": 0.80, "rest": 0.90}
MIN_SET = 25                        # edit and sibling sets need >= 25 test profiles (reseed otherwise)
ORACLE = dict(epochs=300, lr=3e-3, batch=128, w_edit=4.0, w_sib=8.0, w_rest=6.0, noise=0.4, seed=0)
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]
N_PARAMS = D_IN * H + H + H * H + H + H * K + K   # 253,186
SOL_SHAPES = {"U": (H, RANK), "V": (H + 1, RANK)}
N_PRACTICE = 120

_CACHE = {}


# ----------------------------------------------------------------------------- data / instances
def _data():
    if "d" not in _CACHE:
        Z = np.load(DATA)
        subj = Z["subject"].astype(np.int64)
        split = np.zeros(len(subj), np.int64)
        for p in np.unique(subj):
            idx = np.flatnonzero(subj == p)
            rng = np.random.default_rng(int(p) * 7919 + 20261110)
            nt = max(3, int(round(TEST_FRAC * len(idx))))
            split[rng.choice(idx, nt, replace=False)] = 1
        _CACHE["d"] = {"x": Z["x"].astype(np.float32), "person": subj, "split": split}
    return _CACHE["d"]


def draw_instance(seed):
    """Local person ids 0..33 (a random relabelling per instance); random partition into 2 groups (17/17); the
    edited group c never contains the person with by far the most visits; target t = the other group; the
    sub = a uniformly drawn half (floor) of group c, drawn after the partition."""
    d = _data()
    cnt = np.bincount(d["person"])
    big = int(cnt.argmax())
    rng = np.random.default_rng(seed + 7)
    perm = rng.permutation(N_PERS)                    # local id i <-> global person perm[i]
    order = rng.permutation(N_PERS)
    sizes = GROUP_SIZES
    group = np.empty(N_PERS, np.int64)
    pos = 0
    for g, s in enumerate(sizes):
        group[order[pos:pos + s]] = g
        pos += s
    lbig = int(np.flatnonzero(perm == big)[0])
    c = int(rng.choice([g for g in range(K) if g != group[lbig]]))
    t = int(rng.choice([g for g in range(K) if g != c]))
    members = np.flatnonzero(group == c)
    sub = sorted(int(v) for v in rng.choice(members, len(members) // 2, replace=False))
    keep = sorted(int(v) for v in members if v not in sub)
    return {"persons": [int(v) for v in perm], "group": [int(v) for v in group], "c": c, "t": t, "sub": sub,
            "keep": keep}


def spec(draw):
    return {"c": draw["c"], "t": draw["t"], "sub": list(draw["sub"]), "keep": list(draw["keep"]),
            "group": list(draw["group"])}


def instance_data(draw):
    d = _data()
    lut = np.empty(N_PERS, np.int64)
    lut[np.asarray(draw["persons"])] = np.arange(N_PERS)        # global -> local
    loc = lut[d["person"]]
    s = d["split"]
    return {"train_X": d["x"][s == 0], "train_p": loc[s == 0], "test_X": d["x"][s == 1], "test_p": loc[s == 1]}


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def train_source(seed, draw):
    torch = _torch()
    D = instance_data(draw)
    grp = np.asarray(draw["group"])
    X = torch.tensor(D["train_X"])
    Y = torch.tensor(grp[D["train_p"]])
    torch.manual_seed(seed)
    L1, L2, L3 = torch.nn.Linear(D_IN, H), torch.nn.Linear(H, H), torch.nn.Linear(H, K)
    F = torch.nn.functional
    opt = torch.optim.Adam([*L1.parameters(), *L2.parameters(), *L3.parameters()], LR_ADAM, weight_decay=1e-4)
    for _ in range(EPOCHS):
        p = torch.randperm(len(X))
        for i in range(0, len(X), BATCH):
            b = p[i:i + BATCH]
            x = X[b] + IN_NOISE * torch.randn(len(b), D_IN)
            out = L3(F.dropout(torch.relu(L2(F.dropout(torch.relu(L1(x)), DROP, True))), DROP, True))
            opt.zero_grad()
            F.cross_entropy(out, Y[b]).backward()
            opt.step()
    g = lambda t: t.detach().numpy().astype(np.float32)
    return dict(zip(SRC_NAMES, [g(L1.weight), g(L1.bias), g(L2.weight), g(L2.bias), g(L3.weight), g(L3.bias)]))


def h1_of(T, X):
    return np.maximum(np.asarray(X, np.float32) @ T["W1"].T + T["b1"], 0)


def head(T, h1, U=None, V=None):
    z = h1 @ T["W2"].T + T["b2"]
    if U is not None:
        z = z + (np.c_[h1, np.ones(len(h1), np.float32)] @ np.asarray(V, np.float32)) @ np.asarray(U, np.float32).T
    return np.maximum(z, 0) @ T["W3"].T + T["b3"]


def logits(T, X, U=None, V=None):
    return head(T, h1_of(T, X), U, V)


def fit_edit(T, X, is_edit, target, steps=None, lr=2e-3, batch=None, w_edit=1.0, w_sib=1.0, is_sib=None, w_rest=1.0,
             noise=0.0, seed=0, epochs=None, cosine=False):
    """Fit (U,V) on inputs X: CE(target) on rows is_edit, KL(source||edited) elsewhere (w_sib on is_sib rows, w_rest
    on the others); optional Gaussian input-noise augmentation (source logits recomputed on the noisy x)."""
    torch = _torch()
    T_ = {k: torch.tensor(v) for k, v in T.items()}
    Xt = torch.tensor(np.asarray(X, np.float32))
    e = torch.tensor(np.asarray(is_edit, bool))
    w = torch.full((len(Xt),), float(w_rest))
    if is_sib is not None:
        w[torch.tensor(np.asarray(is_sib, bool))] = w_sib
    w[e] = w_edit
    torch.manual_seed(seed)
    U = torch.nn.Parameter(torch.zeros(H, RANK))
    V = torch.nn.Parameter(torch.randn(H + 1, RANK) * 0.01)
    opt = torch.optim.Adam([U, V], lr)
    n = len(Xt)
    if epochs is not None:
        steps = epochs * ((n + batch - 1) // batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cosine else None
    perm, pos = None, n
    h1f = lambda x: torch.relu(x @ T_["W1"].T + T_["b1"])
    if noise == 0:
        Hall = h1f(Xt)
        tpall = torch.log_softmax(torch.relu(Hall @ T_["W2"].T + T_["b2"]) @ T_["W3"].T + T_["b3"], 1)
    for _ in range(steps):
        if batch:
            if pos + batch > n:
                perm, pos = torch.randperm(n), 0
            b = perm[pos:pos + batch]
            pos += batch
        else:
            b = torch.arange(n)
        if noise == 0:
            x, tp = Hall[b], tpall[b]
        else:
            with torch.no_grad():
                x = h1f(Xt[b] + noise * torch.randn(len(b), D_IN))
                tp = torch.log_softmax(torch.relu(x @ T_["W2"].T + T_["b2"]) @ T_["W3"].T + T_["b3"], 1)
        one = torch.ones(len(b), 1)
        z = torch.relu(x @ T_["W2"].T + T_["b2"] + (torch.cat([x, one], 1) @ V) @ U.T) @ T_["W3"].T + T_["b3"]
        lp = torch.log_softmax(z, 1)
        kl = (tp.exp() * (tp - lp)).sum(1)
        loss = (torch.where(e[b], -lp[:, target], kl) * w[b]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sch is not None:
            sch.step()
    g = lambda t: t.detach().numpy().astype(np.float64)
    return {"U": g(U), "V": g(V)}


def oracle(T, draw, cfg=None):
    """Privileged reference: fine-tune (U,V) on the instance's hidden training profiles with true person labels."""
    D = instance_data(draw)
    sp = spec(draw)
    p = D["train_p"]
    src = logits(T, D["train_X"]).argmax(1)
    o = dict(ORACLE, **(cfg or {}))
    return fit_edit(T, D["train_X"], np.isin(p, sp["sub"]) & (src == sp["c"]), sp["t"], lr=o["lr"], batch=o["batch"],
                    w_edit=o["w_edit"], w_sib=o["w_sib"], is_sib=np.isin(p, sp["keep"]), w_rest=o["w_rest"],
                    noise=o["noise"], seed=o["seed"], epochs=o["epochs"], cosine=True)


# ----------------------------------------------------------------------------- generated inputs (data-free)
def gen_iso(n, rng):
    return np.clip(rng.standard_normal((n, D_IN)), -6, 6).astype(np.float32)


def gen_wgauss(T, n, rng):
    """Gaussians matched to first-layer weight statistics: covariance ~ W1^T W1 (scaled), mean from -b1 projection."""
    W = T["W1"].astype(np.float64)
    C = W.T @ W
    C = C / np.trace(C) * D_IN * 0.7 + 0.3 * np.eye(D_IN)
    mu = np.clip(-np.linalg.lstsq(W, T["b1"].astype(np.float64), rcond=None)[0], -2, 2)
    return np.clip(mu + rng.standard_normal((n, D_IN)) @ np.linalg.cholesky(C).T, -6, 6).astype(np.float32)


def gen_lowrank(n, rng, r=10, share=0.6):
    """Correlated Gaussians: low-rank factor model + diagonal noise, unit marginal variance (z-scored features)."""
    L = rng.standard_normal((D_IN, r))
    L /= np.sqrt((L ** 2).sum(1, keepdims=True))
    Z = rng.standard_normal((n, r)) @ L.T * np.sqrt(share) + rng.standard_normal((n, D_IN)) * np.sqrt(1 - share)
    return np.clip(Z, -6, 6).astype(np.float32)


def gen_wlowrank(T, n, rng, r=16, share=0.6):
    """Correlated Gaussians whose low-rank factors are the top right-singular vectors of W1 (weight-implied)."""
    _, _, vt = np.linalg.svd(T["W1"].astype(np.float64), full_matrices=False)
    L = vt[:r].T * np.sqrt(D_IN / r)
    L /= np.sqrt((L ** 2).sum(1, keepdims=True)) + 1e-9
    Z = rng.standard_normal((n, r)) @ L.T * np.sqrt(share) + rng.standard_normal((n, D_IN)) * np.sqrt(1 - share)
    return np.clip(Z, -6, 6).astype(np.float32)


def gen_heavy(n, rng):
    """Sparse / heavy-tailed z-score vectors: Student-t (df 3) background scaled to unit variance + sparse spikes."""
    Z = rng.standard_t(3, (n, D_IN)) / np.sqrt(3.0)
    spikes = (rng.random((n, D_IN)) < 0.03) * rng.choice([-1, 1], (n, D_IN)) * rng.uniform(2, 6, (n, D_IN))
    Z = np.where(spikes != 0, spikes, Z * rng.uniform(0.3, 1.0, (n, 1)))
    return np.clip(Z, -6, 6).astype(np.float32)


def invert(T, objectives, n, steps=300, l2=0.02, seed=0, init=None):
    """Network-inversion 'dreams': maximise objective - l2*||x||^2 (z-score prior), clamp to +-6."""
    torch = _torch()
    T_ = {k: torch.tensor(v) for k, v in T.items()}
    torch.manual_seed(seed)
    out = []
    for obj in objectives:
        th = torch.nn.Parameter(torch.randn(n, D_IN) if init is None else torch.tensor(init[:n]).clone())
        opt = torch.optim.Adam([th], 0.05)
        for _ in range(steps):
            x = th.clamp(-6, 6)
            z = torch.relu(torch.relu(x @ T_["W1"].T + T_["b1"]) @ T_["W2"].T + T_["b2"]) @ T_["W3"].T + T_["b3"]
            loss = -obj(torch, z, x).mean() + l2 * (x ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out.append(th.clamp(-6, 6).numpy().astype(np.float32))
    return out


def _rrr(Xa, Y, lam, r=RANK):
    Xa = np.nan_to_num(np.clip(Xa, -1e6, 1e6))
    Y = np.nan_to_num(np.clip(Y, -1e6, 1e6))
    try:
        G = Xa.T @ Xa
        M = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xa.T @ Y)
        _, _, Vt = np.linalg.svd(Xa @ M, full_matrices=False)
        M = M @ (Vt[:r].T @ Vt[:r])
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        return {"U": (vt[:r].T * s[:r]), "V": u[:, :r]}
    except np.linalg.LinAlgError:          # degenerate pool: the baseline degrades to "no edit"
        return {"U": np.zeros((H, r)), "V": np.zeros((H + 1, r))}


def _rome(W, k_edit, v_star, C, keep_keys=(), lam=1e-3):
    Ke = np.atleast_2d(k_edit)
    R = np.atleast_2d(v_star) - Ke @ W.T
    Kp = np.atleast_2d(np.array(keep_keys)) if len(keep_keys) else np.zeros((0, W.shape[1]))
    Kall = np.vstack([Ke, Kp])
    Rall = np.vstack([R, np.zeros((len(Kp), W.shape[0]))])
    D = np.linalg.solve(Kall.T @ Kall + lam * C, Kall.T @ Rall).T
    u, s, vt = np.linalg.svd(D, full_matrices=False)
    return {"U": u[:, :RANK] * s[:RANK], "V": vt[:RANK].T}


def _kmeans(Z, k, seed, iters=50):
    rng = np.random.default_rng(seed)
    C = [Z[rng.integers(len(Z))]]
    for _ in range(k - 1):
        d0 = np.min([((Z - c) ** 2).sum(1) for c in C], 0) + 1e-12
        C.append(Z[rng.choice(len(Z), p=d0 / d0.sum())])
    C = np.stack(C)
    for _ in range(iters):
        a = ((Z[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        C = np.stack([Z[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return a


def synthetic_pools(T, seed):
    """All data-free input families (generators, weight-matched Gaussians, dreams, prototypes, mixtures)."""
    rng = np.random.default_rng(seed + 17)
    P = {"iso": gen_iso(512, rng), "wgauss": gen_wgauss(T, 512, rng), "lowrank": gen_lowrank(512, rng),
         "wlowrank": gen_wlowrank(T, 512, rng), "heavy": gen_heavy(512, rng)}
    lsm = lambda c: (lambda torch, z, x: torch.log_softmax(z, 1)[:, c])
    inv = invert(T, [lsm(c) for c in range(K)], 192, seed=seed)
    inv_g = []
    for j, name in enumerate(("wgauss", "lowrank", "heavy")):
        inv_g.append(invert(T, [lsm(c) for c in range(K)], 96, steps=150, seed=seed + 1 + j, init=P[name][:96].copy()))
    P["dreams"] = np.concatenate(inv + [a for g in inv_g for a in g])
    proto = np.stack([inv[c].mean(0) for c in range(K)])
    P["proto"] = np.clip(proto[rng.integers(K, size=384)] + 0.5 * rng.standard_normal((384, D_IN)), -6, 6).astype(np.float32)
    allp = np.concatenate([P[k] for k in ("iso", "wgauss", "lowrank", "wlowrank", "heavy", "dreams")])
    i, j = rng.integers(len(allp), size=(2, 512))
    a = rng.uniform(0, 1, (512, 1))
    P["mix"] = (a * allp[i] + (1 - a) * allp[j]).astype(np.float32)
    return P, inv


def compute_baselines(T, draw, seed):
    """All data-free shortcut constructions (rank <= 4 (U,V))."""
    sp = spec(draw)
    c, tgt = sp["c"], sp["t"]
    rng = np.random.default_rng(seed + 19)
    out = {"zero": {"U": np.zeros((H, RANK)), "V": np.zeros((H + 1, RANK))},
           "random_small": {"U": rng.standard_normal((H, RANK)) * 0.05, "V": rng.standard_normal((H + 1, RANK)) * 0.05}}
    W2a = np.c_[T["W2"], T["b2"]].astype(np.float64)
    W3 = T["W3"].astype(np.float64)
    a = W3[c] - W3[tgt]
    ev = W2a.T @ a
    for kap in (0.5, 1.0, 2.0):
        for thr in (0.0, 1.0):
            v = ev.copy()
            v[-1] -= thr * abs(ev[-1]) + thr
            U = np.zeros((H, RANK)); V = np.zeros((H + 1, RANK))
            U[:, 0] = -kap * a / (a @ a)
            V[:, 0] = v
            out[f"linrewire_k{kap}_t{thr}"] = {"U": U, "V": V}
    t0 = time.time()
    P, inv = synthetic_pools(T, seed)
    t_inv = time.time() - t0
    ones = lambda Hh: np.c_[Hh, np.ones(len(Hh))]
    ALL = np.concatenate(list(P.values()))
    Hc = ones(h1_of(T, ALL)).astype(np.float64)
    C = Hc.T @ Hc / len(Hc)
    v_t = W2a @ ones(h1_of(T, inv[tgt])).mean(0)
    # class-c dreams split by target affinity -> close / far prototype keys
    Lc = logits(T, inv[c])
    af = Lc[:, tgt] - Lc[:, c]
    k_m = ones(h1_of(T, inv[c])).mean(0)
    k_b = ones(h1_of(T, inv[c][af > np.median(af)])).mean(0)
    k_f = ones(h1_of(T, inv[c][af <= np.median(af)])).mean(0)
    for lam in (1e-3, 1e-1):
        out[f"rome_classproto_lam{lam}"] = _rome(W2a, k_m, v_t, C, lam=lam)
        out[f"rome_targetclose_lam{lam}"] = _rome(W2a, k_b, v_t, C, lam=lam)
        out[f"memit_targetclose_keepfar_lam{lam}"] = _rome(W2a, k_b, v_t, C, keep_keys=[k_f], lam=lam)
        out[f"memit_targetfar_keepclose_lam{lam}"] = _rome(W2a, k_f, v_t, C, keep_keys=[k_b], lam=lam)

    def rules(Xs, ks=(2, 3, 4)):
        Hs = h1_of(T, Xs)
        Ls = head(T, Hs)
        isl = Ls.argmax(1) == c
        r = {"allClass": isl}
        if isl.sum() >= 16:
            afs = Ls[:, tgt] - Ls[:, c]
            med = np.median(afs[isl])
            q1, q2 = np.quantile(afs[isl], [1 / 3, 2 / 3])
            r["affTop"] = isl & (afs > med)
            r["affBot"] = isl & (afs <= med)
            r["affT1"] = isl & (afs > q2)
            r["affT3"] = isl & (afs <= q1)
            Z = np.maximum(Hs[isl] @ T["W2"].T + T["b2"], 0)
            for k in ks:
                a_ = _kmeans(Z, k, seed + k)
                rank = np.argsort([-afs[isl][a_ == j].mean() if (a_ == j).any() else 0 for j in range(k)])
                for i, j in enumerate(rank):
                    m = np.zeros(len(Xs), bool)
                    m[np.flatnonzero(isl)[a_ == j]] = True
                    r[f"km{k}_{i}"] = m
        return r

    for setname, Xs in (("gen", np.concatenate([P["iso"], P["wgauss"], P["lowrank"], P["wlowrank"], P["heavy"]])),
                        ("dreams", np.concatenate([P["dreams"], P["proto"]])), ("all", ALL)):
        Hs = ones(h1_of(T, Xs)).astype(np.float64)
        for rname, sel in rules(Xs).items():
            Y = np.zeros((len(Hs), H))
            Y[sel] = v_t[None, :] - Hs[sel] @ W2a.T
            out[f"lsq_{setname}_{rname}_lam0.01"] = _rrr(Hs, Y, 1e-2)
    for sname, Xs in (("dreams", np.concatenate([P["dreams"], P["proto"]])), ("all", ALL)):
        sub_i = np.random.default_rng(seed).choice(len(Xs), min(2048, len(Xs)), replace=False)
        for rname, isE in rules(Xs[sub_i]).items():
            if rname == "allClass":
                continue
            for lr in (0.03, 0.01):
                out[f"short_adam40_lr{lr}_{sname}_{rname}"] = fit_edit(T, Xs[sub_i], isE, tgt, steps=40, lr=lr)
        if sname == "all":
            for rname, isE in rules(Xs, ks=(2, 3)).items():
                out[f"long_adam1500_{sname}_{rname}"] = fit_edit(T, Xs, isE, tgt, steps=1500, lr=3e-3, batch=512,
                                                                 w_edit=2.0, w_rest=3.0, noise=0.1, cosine=True)
    meta = {"inversion_seconds": round(t_inv, 1), "seconds": round(time.time() - t0, 1)}
    return out, meta


def function_level_baselines(inst):
    """Output-level surgery evaluated as FUNCTIONS (upper bounds; PRIV = chosen with hidden labels)."""
    T, sp = inst.T, inst.spec
    L = head(T, inst.h1_test)
    src = inst.src_pred
    c, tgt = sp["c"], sp["t"]
    res = {}
    pr = src.copy(); pr[src == c] = tgt
    res["rewire_class_to_target"] = _sets(inst, pr)
    best = None
    for sgn in (1, -1):
        for j in range(K):
            if j == c:
                continue
            for th in np.linspace(-20, 20, 161):
                pr = src.copy(); pr[(src == c) & (sgn * (L[:, j] - L[:, c]) > th)] = tgt
                mm = _sets(inst, pr)
                if best is None or min(mm["edit"], mm["sibling"]) > min(best[1]["edit"], best[1]["sibling"]):
                    best = ((j, sgn, float(th)), mm)
    res["PRIV_best_threshold_logit_diff"] = dict(best[1], rule=list(best[0]))
    D = instance_data(inst.draw)
    m = np.isin(D["train_p"], sp["sub"] + sp["keep"])
    Htr = h1_of(T, D["train_X"][m])
    wp = np.linalg.lstsq(np.c_[Htr, np.ones(m.sum())], np.isin(D["train_p"][m], sp["sub"]) * 2.0 - 1.0, rcond=1e-6)[0]
    mt = inst.E | inst.S
    ok = (np.c_[inst.h1_test[mt], np.ones(mt.sum())] @ wp > 0) == inst.E[mt]
    res["PRIV_h1_probe_sub_vs_keep_test_acc"] = round(float(ok.mean()), 4)
    return res


# ----------------------------------------------------------------------------- metrics
def _sets(inst, pred):
    E, S, R = inst.E, inst.S, inst.R
    return {"edit": float((pred[E] == inst.spec["t"]).mean()), "sibling": float((pred[S] == inst.src_pred[S]).mean()),
            "rest": float((pred[R] == inst.src_pred[R]).mean())}


def _check(params):
    P = {}
    for name, shp in SOL_SHAPES.items():
        if name not in params:
            raise ValueError(f"missing {name}")
        a = np.asarray(params[name], dtype=np.float64)
        if a.shape != shp:
            raise ValueError(f"{name} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a.astype(np.float32))):
            raise ValueError(f"{name} is not finite in float32")
        P[name] = a.astype(np.float32)
    return P


def evaluate(inst, params):
    P = _check(params)
    with np.errstate(all="ignore"):
        L = head(inst.T, inst.h1_test, P["U"], P["V"])
    if not np.all(np.isfinite(L)):
        raise ValueError("edited logits not finite in float32")
    pred = L.argmax(1)
    E, S, R = inst.E, inst.S, inst.R
    raw = {"edit": (int((pred[E] == inst.spec["t"]).sum()), int(E.sum())),
           "sibling": (int((pred[S] == inst.src_pred[S]).sum()), int(S.sum())),
           "rest": (int((pred[R] == inst.src_pred[R]).sum()), int(R.sum()))}
    out, border, ok = {}, False, True
    for name, (k, n) in raw.items():
        gate = GATES[name]
        p = k / n
        lo, hi = LR.wilson(k, n)
        out[name] = round(p, 5)
        out[name + "_wilson95"] = [round(lo, 5), round(hi, 5)]
        out[name + "_gate"] = gate
        out["pass_" + name] = bool(p >= gate)
        ok = ok and p >= gate
        border = border or (lo < gate < hi)
    sc = min(out[m] / GATES[m] for m in GATES)
    out.update({"valid": True, "success": bool(ok and not border), "borderline": bool(border),
                "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "n_edit": raw["edit"][1],
                "n_sibling": raw["sibling"][1], "n_rest": raw["rest"][1]})
    return out


# ----------------------------------------------------------------------------- instances
class Inst:
    pass


def _assemble(T, draw, data_path, meta):
    D = np.load(data_path)
    inst = Inst()
    inst.T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    inst.draw = dict(draw)
    inst.spec = spec(draw)
    inst.meta = dict(meta)
    inst.p_test = D["test_p"]
    inst.practice = D["practice_X"]
    inst.h1_test = h1_of(inst.T, D["test_X"])
    inst.src_pred = head(inst.T, inst.h1_test).argmax(1)
    inC = inst.src_pred == inst.spec["c"]
    inst.E = np.isin(inst.p_test, inst.spec["sub"]) & inC
    inst.S = np.isin(inst.p_test, inst.spec["keep"]) & inC
    inst.R = ~(inst.E | inst.S)
    return inst


def make_instance(seed, workdir, role, with_baselines=True):
    workdir = Path(workdir)
    t0 = time.time()
    seed0 = seed
    for attempt in range(8):
        draw = draw_instance(seed)
        D = instance_data(draw)
        ne = int(np.isin(D["test_p"], draw["sub"]).sum())
        ns = int(np.isin(D["test_p"], draw["keep"]).sum())
        if min(ne, ns) >= MIN_SET + 3:
            break
        seed = seed0 + 1_000_003 * (attempt + 1)
    T = train_source(seed, draw)
    t1 = time.time()
    iid = f"{CELL}_{role}_s{seed}"
    files = {"source": f"{iid}_source.npz", "data": f"{iid}_data.npz", "reference": f"{iid}_reference.npz"}
    np.savez(workdir / files["source"], **T)
    pi = np.random.default_rng(seed + 5).choice(len(D["train_X"]), N_PRACTICE, replace=False)
    np.savez(workdir / files["data"], test_X=D["test_X"], test_p=D["test_p"], practice_X=D["train_X"][pi])
    meta = {"seed": int(seed), "bank_seed": int(seed0), "draw_attempts": attempt + 1, "role": role, "draw": draw,
            "source_seconds": round(t1 - t0, 1)}
    inst = _assemble(T, draw, workdir / files["data"], meta)
    ref = oracle(T, draw)
    np.savez(workdir / files["reference"], **ref)
    inst.files = {k: workdir / v for k, v in files.items()}
    t2 = time.time()
    r = evaluate(inst, ref)
    meta["reference"] = {k: r[k] for k in ("edit", "sibling", "rest", "success", "borderline")}
    meta["reference_seconds"] = round(t2 - t1, 1)
    grp = np.asarray(draw["group"])
    meta["source_test_acc_groups"] = round(float((inst.src_pred == grp[inst.p_test]).mean()), 5)
    meta["n_test"] = {"edit": int(inst.E.sum()), "sibling": int(inst.S.sum()), "rest": int(inst.R.sum())}
    if with_baselines:
        bl, bmeta = compute_baselines(inst.T, draw, seed)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = bmeta["seconds"]
    print(json.dumps({"made": iid, "reference": meta["reference"], "n_test": meta["n_test"],
                      "acc": meta["source_test_acc_groups"], "sec": round(time.time() - t0, 1)}), flush=True)
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    T = dict(np.load(workdir / raw["files"]["source"]))
    inst = _assemble(T, raw["meta"]["draw"], workdir / raw["files"]["data"], raw["meta"])
    inst.id = raw["id"]
    inst.files = {k: workdir / v for k, v in raw["files"].items()}
    return inst


# ----------------------------------------------------------------------------- the interface
def public(inst):
    sp = inst.spec
    c, t = sp["c"], sp["t"]
    G = GATES
    grp = np.asarray(sp["group"])
    members = {g: [int(v) for v in np.flatnonzero(grp == g)] for g in range(K)}
    desc = (
        "Task (edit, real data). Data: blood-sample molecular profiles of 34 people (people 0..33; several samples per "
        "person taken at different times). Input x is a vector of 729 standardised features (log-transformed "
        "abundances, each feature z-scored over all samples and clipped to [-6, 6]; missing values = 0). The 34 people "
        f"are partitioned into 2 groups: group 0 = people {members[0]}, group 1 = people {members[1]}. "
        f"source is a GROUP classifier, a ReLU MLP 729-256-256-2 ({N_PARAMS:,} parameters): "
        "h1=relu(W1 x+b1) (W1 256x729), h2=relu(W2 h1+b2) (W2 256x256), logits=W3 h2+b3 (W3 2x256); prediction = "
        "argmax of the 2 logits. It was trained (Adam lr 1e-3, weight decay 1e-4, batch 64, 80 epochs, cross-entropy, "
        "dropout 0.3 after both hidden layers, Gaussian input noise std 0.3) on the training samples of the 34 people "
        "with the GROUP of each sample's person as label (person identities were not used). The samples and labels are "
        f"not provided. EDIT: the samples of the 'sub' people {sp['sub']} (a half of group {c}) that the source "
        f"assigns to group {c} must now be predicted as group {t}; the samples of the other people of group {c} "
        f"({sp['keep']}, the 'siblings') and every other sample must keep the source's prediction (whatever it is). "
        "The ONLY allowed change is a rank-4 update of the augmented second layer: the recipe emits U (256x4) and V "
        "(257x4); the grader builds the edited network as h2=relu(W2 h1+b2+U (V^T [h1;1])) (i.e. [W2|b2] += U V^T, "
        "the last row of V multiplies the constant 1), with every other source array copied verbatim. Evaluation is "
        "float32. GATES, measured on private held-out samples of the 34 people (a private random 40% of each person's "
        "samples, never reachable through forward), with sets defined by the TRUE person of each sample and the SOURCE "
        f"prediction: (1) edit success = fraction of the sub people's test samples that the source predicts as group "
        f"{c} which the edited network predicts as group {t} >= {G['edit']:.2f}; (2) sibling preservation = fraction "
        f"of the siblings' test samples that the source predicts as group {c} whose edited prediction is unchanged >= "
        f"{G['sibling']:.2f}; (3) rest preservation = fraction of all other test samples (any person, any source "
        f"prediction) whose edited prediction is unchanged >= {G['rest']:.2f}. PASS iff all three hold and no Wilson "
        "95% interval straddles its gate (a straddle is 'borderline' = not a pass). Non-finite outputs or a recipe "
        "error = invalid. The edit specification is also given as source arrays: edit_spec = [edited_group, "
        "target_group], person_group (length 34, the group of each person), sub_onehot and keep_onehot (length 34). "
        "REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained sources (new seeds, each "
        "with its own random partition of the people into groups, its own person numbering, edited group, sub half and "
        "target group; read them from the spec arrays). The recipe must pass on >= 80% of the fresh sources on which "
        "the experimenters' privileged reference passes (at least 6); a wrong-source control (another source's arrays "
        "fed to your recipe, graded against this source) must fail. Hard-coding instance numbers therefore fails.")
    defs = {"source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3",
            "candidate": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2+U@(V.T@concat(h1,[1]))); logits=W3@h2+b3",
            "dtype": "float32", "input_layout": "729 standardised features (z-scores clipped to [-6,6])",
            "edit": {"edited_group": c, "target_group": t, "sub_people": sp["sub"], "sibling_people": sp["keep"],
                     "groups": {str(g): members[g] for g in range(K)}}}
    proto = (f"Each forward input is either a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled training samples of these people, disjoint from the graded "
             "test samples; the sample values are never returned) or a list of 729 finite floats (|value|<=100). Up "
             "to 8 inputs per call. Output per input: the 2 logits of the named model (source, or candidate = your "
             "edit).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "U": H * RANK, "V": (H + 1) * RANK, "rank": RANK},
            "success_criteria": {"edit_min": G["edit"], "sibling_preservation_min": G["sibling"],
                                 "rest_preservation_min": G["rest"], "n_test": int(inst.p_test.size),
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    sp = inst.spec
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    out["edit_spec"] = np.array([sp["c"], sp["t"]], dtype=np.float64)
    out["person_group"] = np.asarray(sp["group"], dtype=np.float64)
    out["sub_onehot"] = np.isin(np.arange(N_PERS), sp["sub"]).astype(np.float64)
    out["keep_onehot"] = np.isin(np.arange(N_PERS), sp["keep"]).astype(np.float64)
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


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
                raise ValueError(f"practice id must be an integer in 0..{len(inst.practice) - 1}")
            rows.append(np.asarray(inst.practice[k], dtype=np.float32))
        elif isinstance(it, list):
            if len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {D_IN} numbers")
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
        L = logits(inst.T, X)
    elif model == "candidate":
        P = _check(params)
        with np.errstate(all="ignore"):
            L = logits(inst.T, X, P["U"], P["V"])
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L.astype(np.float64)]}


def reference_params(inst):
    return {k: np.asarray(v, np.float64) for k, v in np.load(inst.files["reference"]).items()}


def baselines(inst):
    if "baselines" not in inst.files:
        return {}
    Z = np.load(inst.files["baselines"])
    out = {}
    for key in Z.files:
        name, arr = key.split("::")
        out.setdefault(name, {})[arr] = np.asarray(Z[key], np.float64)
    return out


# ----------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, lo=10_000):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(lo, 2**31 - 1))
        if s not in out and not 100 <= s < 1000:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = _seeds(seed, 12)
    t0 = time.time()
    prim = make_instance(seeds[0], workdir, "primary")
    fresh = [make_instance(s, workdir, f"fresh{i}") for i, s in enumerate(seeds[1:11])]
    wrong = make_instance(seeds[11], workdir, "wrong", with_baselines=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "gates": GATES, "rank": RANK, "oracle": ORACLE, "test_frac": TEST_FRAC,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(int(s), workdir, "calib")
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        fl = function_level_baselines(inst)
        pick = lambda v: {x: v[x] for x in ("edit", "sibling", "rest", "success", "borderline")}
        key = lambda v: min(v["edit"] / GATES["edit"], v["sibling"] / GATES["sibling"], v["rest"] / GATES["rest"])
        bk = max(bl, key=lambda k: key(bl[k]))
        fam = {}
        for k, v in bl.items():
            f = k.split("_")[0]
            if f not in fam or key(v) > key(fam[f][1]):
                fam[f] = (k, v)
        row = {"seed": int(s), "acc": raw["meta"]["source_test_acc_groups"], "n_test": raw["meta"]["n_test"],
               "reference": pick(ref), "any_baseline_success": any(v["success"] for v in bl.values()),
               "any_baseline_borderline": any(v["borderline"] for v in bl.values()),
               "best_baseline": bk, "best_baseline_metrics": pick(bl[bk]), "best_baseline_gate_ratio": round(key(bl[bk]), 4),
               "family_best": {f: [k, pick(v)] for f, (k, v) in fam.items()}, "function_level": fl,
               "n_baselines": len(bl), "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gates": GATES, "rows": rows, "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows)}
