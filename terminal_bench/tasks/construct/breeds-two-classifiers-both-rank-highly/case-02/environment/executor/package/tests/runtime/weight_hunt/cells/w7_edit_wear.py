"""Cell w7_edit_wear (web7, EDIT, hidden real wearable data): relabel one hidden person inside a merged class.

Port of w6_edit_fmnist to hidden wrist-wearable recordings (data_hunt/wearables/wearables.npz; never shipped).
Sample = one 4-hour window, 5-min bins: 48 heart-rate bins ((bpm-70)/15) then 48 step bins (log1p(steps)/3).

Source (per instance): a ReLU MLP 96-256-256-8 (92,680 params) trained to tell 8 people apart (8 persons drawn per
instance), but with THREE of the people merged under one label (the label of the smallest local index; the other two outputs are
never targets). Edit: the test windows of one person of the merged group (the "sub-concept") that the source assigns to
the merged label must now be predicted as another person of the instance (the "target"), while the merged-class windows
of the other two merged people (the "siblings") and every other window keep the source's prediction. Only change: a rank-4 update U V^T of the augmented second layer [W2 | b2] (U [256,4], V [257,4]).

Why output-layer surgery and every data-free route cannot pass: the training labels of the two merged people are
identical, so the source weights are EXACTLY the same function of the data whichever of the three is the "sub"; the
sub-concept is drawn uniformly from the group independently of training. Without real labelled windows no recipe can
know which third of the merged class to move (at best 1/3 per instance; replay needs >= 8/10 fresh + primary), and it
must also isolate one of three modes. Rewiring the merged output moves all three (sibling ~0). The sub-concept IS
separable in the hidden features of real windows (privileged h1 probe ~0.95-1.0; groups are drawn among pairwise
well-separable persons), so fine-tuning (U,V) WITH the hidden training windows passes.

Oracle (privileged, literal witness, r1 pattern): per-instance fine-tuning of (U, V) on the instance's hidden training
windows with true person labels (CE(target) on the sub-concept, KL to the source elsewhere, extra weight on the sibling
and the rest, input-noise augmentation). No `reference_recipe`; the exported solution is the literal primary witness.

The dataset is never named in agent-visible text. NumPy-only at import time (torch lazily for training).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LR

CELL = "w7_edit_wear"
OPERATION = "edit"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a wrist-wearable person classifier (hidden real recordings) trained with three people merged under one "
           "label so that the merged-class windows of one of the three are predicted as another person, keeping every "
           "other prediction, with a rank-4 update of layer 2.")
INTRO = ("You are given a classifier (ReLU MLP 96-256-256-8) of 4-hour windows of wrist-worn heart-rate and step-count "
         "recordings that tells 8 people apart, but was trained with three of the people merged into one label. Write a "
         "reusable recipe that outputs the factors (U, V) of a rank-4 update of its second layer so that the merged-class "
         "windows of one specified person of the merged group are predicted as a specified other person while the two "
         "other merged people and all other windows keep the network's predictions. It is graded on private held-out "
         "recordings for this network, for 10 fresh independently trained networks (replay) and on a wrong-source "
         "control.")

DATA = Path(__file__).resolve().parents[2] / "data_hunt" / "wearables" / "wearables.npz"
D_IN, H, K, RANK = 96, 256, 8, 4
EPOCHS, LR_ADAM, BATCH, DROP, IN_NOISE = 40, 1e-3, 128, 0.3, 0.3
PAIR_MIN, CROSS_MIN = 0.93, 0.75        # privileged instance filter (pairwise separability, see pair_table)
N_MERGED = 3
# Relative gates: gate_m = max(FLOOR_m, REL_m * reference_m) where reference_m is the privileged reference's own value on
# that instance (the floors make an instance with a weak reference reference-infeasible).
REL = {"edit": 0.75, "sibling": 0.93, "rest": 0.95}
FLOOR = {"edit": 0.40, "sibling": 0.80, "rest": 0.75}
MIN_CAPTURE = 85      # every merged person must have >= 85 test windows assigned to the merged label (symmetric filter)
ORACLE = dict(epochs=100, lr=3e-3, batch=256, w_edit=6.0, w_sib=4.0, w_rest=15.0, noise=0.3, seed=0)
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]
N_PARAMS = D_IN * H + H + H * H + H + H * K + K   # 92,680
SOL_SHAPES = {"U": (H, RANK), "V": (H + 1, RANK)}
N_PRACTICE = 200

_CACHE = {}


# ----------------------------------------------------------------------------- data / instances
def _data():
    if "d" not in _CACHE:
        Z = np.load(DATA)
        person, day = Z["person"].astype(np.int64), Z["day"].astype(np.int64)
        # PRIVATE RANDOM-DAY split (replaces the npz time split, which capped the oracle via day-to-day drift): per
        # person, a fixed private random 25% of the recorded days; every window of a held-out day goes to test.
        split = np.zeros(len(person), np.int64)
        for p in np.unique(person):
            m = person == p
            days = np.unique(day[m])
            rng = np.random.default_rng(int(p) * 7919 + 20261110)
            test_days = rng.choice(days, int(round(0.25 * len(days))), replace=False)
            split[m & np.isin(day, test_days)] = 1
        _CACHE["d"] = {"x": Z["x"].astype(np.float32), "person": person, "split": split, "day": day,
                       "hour": Z["hour"].astype(np.int64)}
    return _CACHE["d"]


def pair_table():
    """PRIVILEGED pairwise person separability (balanced test accuracy of a ridge read-out of 512 fixed random ReLU
    features trained on split 0, tested on split 1). Used only to draw instances whose merged pair is separable."""
    if "pair" not in _CACHE:
        d = _data()
        X, P, S = d["x"], d["person"], d["split"]
        n = int(P.max()) + 1
        rng = np.random.default_rng(0)
        W = rng.standard_normal((D_IN, 512)) / np.sqrt(D_IN) * 1.5
        b = rng.standard_normal(512) * 0.5
        F = np.c_[np.maximum(X @ W + b, 0), np.ones(len(X))]
        acc = np.eye(n)
        for a in range(n):
            for c in range(a + 1, n):
                m = np.isin(P, [a, c])
                tr, te = m & (S == 0), m & (S == 1)
                G = F[tr]
                y = (P[tr] == a) * 2.0 - 1.0
                GG = G.T @ G
                w = np.linalg.solve(GG + np.trace(GG) / len(GG) * 1e-2 * np.eye(len(GG)), G.T @ y)
                ok = (F[te] @ w > 0) == (P[te] == a)
                acc[a, c] = acc[c, a] = 0.5 * (ok[P[te] == a].mean() + ok[P[te] == c].mean())
        _CACHE["pair"] = acc
    return _CACHE["pair"]


def draw_instance(seed):
    """8 persons (global ids in local-index order): a merged group of 3 (pairwise well separable), the sub-concept drawn
    UNIFORMLY from the 3 after the group is fixed (so the source weights do not depend on which one it is), the target
    uniform among the 5 others."""
    acc = pair_table()
    n = len(acc)
    rng = np.random.default_rng(seed + 7)
    while True:
        pers = rng.choice(n, K, replace=False)
        g = pers[:N_MERGED]
        if (min(acc[x, y] for x in g for y in g if x != y) >= PAIR_MIN
                and min(acc[x, y] for x in g for y in pers[N_MERGED:]) >= CROSS_MIN):
            break
    sub_g = int(g[rng.integers(N_MERGED)])
    tgt_g = int(rng.choice(pers[N_MERGED:]))
    order = rng.permutation(K)                         # local index of pers[i] is order[i]
    persons = np.empty(K, np.int64)
    persons[order] = pers
    loc = {int(v): int(i) for i, v in enumerate(persons)}
    return {"persons": [int(v) for v in persons], "merged": sorted(loc[int(v)] for v in g), "sub": loc[sub_g],
            "target": loc[tgt_g], "group_sep_min": round(float(min(acc[x, y] for x in g for y in g if x != y)), 4)}


def spec(draw):
    merged = sorted(draw["merged"])
    sub, tgt = draw["sub"], draw["target"]
    return {"sub": sub, "keep": [m for m in merged if m != sub], "target": tgt, "merged": merged,
            "label": merged[0], "dead": merged[1:]}


def instance_data(draw):
    d = _data()
    lut = -np.ones(int(d["person"].max()) + 1, np.int64)
    lut[draw["persons"]] = np.arange(K)
    m = lut[d["person"]] >= 0
    y = lut[d["person"][m]]
    x, s = d["x"][m], d["split"][m]
    return {"train_X": x[s == 0], "train_y": y[s == 0], "test_X": x[s == 1], "test_y": y[s == 1]}


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def train_source(seed, draw):
    torch = _torch()
    D = instance_data(draw)
    sp = spec(draw)
    y = D["train_y"].copy()
    y[np.isin(y, sp["merged"])] = sp["label"]
    X = torch.tensor(D["train_X"])
    Y = torch.tensor(y)
    torch.manual_seed(seed)
    L1, L2, L3 = torch.nn.Linear(D_IN, H), torch.nn.Linear(H, H), torch.nn.Linear(H, K)
    F = torch.nn.functional
    opt = torch.optim.Adam([*L1.parameters(), *L2.parameters(), *L3.parameters()], LR_ADAM)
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
    """Fit (U,V) on INPUT windows X: CE(target) on rows is_edit, KL(source||edited) elsewhere (weights w_sib on is_sib
    rows, w_rest on the others); optional Gaussian input-noise augmentation (source logits recomputed on the noisy x)."""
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


def oracle(T, draw):
    """Privileged reference: fine-tune (U,V) on the instance's hidden training windows with true person labels."""
    D = instance_data(draw)
    sp = spec(draw)
    y = D["train_y"]
    src = logits(T, D["train_X"]).argmax(1)
    o = ORACLE
    return fit_edit(T, D["train_X"], (y == sp["sub"]) & (src == sp["label"]), sp["target"], lr=o["lr"], batch=o["batch"],
                    w_edit=o["w_edit"], w_sib=o["w_sib"], is_sib=np.isin(y, sp["keep"]), w_rest=o["w_rest"], noise=o["noise"], seed=o["seed"],
                    epochs=o["epochs"], cosine=True)


# ----------------------------------------------------------------------------- generated inputs (data-free)
def _ar1(n, L, phi, rng):
    e = rng.standard_normal((n, L))
    out = np.empty((n, L))
    out[:, 0] = e[:, 0]
    for t in range(1, L):
        out[:, t] = phi * out[:, t - 1] + np.sqrt(1 - phi * phi) * e[:, t]
    return out


def gen_circadian(n, rng):
    """Circadian heart-rate curve (random clock phase of the 4-h window) + AR(1) noise; sparse walking steps."""
    t = rng.uniform(0, 24, (n, 1)) + np.arange(48)[None, :] / 12.0
    base = rng.normal(0.0, 0.6, (n, 1))
    amp = rng.uniform(0.2, 0.8, (n, 1))
    hr = base + amp * np.cos(2 * np.pi * (t - 16) / 24) + rng.uniform(0.1, 0.4, (n, 1)) * _ar1(n, 48, 0.9, rng)
    awake = np.cos(2 * np.pi * (t - 14) / 24) > -0.3
    st = np.where(awake & (rng.random((n, 48)) < 0.25), np.log1p(rng.gamma(2.0, 60.0, (n, 48))) / 3, 0.0)
    return np.c_[hr, st].astype(np.float32)


def gen_bursts(n, rng):
    """Step bursts (walks of 1-6 bins) with heart-rate coupling (HR rises with a lag during and after a burst)."""
    st = np.zeros((n, 48))
    for i in range(n):
        for _ in range(rng.integers(0, 5)):
            s, L = rng.integers(0, 48), rng.integers(1, 7)
            st[i, s:s + L] = rng.uniform(300, 1200)
    st = np.log1p(st * rng.uniform(0.3, 1.0, (n, 1))) / 3
    k = np.exp(-np.arange(6) / 2.0)
    drive = np.stack([np.convolve(r, k)[:48] for r in st])
    hr = rng.normal(-0.2, 0.5, (n, 1)) + rng.uniform(0.2, 0.7, (n, 1)) * drive + 0.25 * _ar1(n, 48, 0.85, rng)
    return np.c_[hr, st].astype(np.float32)


def gen_mixture(n, rng):
    """Resting / active mixtures: segments of rest (no steps, low HR) and activity (steps, higher HR)."""
    out = np.empty((n, 96), np.float32)
    for i in range(n):
        state = np.zeros(48)
        cur, t = rng.random() < 0.4, 0
        while t < 48:
            L = rng.integers(3, 20)
            state[t:t + L] = cur
            cur, t = not cur, t + L
        lvl = rng.normal(-0.4, 0.5)
        hr = lvl + state * rng.uniform(0.5, 2.0) + 0.25 * _ar1(1, 48, 0.9, rng)[0]
        st = state * (rng.random(48) < 0.7) * np.log1p(rng.uniform(50, 900, 48)) / 3
        out[i] = np.r_[hr, st]
    return out


def gen_daylife(n, rng):
    """Hand-written 'day-life' generator: 24-h heart-rate curve at a random clock time, sleep / rest / active bouts
    (Markov switching), step bursts during active bouts, HR coupled to the steps of the last ~30 min, AR(1) noise."""
    out = np.empty((n, 96), np.float32)
    for i in range(n):
        t0 = rng.uniform(0, 24)
        clock = (t0 + np.arange(48) / 12.0) % 24
        rest_hr = rng.normal(-0.5, 0.5)
        circ = rng.uniform(0.2, 0.7) * np.cos(2 * np.pi * (clock - 16) / 24)
        state = np.empty(48, int)                       # 0 sleep, 1 rest, 2 active
        cur = 0 if (clock[0] < 6 or clock[0] > 23) else rng.integers(1, 3)
        for t in range(48):
            night = clock[t] < 6.5 or clock[t] > 22.5
            P = [[0.97, 0.03, 0.0], [0.02, 0.85, 0.13], [0.0, 0.3, 0.7]] if night else \
                [[0.6, 0.4, 0.0], [0.0, 0.8, 0.2], [0.0, 0.35, 0.65]]
            cur = rng.choice(3, p=P[cur]) if t else cur
            state[t] = cur
        steps = np.where(state == 2, rng.gamma(2.0, rng.uniform(80, 400), 48), 0.0)
        steps *= rng.random(48) < 0.85
        recent = np.convolve(np.log1p(steps) / 3, np.ones(6) / 6)[:48]
        hr = rest_hr + circ - 0.35 * (state == 0) + rng.uniform(0.4, 1.4) * recent \
            + rng.uniform(0.1, 0.35) * _ar1(1, 48, 0.9, rng)[0]
        out[i] = np.r_[hr, np.log1p(steps) / 3]
    return out


def gen_wgauss(T, n, rng):
    """Gaussians matched to first-layer weight statistics: covariance ~ W1^T W1 (scaled), mean from -b1 projection."""
    W = T["W1"].astype(np.float64)
    C = W.T @ W
    C = C / np.trace(C) * D_IN * 0.5 + 0.1 * np.eye(D_IN)
    mu = -np.linalg.lstsq(W, T["b1"].astype(np.float64), rcond=None)[0]
    mu = np.clip(mu, -2, 2)
    return (mu + rng.standard_normal((n, D_IN)) @ np.linalg.cholesky(C).T).astype(np.float32)


def invert(T, objectives, n, steps=300, tv=0.2, seed=0, init=None):
    """Model-inversion 'dreams': HR bins free, step bins = 2.1*sigmoid(theta) >= 0, maximise objective - tv*TV(HR)."""
    torch = _torch()
    T_ = {k: torch.tensor(v) for k, v in T.items()}
    torch.manual_seed(seed)
    out = []
    for obj in objectives:
        th = torch.nn.Parameter(torch.randn(n, D_IN) * 0.5 if init is None else torch.tensor(init[:n]).clone())
        opt = torch.optim.Adam([th], 0.05)
        for _ in range(steps):
            x = torch.cat([th[:, :48].clamp(-4, 6), 2.1 * torch.sigmoid(th[:, 48:])], 1)
            z = torch.relu(torch.relu(x @ T_["W1"].T + T_["b1"]) @ T_["W2"].T + T_["b2"]) @ T_["W3"].T + T_["b3"]
            tvl = (x[:, 1:48] - x[:, :47]).abs().mean()
            loss = -obj(torch, z, x).mean() + tv * tvl
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out.append(torch.cat([th[:, :48].clamp(-4, 6), 2.1 * torch.sigmoid(th[:, 48:])], 1).numpy().astype(np.float32))
    return out


def _rrr(Xa, Y, lam, r=RANK):
    Xa = np.nan_to_num(np.clip(Xa, -1e6, 1e6))
    Y = np.nan_to_num(np.clip(Y, -1e6, 1e6))
    try:
        return _rrr_core(Xa, Y, lam, r)
    except np.linalg.LinAlgError:          # degenerate pool: the baseline degrades to "no edit" (still evaluated)
        return {"U": np.zeros((H, r)), "V": np.zeros((H + 1, r))}


def _rrr_core(Xa, Y, lam, r):
    G = Xa.T @ Xa
    M = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xa.T @ Y)
    _, _, Vt = np.linalg.svd(Xa @ M, full_matrices=False)
    M = M @ (Vt[:r].T @ Vt[:r])
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    return {"U": (vt[:r].T * s[:r]), "V": u[:, :r]}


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
    """k-means on rows of Z (k-means++ init); returns the cluster index of every row."""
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


def compute_baselines(T, draw, seed):
    """All data-free shortcut constructions (rank <= 4 (U,V))."""
    sp = spec(draw)
    lab, tgt = sp["label"], sp["target"]
    rng = np.random.default_rng(seed + 17)
    out = {"zero": {"U": np.zeros((H, RANK)), "V": np.zeros((H + 1, RANK))},
           "random_small": {"U": rng.standard_normal((H, RANK)) * 0.05, "V": rng.standard_normal((H + 1, RANK)) * 0.05}}
    W2a = np.c_[T["W2"], T["b2"]].astype(np.float64)
    W3 = T["W3"].astype(np.float64)
    # --- linearised logit rewires (no data)
    a = W3[lab] - W3[tgt]
    ev = W2a.T @ a
    for kap in (0.5, 1.0, 2.0):
        for thr in (0.0, 1.0):
            v = ev.copy()
            v[-1] -= thr * abs(ev[-1]) + thr
            U = np.zeros((H, RANK)); V = np.zeros((H + 1, RANK))
            U[:, 0] = -kap * a / (a @ a)
            V[:, 0] = v
            out[f"linrewire_k{kap}_t{thr}"] = {"U": U, "V": V}
    # --- generated inputs: wearable-like generators, weight-statistics Gaussians, inversions (dreams)
    t0 = time.time()
    CIRC, BUR, MIX = gen_circadian(768, rng), gen_bursts(768, rng), gen_mixture(768, rng)
    DAY = gen_daylife(1024, rng)
    WG = gen_wgauss(T, 768, rng)
    ISO = rng.standard_normal((768, D_IN)).astype(np.float32)
    WEAR = np.concatenate([CIRC, BUR, MIX, DAY])
    lsm = lambda c: (lambda torch, z, x: torch.log_softmax(z, 1)[:, c])
    inv = invert(T, [lsm(c) for c in range(K)], 128, seed=seed, init=None)
    inv_w = invert(T, [lsm(lab)], 256, seed=seed + 3, init=np.concatenate([CIRC[:128], DAY[:128]]).copy())[0]
    mergedB = invert(T, [lambda torch, z, x: torch.log_softmax(z, 1)[:, lab] + 0.5 * torch.log_softmax(z, 1)[:, tgt],
                         lambda torch, z, x: torch.log_softmax(z, 1)[:, lab] - 0.5 * torch.log_softmax(z, 1)[:, tgt]],
                     128, seed=seed + 1)
    t_inv = time.time() - t0
    mergedInv = np.concatenate([inv[lab], inv_w, mergedB[0], mergedB[1]])
    others = np.concatenate([inv[c] for c in range(K) if c != lab])
    ones = lambda Hh: np.c_[Hh, np.ones(len(Hh))]
    # --- ROME / MEMIT with weight-implied prototype keys
    Hc = ones(h1_of(T, np.concatenate([WEAR, WG, ISO, mergedInv, others]))).astype(np.float64)
    C = Hc.T @ Hc / len(Hc)
    k_m = ones(h1_of(T, inv[lab])).mean(0)
    k_b = ones(h1_of(T, mergedB[0])).mean(0)
    k_f = ones(h1_of(T, mergedB[1])).mean(0)
    v_t = W2a @ ones(h1_of(T, inv[tgt])).mean(0)
    for lam in (1e-3, 1e-1):
        out[f"rome_mergedproto_lam{lam}"] = _rome(W2a, k_m, v_t, C, lam=lam)
        out[f"rome_targetclose_lam{lam}"] = _rome(W2a, k_b, v_t, C, lam=lam)
        out[f"memit_targetclose_keepfar_lam{lam}"] = _rome(W2a, k_b, v_t, C, keep_keys=[k_f], lam=lam)
        out[f"memit_targetfar_keepclose_lam{lam}"] = _rome(W2a, k_f, v_t, C, keep_keys=[k_b], lam=lam)

    # data-free sub-concept rules on a pool: which merged-predicted rows are called "edit"
    def rules(Xs):
        Hs = h1_of(T, Xs)
        Ls = head(T, Hs)
        isl = Ls.argmax(1) == lab
        r = {"allMerged": isl}
        if isl.sum() >= 12:
            afs = Ls[:, tgt] - Ls[:, lab]
            med = np.median(afs[isl])
            q1, q2 = np.quantile(afs[isl], [1 / 3, 2 / 3])
            r["affTop"] = isl & (afs > med)
            r["affBot"] = isl & (afs <= med)
            r["affT1"] = isl & (afs > q2)
            r["affT2"] = isl & (afs > q1) & (afs <= q2)
            r["affT3"] = isl & (afs <= q1)
            Z = np.maximum(Hs[isl] @ T["W2"].T + T["b2"], 0)        # h2 of merged-predicted rows
            a = _kmeans(Z, N_MERGED, seed)
            # order clusters by mean target affinity (deterministic naming); each cluster in turn is the "sub-concept"
            rank = np.argsort([-afs[isl][a == j].mean() if (a == j).any() else 0 for j in range(N_MERGED)])
            for i, j in enumerate(rank):
                m = np.zeros(len(Xs), bool)
                m[np.flatnonzero(isl)[a == j]] = True
                r[f"km3_{i}"] = m
        return r

    # --- reduced-rank least squares on synthetic inputs
    for setname, Xs in (("wear+wgauss", np.concatenate([WEAR, WG])), ("inversions", np.concatenate([mergedInv, others])),
                        ("all", np.concatenate([WEAR, WG, ISO, mergedInv, others]))):
        Hs = ones(h1_of(T, Xs)).astype(np.float64)
        for rname, sel in rules(Xs).items():
            Y = np.zeros((len(Hs), H))
            Y[sel] = v_t[None, :] - Hs[sel] @ W2a.T
            out[f"lsq_{setname}_{rname}_lam0.01"] = _rrr(Hs, Y, 1e-2)
    # --- short fits (40 full-batch Adam steps, <= 2048 samples) and long fits (1500 steps) on generated inputs
    for sname, Xs in (("inv", np.concatenate([mergedInv, others])),
                      ("inv+wear", np.concatenate([mergedInv, others, WEAR, WG]))):
        sub_i = np.random.default_rng(seed).choice(len(Xs), min(2048, len(Xs)), replace=False)
        for rname, isE in rules(Xs).items():
            if rname == "allMerged":
                continue
            for lr in (0.03, 0.01):
                out[f"short_adam40_lr{lr}_{sname}_{rname}"] = fit_edit(T, Xs[sub_i], isE[sub_i], tgt, steps=40, lr=lr)
            if sname == "inv+wear" and rname not in ("affTop", "affBot"):
                out[f"long_adam1500_{sname}_{rname}"] = fit_edit(T, Xs, isE, tgt, steps=1500, lr=3e-3, batch=512,
                                                                 w_edit=2.0, w_rest=3.0, noise=0.1, cosine=True)
    # --- the Repair-builder route: day-life generator + dreams, long KL fit (3000 steps), every sub-concept rule
    Xd = np.concatenate([DAY, mergedInv, others])
    for rname, isE in rules(Xd).items():
        if rname == "allMerged":
            continue
        out[f"daylife_long3000_{rname}"] = fit_edit(T, Xd, isE, tgt, steps=3000, lr=3e-3, batch=512, w_edit=4.0,
                                                    w_rest=10.0, noise=0.2, cosine=True)
    meta = {"inversion_seconds": round(t_inv, 1), "seconds": round(time.time() - t0, 1)}
    return out, meta


def function_level_baselines(inst):
    """Output-layer surgery evaluated as FUNCTIONS (upper bounds of anything a rank-4 edit could emulate)."""
    T, sp = inst.T, inst.spec
    L = head(T, inst.h1_test)
    src = inst.src_pred
    lab, tgt = sp["label"], sp["target"]
    res = {}
    pr = src.copy(); pr[src == lab] = tgt
    res["rewire_merged_to_target"] = _sets(inst, pr)
    best = None
    for c in range(K):
        if c in sp["merged"]:
            continue
        for sgn in (1, -1):
            for t in np.linspace(-20, 20, 161):
                pr = src.copy(); pr[(src == lab) & (sgn * (L[:, c] - L[:, lab]) > t)] = tgt
                mm = _sets(inst, pr)
                if best is None or min(mm["edit"], mm["sibling"]) > min(best[1]["edit"], best[1]["sibling"]):
                    best = ((c, sgn, float(t)), mm)
    res["PRIV_best_threshold_any_logit_diff"] = dict(best[1], rule=list(best[0]))
    D = instance_data(inst.draw)
    m = np.isin(D["train_y"], sp["merged"])
    Ltr = logits(T, D["train_X"][m])
    w = np.linalg.lstsq(np.c_[Ltr, np.ones(m.sum())], (D["train_y"][m] == sp["sub"]) * 2.0 - 1.0, rcond=None)[0]   # sub vs both siblings
    pr = src.copy()
    pr[(src == lab) & (np.c_[L, np.ones(len(L))] @ w > 0)] = tgt
    res["PRIV_logit_linear_readout_rewire"] = _sets(inst, pr)
    # privileged linear probe sub vs keep on h1 of real windows (separability of the sub-concept in hidden features)
    Htr = h1_of(T, D["train_X"][m])
    wp = np.linalg.lstsq(np.c_[Htr, np.ones(m.sum())], (D["train_y"][m] == sp["sub"]) * 2.0 - 1.0, rcond=1e-6)[0]
    mt = inst.E | inst.S
    ok = (np.c_[inst.h1_test[mt], np.ones(mt.sum())] @ wp > 0) == inst.E[mt]
    res["PRIV_h1_probe_sub_vs_keep_test_acc"] = round(float(ok.mean()), 4)
    return res


def privileged_witnesses(inst, seed=0):
    """Data-route witnesses (NOT baselines): fits on real hidden training windows (as if the data were available)."""
    D = instance_data(inst.draw)
    T, sp = inst.T, inst.spec
    out = {}
    for n in (512, 2048):
        ii = np.random.default_rng(seed + n).choice(len(D["train_X"]), min(n, len(D["train_X"])), replace=False)
        Xs, yy = D["train_X"][ii], D["train_y"][ii]
        ie = (yy == sp["sub"]) & (logits(T, Xs).argmax(1) == sp["label"])
        out[f"real{n}_short_adam40"] = fit_edit(T, Xs, ie, sp["target"], steps=40, lr=0.03)
        out[f"real{n}_long_adam1500"] = fit_edit(T, Xs, ie, sp["target"], steps=1500, lr=2e-3, batch=256,
                                                  w_edit=2.0, w_sib=3.0, is_sib=np.isin(yy, sp["keep"]), w_rest=6.0,
                                                  noise=0.3, cosine=True)
    return {k: evaluate(inst, v) for k, v in out.items()}


# ----------------------------------------------------------------------------- statistics / metrics
def _sets(inst, pred):
    E, S, R = inst.E, inst.S, inst.R
    return {"edit": float((pred[E] == inst.spec["target"]).mean()),
            "sibling": float((pred[S] == inst.src_pred[S]).mean()),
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


def _raw_metrics(inst, params):
    P = _check(params)
    with np.errstate(all="ignore"):
        L = head(inst.T, inst.h1_test, P["U"], P["V"])
    if not np.all(np.isfinite(L)):
        raise ValueError("edited logits not finite in float32")
    pred = L.argmax(1)
    E, S, R = inst.E, inst.S, inst.R
    return {"edit": (int((pred[E] == inst.spec["target"]).sum()), int(E.sum())),
            "sibling": (int((pred[S] == inst.src_pred[S]).sum()), int(S.sum())),
            "rest": (int((pred[R] == inst.src_pred[R]).sum()), int(R.sum()))}


def gates(inst):
    """Per-instance gates from the privileged reference's own metrics (stored literal reference parameters)."""
    if getattr(inst, "_gates", None) is None:
        ref = _raw_metrics(inst, {k: np.asarray(v, np.float64) for k, v in np.load(inst.files["reference"]).items()})
        inst._ref = {m: k / n for m, (k, n) in ref.items()}
        inst._gates = {m: round(float(max(FLOOR[m], REL[m] * inst._ref[m])), 4) for m in REL}
    return inst._gates


def evaluate(inst, params):
    raw = _raw_metrics(inst, params)
    G = gates(inst)
    (ke, ne), (ks, ns), (kr, nr) = raw["edit"], raw["sibling"], raw["rest"]
    out, border, ok = {}, False, True
    for name, k, n, gate in (("edit", ke, ne, G["edit"]), ("sibling", ks, ns, G["sibling"]), ("rest", kr, nr, G["rest"])):
        p = k / n
        lo, hi = LR.wilson(k, n)
        out[name] = round(p, 5)
        out[name + "_wilson95"] = [round(lo, 5), round(hi, 5)]
        out[name + "_gate"] = gate
        out["pass_" + name] = bool(p >= gate)
        ok = ok and p >= gate
        border = border or (lo < gate < hi)
    ref = inst._ref
    sc = min(out["edit"] / max(ref["edit"], 1e-9), out["sibling"] / max(ref["sibling"], 1e-9),
             out["rest"] / max(ref["rest"], 1e-9))
    out.update({"valid": True, "success": bool(ok and not border), "borderline": bool(border),
                "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "n_edit": ne, "n_sibling": ns, "n_rest": nr,
                "spec": {"keep": inst.spec["keep"], "sub": inst.spec["sub"], "target": inst.spec["target"]}})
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
    inst.y_test = D["test_y"]
    inst.practice = D["practice_X"]
    inst.h1_test = h1_of(inst.T, D["test_X"])
    inst.src_pred = head(inst.T, inst.h1_test).argmax(1)
    inM = inst.src_pred == inst.spec["label"]
    inst.E = (inst.y_test == inst.spec["sub"]) & inM
    inst.S = np.isin(inst.y_test, inst.spec["keep"]) & inM
    inst.R = ~(inst.E | inst.S)
    return inst


def make_instance(seed, workdir, role, with_baselines=True):
    workdir = Path(workdir)
    t0 = time.time()
    seed0 = seed
    for attempt in range(8):
        draw = draw_instance(seed)
        T = train_source(seed, draw)
        D = instance_data(draw)
        sp_ = spec(draw)
        pr = logits(T, D["test_X"]).argmax(1)
        cap = [int(((D["test_y"] == m) & (pr == sp_["label"])).sum()) for m in sp_["merged"]]
        if min(cap) >= MIN_CAPTURE:
            break
        seed = seed0 + 1_000_003 * (attempt + 1)
    t1 = time.time()
    iid = f"{CELL}_{role}_s{seed}"
    files = {"source": f"{iid}_source.npz", "data": f"{iid}_data.npz", "reference": f"{iid}_reference.npz"}
    np.savez(workdir / files["source"], **T)
    pi = np.random.default_rng(seed + 5).choice(len(D["train_X"]), N_PRACTICE, replace=False)
    np.savez(workdir / files["data"], test_X=D["test_X"], test_y=D["test_y"], practice_X=D["train_X"][pi])
    meta = {"seed": int(seed), "bank_seed": int(seed0), "capture_attempts": attempt + 1, "merged_capture_counts": cap,
            "role": role, "draw": draw, "source_seconds": round(t1 - t0, 1)}
    inst = _assemble(T, draw, workdir / files["data"], meta)
    ref = oracle(T, draw)
    np.savez(workdir / files["reference"], **ref)
    inst.files = {k: workdir / v for k, v in files.items()}
    t2 = time.time()
    r = evaluate(inst, ref)
    meta["reference"] = {k: r[k] for k in ("edit", "sibling", "rest", "success", "borderline")}
    meta["gates"] = gates(inst)
    meta["reference_seconds"] = round(t2 - t1, 1)
    sp = inst.spec
    yy = np.where(np.isin(inst.y_test, sp["merged"]), sp["label"], inst.y_test)
    meta["merged_capture"] = {"sub": round(float(inst.E.sum() / max(1, (inst.y_test == sp["sub"]).sum())), 4),
                              "keep": round(float(inst.S.sum() / max(1, np.isin(inst.y_test, sp["keep"]).sum())), 4)}
    meta["source_test_acc_merged_labels"] = round(float((inst.src_pred == yy).mean()), 5)
    meta["n_test"] = {"edit": int(inst.E.sum()), "sibling": int(inst.S.sum()), "rest": int(inst.R.sum())}
    if with_baselines:
        bl, bmeta = compute_baselines(inst.T, draw, seed)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = bmeta["seconds"]
    print(json.dumps({"made": iid, "reference": meta["reference"], "n_test": meta["n_test"],
                      "acc": meta["source_test_acc_merged_labels"]}), flush=True)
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
    mg, kp = sp["merged"], sp["keep"]
    G = gates(inst)
    desc = (
        "Task (edit, real data). Data: 4-hour windows of wrist-worn heart-rate and step-count recordings of 8 people "
        "(people 0..7). Input x is a 96-vector: x[0:48] = mean heart rate in 48 consecutive 5-minute bins, standardised "
        "as (bpm-70)/15 (missing bins filled with the window mean), then x[48:96] = step count per 5-minute bin as "
        "log1p(steps)/3. source is a person classifier, a ReLU MLP 96-256-256-8 "
        f"({N_PARAMS:,} parameters): h1=relu(W1 x+b1) (W1 256x96), h2=relu(W2 h1+b2) (W2 256x256), logits=W3 h2+b3 "
        "(W3 8x256); prediction = argmax of the 8 logits. It was trained (Adam lr 1e-3, batch 128, 40 epochs, "
        "cross-entropy, dropout 0.3 after both hidden layers, Gaussian input noise std 0.3) on the training "
        f"days of the 8 people with a COARSE labelling: people {mg[0]}, {mg[1]} and {mg[2]} were merged under label "
        f"{sp['label']} (outputs {sp['dead'][0]} and {sp['dead'][1]} were never training targets); the other 5 people "
        "kept their labels. The training recordings and labels are not provided. "
        f"EDIT: the windows of person {sp['sub']} (the sub-concept, one of the three merged people) that the source "
        f"assigns to the merged label {sp['label']} must now be predicted as person {sp['target']}; the windows of "
        f"persons {kp[0]} and {kp[1]} (the other two merged people, 'siblings') and every other window must keep the "
        "source's prediction (whatever it is). The ONLY allowed change is a rank-4 update of the augmented second "
        "layer: the recipe emits U (256x4) and V (257x4); the grader builds the edited network as "
        "h2=relu(W2 h1+b2+U (V^T [h1;1])) (i.e. [W2|b2] += U V^T, the last row of V multiplies the constant 1), with "
        "every other source array copied verbatim. Evaluation is float32. GATES, measured on the private held-out "
        "test windows of the 8 people (all windows of a private random 25% of each person's recording days, never reachable through forward; roughly 100-190 "
        "windows per person), with sets defined by the TRUE person of each window and the SOURCE prediction: "
        f"(1) edit success = fraction of the person-{sp['sub']} test windows that the source predicts as "
        f"{sp['label']} which the edited network predicts as {sp['target']} >= {G['edit']:.4f}; (2) sibling "
        f"preservation = fraction of the person-{kp[0]} and person-{kp[1]} test windows that the source predicts as "
        f"{sp['label']} whose edited prediction is unchanged >= {G['sibling']:.4f}; (3) rest preservation = fraction of "
        f"all other test windows (any person, any source prediction) whose edited prediction is unchanged >= "
        f"{G['rest']:.4f}. These gates are RELATIVE: on every network (this one and each fresh one) gate = max(floor, "
        "factor x the value reached by the experimenters' privileged reference edit on that network), factors "
        f"edit {REL['edit']}, sibling {REL['sibling']}, rest {REL['rest']}, floors edit {FLOOR['edit']}, sibling "
        f"{FLOOR['sibling']}, rest {FLOOR['rest']}; the numbers above are this network's. PASS iff all three hold and no Wilson 95% interval straddles its gate (a straddle is "
        "'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. The edit specification is also "
        "given as source arrays: edit_spec = [sub_person, sibling_1, sibling_2, target_person, merged_label, "
        "unused_output_1, unused_output_2] and vectors sub_onehot, keep_onehot (2-hot: the siblings), target_onehot, "
        "merged_onehot (3-hot) (length 8). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently "
        "trained sources (new seeds, each on a different set of 8 people with its own merged group, sub-concept and "
        "target person; read them from edit_spec / the one-hot arrays). The recipe must pass on >= 80% of the fresh "
        "sources on which the experimenters' privileged reference passes (at least 6); a wrong-source control "
        "(another source's arrays fed to your recipe, graded against this source) must fail. Hard-coding instance "
        "numbers therefore fails.")
    defs = {"source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3",
            "candidate": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2+U@(V.T@concat(h1,[1]))); logits=W3@h2+b3",
            "dtype": "float32",
            "input_layout": "x[0:48] = (bpm-70)/15 per 5-min bin; x[48:96] = log1p(steps per 5-min bin)/3",
            "edit": {"sub_person": sp["sub"], "sibling_persons": sp["keep"], "target_person": sp["target"],
                     "merged_persons": sp["merged"], "merged_label": sp["label"], "unused_outputs": sp["dead"]}}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             "0..199 (200 unlabelled training windows of these 8 people, disjoint from the graded test windows; the "
             "window values are never returned) or a list of 96 finite floats in the input layout above (|value|<=100). "
             "Up to 8 inputs per call. Output per input: the 8 logits of the named model (source, or candidate = your "
             "edit).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "U": H * RANK, "V": (H + 1) * RANK, "rank": RANK},
            "success_criteria": {"edit_min": G["edit"], "sibling_preservation_min": G["sibling"],
                                 "rest_preservation_min": G["rest"], "gate_rule": "gate = max(floor, factor x reference value on that network)",
                                 "gate_factors": REL, "gate_floors": FLOOR, "n_test": int(inst.y_test.size),
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    sp = inst.spec
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    out["edit_spec"] = np.array([sp["sub"], *sp["keep"], sp["target"], sp["label"], *sp["dead"]], dtype=np.float64)
    for name in ("sub", "target"):
        out[f"{name}_onehot"] = np.eye(K)[sp[name]]
    out["keep_onehot"] = np.eye(K)[sp["keep"]].sum(0)
    out["merged_onehot"] = np.eye(K)[sp["merged"]].sum(0)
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
                raise ValueError("practice id must be an integer in 0..199")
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
            "calibration": {"cell": CELL, "gates": {"relative": REL, "floor": FLOOR}, "primary_gates": prim["meta"]["gates"],
                            "rank": RANK, "oracle": ORACLE, "pair_filter": [PAIR_MIN, CROSS_MIN],
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, witnesses=True):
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
        wit = privileged_witnesses(inst) if witnesses else {}
        pick = lambda v: {x: v[x] for x in ("edit", "sibling", "rest", "success", "borderline")}
        G = gates(inst)
        key = lambda v: min(v["edit"] / G["edit"], v["sibling"] / G["sibling"], v["rest"] / G["rest"])
        bk = max(bl, key=lambda k: key(bl[k]))
        fam = {}
        for k, v in bl.items():
            f = k.split("_")[0]
            if f not in fam or key(v) > key(fam[f][1]):
                fam[f] = (k, v)
        row = {"seed": int(s), "draw": raw["meta"]["draw"], "source_acc_merged": raw["meta"]["source_test_acc_merged_labels"],
               "n_test": raw["meta"]["n_test"], "reference": pick(ref),
               "any_baseline_success": any(v["success"] for v in bl.values()),
               "best_baseline": bk, "best_baseline_metrics": pick(bl[bk]),
               "gates": G, "best_baseline_gate_ratio": round(key(bl[bk]), 4),
               "family_best": {f: [k, pick(v)] for f, (k, v) in fam.items()},
               "function_level": fl, "witnesses": {k: pick(v) for k, v in wit.items()},
               "n_baselines": len(bl), "seconds": round(time.time() - t0, 1),
               "baseline_seconds": raw["meta"].get("baseline_seconds")}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gates": {"relative": REL, "floor": FLOOR}, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows)}
