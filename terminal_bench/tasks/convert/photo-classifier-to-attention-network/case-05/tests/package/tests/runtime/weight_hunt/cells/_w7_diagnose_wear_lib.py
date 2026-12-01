"""Build-side machinery for the web7 cell w7_diagnose_wear (torch; never imported by evaluate()).

Port of _w6_diagnose_fmnist_lib to the hidden wearable data (data_hunt/wearables/wearables.npz).
Task data per instance: NP persons drawn from the 67 (instance seed); x = 96-vector (48 heart-rate bins (bpm-70)/15,
48 step bins log1p(steps)/3, one 4-hour window); label = which of the NP persons. split 0 = training side (per person:
last VAL_FRAC of its split-0 days -> validation, of which N_PRACTICE windows become practice inputs), split 1 = grading.
Network: ReLU MLP 96-12-256-256-NP (12-unit input bottleneck, wide head).
Corruption: K=3 bottleneck units get their incoming row W1[j,:] and bias b1[j] overwritten by the incoming row + bias of a
bottleneck unit of an independently trained donor network (same architecture, same persons/data, other seed); everything
else untouched. Replacements pass the data-free plausibility filters of the source cell (row norm, bias, nearest-row
cosine, row-norm x outgoing-norm inside the host's [q10,q90]; linearised template consistency >= host q20) and each
costs >= DMG_MIN accuracy on the training windows.
Oracle (privileged, hidden training windows): singleton repair gains -> top-8 -> all 3-subsets repaired by a short batched
Adam fit -> best set by validation CE -> full Adam repair of the flagged rows.
"""
from __future__ import annotations

import itertools
import math
import time
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parents[2] / "data_hunt" / "wearables" / "wearables.npz"
D_IN, H1, HW, K = 96, 12, 256, 3
NP = 40                       # persons (classes) per instance
N_DONORS = 8
TRAIN = dict(epochs=30, lr=1e-3, batch=128)
VAL_FRAC = 0.15
N_PRACTICE = 200
DMG_MIN = 0.05                # each replacement alone must cost >= 5 pp accuracy on the training windows
PLAUS_Q = (0.10, 0.90)
CONS_Q = 0.20
NN_Q = 1.0                    # nearest-row cosine of a replacement <= the host's max (donor rows often duplicate host units)
N_CAND = 8
SHORT = dict(steps=400, lr=5e-3, bs=256)
FULL = dict(epochs=25, lr=3e-3, bs=128)
N_SWAP_FULL = 8
ADMIT_REF_PP = -0.5
ADMIT_WRONG_PP = -2.5
THREADS = 1
KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")

_RAW = {}


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def raw():
    if not _RAW:
        z = np.load(DATA_PATH)
        for k in z.files:
            _RAW[k] = z[k]
    return _RAW


def make_data(seed, n_persons=NP):
    """Per-instance task data: person subset, train / val / practice / test (split 1) windows."""
    r = raw()
    rng = np.random.default_rng(seed)
    pers = np.sort(rng.choice(int(r["person"].max()) + 1, n_persons, replace=False))
    out = {k: [] for k in ("train_X", "train_y", "val_X", "val_y", "test_X", "test_y")}
    for c, p in enumerate(pers):
        m = r["person"] == p
        x, d, s = r["x"][m], r["day"][m], r["split"][m]
        x0, d0 = x[s == 0], d[s == 0]
        cut = np.quantile(d0, 1 - VAL_FRAC)
        out["train_X"].append(x0[d0 <= cut]); out["train_y"].append(np.full((d0 <= cut).sum(), c))
        out["val_X"].append(x0[d0 > cut]); out["val_y"].append(np.full((d0 > cut).sum(), c))
        out["test_X"].append(x[s == 1]); out["test_y"].append(np.full((s == 1).sum(), c))
    D = {k: np.concatenate(v).astype(np.float32 if k.endswith("X") else np.int64) for k, v in out.items()}
    i = rng.permutation(len(D["val_X"]))
    pr, va = i[:N_PRACTICE], np.sort(i[N_PRACTICE:])
    D["practice_X"] = D["val_X"][pr]
    D["val_X"], D["val_y"] = D["val_X"][va], D["val_y"][va]
    D["persons"] = pers
    return D


# ----------------------------------------------------------------------------------------------- numpy network
def h1f(P, X):
    return np.maximum(np.asarray(X, np.float64) @ P["W1"].T + P["b1"], 0.0)


def head(P, h1):
    h2 = np.maximum(h1 @ P["W2"].T + P["b2"], 0.0)
    return np.maximum(h2 @ P["W3"].T + P["b3"], 0.0) @ P["W4"].T + P["b4"]


def logits(P, X):
    return head(P, h1f(P, X))


def acc(P, X, y):
    return float((logits(P, X).argmax(1) == y).mean())


def ce_np(L, y):
    L = L - L.max(1, keepdims=True)
    return float((np.log(np.exp(L).sum(1)) - L[np.arange(len(y)), y]).mean())


# ----------------------------------------------------------------------------------------------- training
def train_net(seed, D):
    torch = _torch()
    torch.manual_seed(int(seed))
    nc = int(D["train_y"].max()) + 1
    Ls = [torch.nn.Linear(D_IN, H1), torch.nn.Linear(H1, HW), torch.nn.Linear(HW, HW), torch.nn.Linear(HW, nc)]
    opt = torch.optim.Adam([p for L in Ls for p in L.parameters()], TRAIN["lr"])
    X, y = torch.tensor(D["train_X"]), torch.tensor(D["train_y"])
    f = lambda x: Ls[3](torch.relu(Ls[2](torch.relu(Ls[1](torch.relu(Ls[0](x)))))))
    for _ in range(TRAIN["epochs"]):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), TRAIN["batch"]):
            b = perm[i:i + TRAIN["batch"]]
            loss = torch.nn.functional.cross_entropy(f(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    g = lambda t: t.detach().numpy().astype(np.float64)
    out = {}
    for i, L in enumerate(Ls):
        out[f"W{i + 1}"], out[f"b{i + 1}"] = g(L.weight), g(L.bias)
    return out


# ----------------------------------------------------------------------------------------------- data-free statistics
def vote(P, gate=0.5):
    """Linearised outgoing vote profile of every bottleneck unit: [NC, H1]."""
    return P["W4"] @ (gate * P["W3"]) @ (gate * P["W2"])


def consistency(P, gate=0.5):
    V = vote(P, gate)
    T_all = V @ P["W1"]
    out = []
    for j in range(P["W1"].shape[0]):
        p = (T_all - np.outer(V[:, j], P["W1"][j])) @ P["W1"][j]
        c = V[:, j]
        p, c = p - p.mean(), c - c.mean()
        out.append(float(p @ c / (np.linalg.norm(p) * np.linalg.norm(c) + 1e-12)))
    return np.array(out)


def nn_cos(W):
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    G = Wn @ Wn.T
    np.fill_diagonal(G, -1.0)
    return G.max(1)


def row_tv(W):
    a, b = W[:, :48], W[:, 48:]
    tv = np.abs(np.diff(a, axis=1)).sum(1) + np.abs(np.diff(b, axis=1)).sum(1)
    return tv / np.linalg.norm(W, axis=1)


def hr_step_balance(W):
    return np.linalg.norm(W[:, :48], axis=1) / (np.linalg.norm(W[:, 48:], axis=1) + 1e-12)


def kurtosis(W):
    c = W - W.mean(1, keepdims=True)
    return (c ** 4).mean(1) / (c ** 2).mean(1) ** 2


def zabs(v):
    v = np.asarray(v, np.float64)
    return np.abs((v - v.mean()) / (v.std() + 1e-12))


# ----------------------------------------------------------------------------------------------- corruption
def corrupt(host, donors, rng, Xs, ys, used=None):
    used = set() if used is None else used
    W1, b1 = host["W1"], host["b1"]
    rn = np.linalg.norm(W1, axis=1)
    cn = np.linalg.norm(host["W2"], axis=0)
    q = lambda v, a: float(np.quantile(v, a))
    ch = consistency(host)
    nnh = nn_cos(W1)
    pool_W = np.concatenate([d["W1"] for d in donors])
    pool_b = np.concatenate([d["b1"] for d in donors])
    prn = np.linalg.norm(pool_W, axis=1)
    pn = pool_W / prn[:, None]
    Zp = np.maximum(np.asarray(Xs, np.float64) @ pool_W.T + pool_b, 0.0)
    C = {k: v.copy() for k, v in host.items()}
    S, prov = [], []
    for c in rng.permutation(H1):
        if len(S) == K:
            break
        hc = h1f(C, Xs)
        a_cur = float((head(C, hc).argmax(1) == ys).mean())
        Wn_other = np.delete(C["W1"], c, 0)
        Wn_other = Wn_other / np.linalg.norm(Wn_other, axis=1, keepdims=True)
        nnp = (pn @ Wn_other.T).max(1)
        scale = prn * cn[c]
        plaus = ((prn >= q(rn, PLAUS_Q[0])) & (prn <= q(rn, PLAUS_Q[1])) & (pool_b >= q(b1, PLAUS_Q[0]))
                 & (pool_b <= q(b1, PLAUS_Q[1])) & (nnp <= q(nnh, NN_Q))
                 & (scale >= q(rn * cn, PLAUS_Q[0])) & (scale <= q(rn * cn, PLAUS_Q[1])))
        good = []
        for u in np.where(plaus)[0]:
            if int(u) in used:
                continue
            hh = hc.copy()
            hh[:, c] = Zp[:, u]
            dmg = a_cur - float((head(C, hh).argmax(1) == ys).mean())
            if dmg < DMG_MIN:
                continue
            Q = dict(C, W1=C["W1"].copy(), b1=C["b1"].copy())
            Q["W1"][c], Q["b1"][c] = pool_W[u], pool_b[u]
            cs = consistency(Q)[c]
            if cs >= q(ch, CONS_Q):
                good.append((int(u), dmg, float(cs)))
        if not good:
            continue
        u, dmg, cs = good[int(rng.integers(len(good)))]
        used.add(u)
        C["W1"][c], C["b1"][c] = pool_W[u], pool_b[u]
        S.append(int(c))
        prov.append({"unit": int(c), "donor": int(u // H1), "donor_unit": int(u % H1), "standalone_damage": round(dmg, 4),
                     "consistency": round(cs, 4), "n_candidates": len(good)})
    return C, sorted(S), prov


# ----------------------------------------------------------------------------------------------- batched repairs
def _tens(P):
    torch = _torch()
    return {k: torch.tensor(np.asarray(P[k]), dtype=torch.float32) for k in KEYS}


def _tail(T, h2pre):
    torch = _torch()
    return torch.relu(torch.relu(h2pre) @ T["W3"].T + T["b3"]) @ T["W4"].T + T["b4"]


def batched_short_repair(P, sets, X, y, Xv, yv, init="rand", seed=0, steps=None, lr=None, bs=None):
    torch = _torch()
    steps = SHORT["steps"] if steps is None else steps
    lr = SHORT["lr"] if lr is None else lr
    bs = SHORT["bs"] if bs is None else bs
    g = torch.Generator().manual_seed(int(seed))
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    T = _tens(P)
    St = torch.tensor(np.asarray(sets, np.int64))
    n, k = St.shape
    keep = torch.ones(n, H1)
    keep[torch.arange(n)[:, None], St] = 0.0
    Xt, yt, Xvt, yvt = f(X), torch.tensor(np.asarray(y)), f(Xv), torch.tensor(np.asarray(yv))
    Hh = torch.relu(Xt @ T["W1"].T + T["b1"])
    Hv = torch.relu(Xvt @ T["W1"].T + T["b1"])
    W2S = T["W2"].T[St]                              # n, k, HW
    if init == "rand":
        Wp = torch.nn.Parameter(torch.randn(n, k, D_IN, generator=g) * 0.1)
        bp = torch.nn.Parameter(torch.zeros(n, k))
    else:
        Wp = torch.nn.Parameter(T["W1"][St].clone())
        bp = torch.nn.Parameter(T["b1"][St].clone())
    opt = torch.optim.Adam([Wp, bp], lr)

    def out(Hb, Xb):
        pre = (Hb[None] * keep[:, None, :]) @ T["W2"].T + T["b2"]
        z = torch.relu(torch.einsum("bd,nkd->nbk", Xb, Wp) + bp[:, None, :])
        return _tail(T, pre + torch.bmm(z, W2S))

    for _ in range(steps):
        i = torch.randint(0, len(Xt), (bs,), generator=g)
        L = out(Hh[i], Xt[i])
        loss = torch.nn.functional.cross_entropy(L.reshape(-1, L.shape[-1]), yt[i].repeat(n), reduction="sum") / bs
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        ces, accs = [], []
        for s in range(0, len(Xvt), 1000):
            L = out(Hv[s:s + 1000], Xvt[s:s + 1000])
            yy = yvt[s:s + 1000]
            lp = torch.log_softmax(L, -1)
            ces.append(-lp.gather(2, yy[None, :, None].expand(n, -1, 1)).squeeze(2).sum(1))
            accs.append((L.argmax(-1) == yy[None]).float().sum(1))
        ce = (torch.stack(ces).sum(0) / len(Xvt)).numpy().astype(np.float64)
        ac = (torch.stack(accs).sum(0) / len(Xvt)).numpy().astype(np.float64)
    return ce, ac, Wp.detach().numpy().astype(np.float64), bp.detach().numpy().astype(np.float64)


def singleton_gains(P, X, y, Xv, yv):
    base = ce_np(logits(P, Xv), yv)
    ce, _, _, _ = batched_short_repair(P, [[j] for j in range(H1)], X, y, Xv, yv, init="cur", seed=1)
    return base - ce


def set_search(P, X, y, Xv, yv, n_cand=N_CAND, seed=0):
    gains = singleton_gains(P, X, y, Xv, yv)
    cand = sorted(np.argsort(-gains)[:n_cand].tolist())
    sets = [list(s) for s in itertools.combinations(cand, K)]
    best = None
    for i, init in enumerate(("rand", "cur")):
        ce, ac, W, b = batched_short_repair(P, sets, X, y, Xv, yv, init=init, seed=seed + 7 * i)
        if best is None:
            best = [ce, ac, W, b]
        else:
            m = ce < best[0]
            best[0] = np.where(m, ce, best[0])
            best[1] = np.where(m, ac, best[1])
            best[2][m], best[3][m] = W[m], b[m]
    order = np.argsort(best[0])
    ranked = [{"set": sets[o], "val_ce": float(best[0][o]), "val_acc": float(best[1][o])} for o in order]
    top = order[0]
    return {"gains": gains.tolist(), "candidates": cand, "ranked": ranked,
            "best_set": sets[top], "best_rows": (best[2][top], best[3][top])}


def full_repair(P, S, X, y, Xv, yv, seed=0, epochs=None, inits=("rand", "cur")):
    torch = _torch()
    epochs = FULL["epochs"] if epochs is None else epochs
    best = None
    T = _tens(P)
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    Sl = list(S)
    keep = torch.ones(H1)
    keep[Sl] = 0.0
    Xt, yt = f(X), torch.tensor(np.asarray(y))
    pre = (torch.relu(Xt @ T["W1"].T + T["b1"]) * keep) @ T["W2"].T + T["b2"]
    W2S = T["W2"][:, Sl]
    for k_init, init in enumerate(inits):
        g = torch.Generator().manual_seed(int(seed) + 101 * k_init)
        if init == "rand":
            Wp = torch.nn.Parameter(torch.randn(len(Sl), D_IN, generator=g) * 0.1)
            bp = torch.nn.Parameter(torch.zeros(len(Sl)))
        else:
            Wp = torch.nn.Parameter(T["W1"][Sl].clone())
            bp = torch.nn.Parameter(T["b1"][Sl].clone())
        opt = torch.optim.Adam([Wp, bp], FULL["lr"])
        nb = math.ceil(len(Xt) / FULL["bs"])
        total = epochs * nb
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
        for _ in range(epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), FULL["bs"]):
                b = perm[i:i + FULL["bs"]]
                L = _tail(T, pre[b] + torch.relu(Xt[b] @ Wp.T + bp) @ W2S.T)
                loss = torch.nn.functional.cross_entropy(L, yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        Q = {k: v.copy() for k, v in P.items()}
        Q["W1"][Sl] = Wp.detach().numpy().astype(np.float64)
        Q["b1"][Sl] = bp.detach().numpy().astype(np.float64)
        va = acc(Q, Xv, yv)
        if best is None or va > best[0]:
            best = (va, Q, init)
    return best[1], {"val_acc": best[0], "init": best[2]}


# ----------------------------------------------------------------------------------------------- synthetic inputs
def _ar1(rng, n, T, rho):
    e = rng.standard_normal((n, T))
    out = np.empty((n, T))
    out[:, 0] = e[:, 0]
    s = math.sqrt(1 - rho ** 2)
    for t in range(1, T):
        out[:, t] = rho * out[:, t - 1] + s * e[:, t]
    return out


def proxies(rng, n=2048, W1=None):
    """Data-free wearable-like generators (in the task's standardised space)."""
    t = np.arange(48) / 12.0                                     # hours into the window
    out = {"iso": rng.standard_normal((n, D_IN))}
    # (1) circadian HR curve + AR(1) noise, sparse steps
    start = rng.choice([0, 4, 8, 12, 16, 20], n)[:, None]
    clock = (start + t[None]) % 24
    rest = rng.uniform(52, 80, (n, 1))
    amp = rng.uniform(5, 20, (n, 1))
    hr = rest + amp * np.clip(np.sin((clock - 7) / 24 * 2 * np.pi), -0.6, 1) + rng.uniform(2, 6, (n, 1)) * _ar1(rng, n, 48, 0.85)
    steps = np.where(rng.random((n, 48)) < 0.25 * (np.sin((clock - 7) / 24 * 2 * np.pi) > -0.2), rng.gamma(1.5, 120, (n, 48)), 0)
    out["circadian_ar1"] = np.concatenate([(hr - 70) / 15, np.log1p(steps) / 3], 1)
    # (2) step bursts with HR coupling (exponential response)
    burst = (rng.random((n, 48)) < rng.uniform(0.03, 0.3, (n, 1))) * rng.gamma(2.0, 200, (n, 48))
    burst = np.clip(burst, 0, 1500)
    resp = np.zeros((n, 48))
    acc_ = np.zeros(n)
    for k in range(48):
        acc_ = 0.6 * acc_ + burst[:, k] / 40.0
        resp[:, k] = acc_
    hr2 = rng.uniform(55, 85, (n, 1)) + np.minimum(resp, 60) + 3 * _ar1(rng, n, 48, 0.8)
    out["steps_hr_coupled"] = np.concatenate([(hr2 - 70) / 15, np.log1p(burst) / 3], 1)
    # (3) resting / active mixture (sleep segments, active segments)
    seg = np.cumsum(rng.random((n, 48)) < 0.08, 1) % 2
    state = np.where(rng.random((n, 1)) < 0.5, seg, 1 - seg)
    hr3 = np.where(state == 1, rng.uniform(80, 110, (n, 1)), rng.uniform(50, 68, (n, 1))) + 3 * _ar1(rng, n, 48, 0.9)
    st3 = np.where(state == 1, rng.gamma(2.0, 150, (n, 48)), (rng.random((n, 48)) < 0.05) * rng.gamma(1.0, 30, (n, 48)))
    out["rest_active_mix"] = np.concatenate([(hr3 - 70) / 15, np.log1p(st3) / 3], 1)
    # (4) Gaussian matched to the first-layer weights (row-space covariance + positive step means)
    if W1 is not None:
        Wc = W1 - W1.mean(0, keepdims=True)
        cov = np.eye(D_IN) * 0.5 + Wc.T @ Wc / (np.linalg.norm(Wc) ** 2 / D_IN + 1e-12) / H1
        mu = np.concatenate([np.full(48, 0.3), np.full(48, 0.45)])
        Lc = np.linalg.cholesky(cov + 1e-6 * np.eye(D_IN))
        out["gauss_W1_matched"] = mu + rng.standard_normal((n, D_IN)) @ Lc.T
    return out


def dreams(P, rng, per=40, steps=300, lam=0.02):
    """Class-conditional model-inversion windows: wearable-like starts pushed towards log p(c|x), L2 pull to the start,
    step bins kept >= 0."""
    torch = _torch()
    torch.manual_seed(int(rng.integers(1 << 30)))
    T = _tens(P)
    nc = P["W4"].shape[0]
    y = torch.arange(nc).repeat_interleave(per)
    pr = proxies(rng, nc * per)
    mix = np.concatenate([pr["circadian_ar1"], pr["steps_hr_coupled"], pr["rest_active_mix"]])
    x0 = torch.tensor(mix[rng.permutation(len(mix))[: nc * per]], dtype=torch.float32)
    x = torch.nn.Parameter(x0.clone())
    opt = torch.optim.Adam([x], 0.05)
    for _ in range(steps):
        L = _tail(T, torch.relu(x @ T["W1"].T + T["b1"]) @ T["W2"].T + T["b2"])
        loss = torch.nn.functional.cross_entropy(L, y) + lam * ((x - x0) ** 2).sum(1).mean() / 10
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x[:, 48:].clamp_(0, 3)
            x[:, :48].clamp_(-3, 6)
    return x.detach().numpy().astype(np.float64), y.numpy()


def ablation_ce(P, X, y):
    h = h1f(P, X)
    c0 = ce_np(head(P, h), y)
    out = []
    for j in range(h.shape[1]):
        hh = h.copy()
        hh[:, j] = 0.0
        out.append(ce_np(head(P, hh), y) - c0)
    return np.array(out)


def topk(score_low_is_suspicious):
    return sorted(np.argsort(np.asarray(score_low_is_suspicious) + np.arange(H1) * 1e-12)[:K].tolist())


def _entropy(L):
    L = L - L.max(1, keepdims=True)
    p = np.exp(L) / np.exp(L).sum(1, keepdims=True)
    return float(-(p * (L - np.log(np.exp(L).sum(1, keepdims=True)))).sum(1).mean())


def _skew_score(C, Lpred):
    nc = C["W4"].shape[0]
    skew = np.bincount(np.asarray(Lpred).argmax(1), minlength=nc) / len(Lpred) - 1.0 / nc
    V = vote(C)
    V = V - V.mean(0, keepdims=True)
    return -(skew @ V) / (np.linalg.norm(V, axis=0) + 1e-12)


def datafree_localisations(C, practice_logits, seed):
    rng = np.random.default_rng(seed)
    W1, b1 = C["W1"], C["b1"]
    rn = np.linalg.norm(W1, axis=1)
    cn = np.linalg.norm(C["W2"], axis=0)
    out = {
        "rownorm_outlier": topk(-zabs(rn)), "bias_outlier": topk(-zabs(b1)), "nearest_row_cos_high": topk(-nn_cos(W1)),
        "smoothness_outlier": topk(-zabs(row_tv(W1))), "kurtosis_outlier": topk(-zabs(kurtosis(W1))),
        "hr_step_balance_outlier": topk(-zabs(np.log(hr_step_balance(W1)))),
        "scale_outlier": topk(-zabs(np.log(rn * cn))), "template_consistency_low": topk(consistency(C)),
        "template_consistency_low_gate1": topk(consistency(C, 1.0)),
    }
    T = vote(C) @ (0.5 * W1)
    for name, X in proxies(rng, W1=W1).items():
        out[f"ablation_{name}_templ_labels"] = topk(ablation_ce(C, X, (X @ T.T).argmax(1)))
        h = h1f(C, X)
        e0 = _entropy(head(C, h))
        sc = []
        for j in range(H1):
            hh = h.copy()
            hh[:, j] = 0.0
            sc.append(_entropy(head(C, hh)) - e0)
        out[f"ablation_{name}_entropy"] = topk(sc)
        out[f"prediction_skew_{name}"] = topk(_skew_score(C, logits(C, X)))
    xd, yd = dreams(C, rng)
    out["ablation_dreams"] = topk(ablation_ce(C, xd, yd))
    if practice_logits is not None:
        out["practice_prediction_skew"] = topk(_skew_score(C, practice_logits))
    return out, (xd, yd)


def synthetic_set_search(C, xd, yd, seed):
    idx = np.random.default_rng(seed).permutation(len(xd))
    a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
    r = set_search(C, xd[a], yd[a], xd[b], yd[b], seed=seed)
    S = r["best_set"]
    Q = {k: v.copy() for k, v in C.items()}
    Q["W1"][S], Q["b1"][S] = r["best_rows"]
    return S, Q


def as_solution(P, S):
    m = np.zeros(H1)
    m[list(S)] = 1.0
    return {"corrupt_mask": m, "W1": P["W1"].copy(), "b1": P["b1"].copy()}


def zero_rows(C, S):
    Q = {k: v.copy() for k, v in C.items()}
    Q["W1"][list(S)] = 0.0
    Q["b1"][list(S)] = 0.0
    return Q


# ----------------------------------------------------------------------------------------------- one instance
def build_instance(inst_seed, derive, log=print, max_hosts=10, draws_per_host=3):
    D = make_data(derive("persons", inst_seed))
    Xtr, ytr, Xv, yv = D["train_X"], D["train_y"], D["val_X"], D["val_y"]
    tries = []
    t0 = time.time()
    for hrep in range(max_hosts):
        hs = derive("host", inst_seed, hrep)
        host = train_net(hs, D)
        donor_seeds = [derive("donor", hs, i) for i in range(N_DONORS)]
        donors = [train_net(s, D) for s in donor_seeds]
        h_val = acc(host, Xv, yv)
        for drep in range(draws_per_host):
            rng = np.random.default_rng(derive("corrupt", hs, drep))
            C, S, prov = corrupt(host, donors, rng, Xtr, ytr)
            rec = {"host_seed": hs, "draw": drep, "S": S, "provenance": prov}
            if len(S) < K:
                rec["reject"] = "not enough damaging plausible replacements"
                tries.append(rec)
                log(f"  reject {rec}")
                if len(S) <= 1:
                    break
                continue
            ss = set_search(C, Xtr, ytr, Xv, yv, seed=derive("search", hs, drep) % 1000)
            rec["oracle_set"] = ss["best_set"]
            rec["ranked_top5"] = ss["ranked"][:5]
            rec["candidates"] = ss["candidates"]
            if ss["best_set"] != S:
                rec["reject"] = "oracle set search not exact"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            R, rinfo = full_repair(C, S, Xtr, ytr, Xv, yv, seed=derive("repair", hs, drep) % 100000)
            rec["oracle_val_pp"] = round(100 * (rinfo["val_acc"] - h_val), 3)
            if rec["oracle_val_pp"] < ADMIT_REF_PP:
                rec["reject"] = "oracle repair below admission level"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            swaps = [sorted([x for x in S if x != c] + [u]) for c in S for u in range(H1) if u not in S]
            sh = None
            for i_init, init in enumerate(("rand", "cur")):
                _, ac, _, _ = batched_short_repair(C, swaps, Xtr, ytr, Xv, yv, init=init, seed=11 + i_init)
                sh = ac if sh is None else np.maximum(sh, ac)
            sh_pp = 100 * (sh - h_val)
            rec["swap_short_max_val_pp"] = round(float(sh_pp.max()), 3)
            if sh_pp.max() > ADMIT_WRONG_PP + 1.0:
                rec["reject"] = "a single swap is repairable (short fit)"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            wsets = [swaps[i] for i in np.argsort(-sh_pp)[:N_SWAP_FULL]]
            wsets += [w["set"] for w in ss["ranked"][1:4] if w["set"] not in wsets]
            wrong = []
            for ws in wsets:
                Rw, winfo = full_repair(C, ws, Xtr, ytr, Xv, yv, seed=derive("wrongrepair", hs, drep, str(ws)) % 100000)
                wrong.append({"set": ws, "val_pp": round(100 * (winfo["val_acc"] - h_val), 3), "params": Rw})
            wrong.sort(key=lambda w: -w["val_pp"])
            rec["n_wrong_sets_checked"] = len(wrong)
            rec["wrong_val_pp"] = [(w["set"], w["val_pp"]) for w in wrong[:4]]
            wrong = wrong[:3]
            if max(w["val_pp"] for w in wrong) > ADMIT_WRONG_PP:
                rec["reject"] = "admission margins"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            tries.append(rec)
            log(f"  accept {json_short(rec)} ({time.time() - t0:.0f}s)")
            return {"data": D, "host": host, "corrupted": C, "S": S, "reference": R, "reference_info": rinfo,
                    "search": ss, "wrong_repairs": wrong, "tries": tries, "host_seed": hs, "donor_seeds": donor_seeds,
                    "healthy_val_acc": h_val, "corrupted_val_acc": acc(C, Xv, yv), "seconds": round(time.time() - t0, 1)}
    raise RuntimeError(f"no admissible corruption after {len(tries)} draws: {[t.get('reject') for t in tries]}")


def json_short(rec):
    return {k: v for k, v in rec.items() if k not in ("ranked_top5", "provenance")}
