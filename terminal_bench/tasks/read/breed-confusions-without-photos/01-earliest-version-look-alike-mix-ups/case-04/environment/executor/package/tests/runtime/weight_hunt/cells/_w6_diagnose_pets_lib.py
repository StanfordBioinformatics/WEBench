"""Build-side machinery for the web6 cell w6_diagnose_pets (torch; never imported by evaluate()). Port of
_w6_diagnose_fmnist_lib to natural photographs of 10 animal breeds (28x28 grayscale; see _w6_rdpets_data):
identical network, training recipe, corruption mechanism, oracle and admission logic; only the data (per-instance
breeds, private splits) and the calibrated numbers (DMG_MIN, ADMIT_*) differ.

Network: MLP 784-12-64-10, ReLU after layers 1 and 2 (12-unit bottleneck).
Corruption: K=3 bottleneck units get their incoming row W1[j,:] and bias b1[j] overwritten by the incoming row + bias
of a bottleneck unit of an independently trained donor network (same architecture, same data, other seed); W2, b2, W3,
b3 untouched. Replacements must pass data-free plausibility filters (row norm, bias, nearest-row cosine, row-norm x
outgoing-norm, linearised template consistency, all inside the host's own [q10,q90] / >= q20 ranges) and must each cost
>= DMG_MIN accuracy on real training images (so the corruption matters).
Oracle (privileged, uses the hidden training split): singleton repair gains -> top-8 candidates -> all 3-subsets
repaired by a short batched Adam fit on real images -> best set (by validation CE) -> full Adam repair of the flagged rows.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np

from . import _w6_rdpets_data as PD

FM_MEAN, FM_STD = PD.MEAN, PD.STD          # names kept from the source lib (pixel standardisation constants)

D_IN, H1, H2, NC, K = 784, 12, 64, 10, 3
N_DONORS = 8
TRAIN = dict(epochs=10, lr=1e-3, batch=128)
N_VAL_PER = 30                # per breed, taken from the pool: validation (admission, oracle model selection)
N_SEL = 100000                # training images used for corruption selection / localisation scores
DMG_MIN = 0.10                # each replacement alone must cost >= 10 pp accuracy on the selection images
PLAUS_Q = (0.10, 0.90)
CONS_Q = 0.20
N_CAND = 8                    # oracle: candidate units entering the exhaustive 3-subset search
SHORT = dict(steps=300, lr=5e-3, bs=256)
FULL = dict(epochs=4, lr=3e-3, bs=256)
N_SWAP_FULL = 8               # swaps (ranked by a short real-data fit) that get the full repair at admission
ADMIT_REF_PP = -0.5           # oracle repair on validation must be >= healthy - 0.5 pp
ADMIT_WRONG_PP = -2.75        # every wrong set checked (full real-data repair) must stay <= healthy - 2.75 pp on validation
THREADS = 2

_DATA = {}
_KEY = {}


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def set_task(breeds):
    """Select the instance's 10 breeds: train / val (from the pools), practice (reserve, shuffled), test."""
    breeds = [int(b) for b in breeds]
    if _KEY.get("breeds") == breeds:
        return _DATA
    d = PD.load()
    pi, py = PD.split_for(breeds, "pool")
    rng = np.random.default_rng(PD.seed_of("rdpets-diag-val", *breeds))
    va = np.zeros(len(pi), bool)
    for c in range(len(breeds)):
        ic = np.where(py == c)[0]
        va[rng.choice(ic, N_VAL_PER, replace=False)] = True
    ri, ry = PD.split_for(breeds, "reserve")
    pp = rng.permutation(len(ri))
    ti, ty = PD.split_for(breeds, "test")
    _DATA.clear()
    for k, ix, yy in (("train", pi[~va], py[~va]), ("val", pi[va], py[va]), ("practice", ri[pp], ry[pp]), ("test", ti, ty)):
        _DATA[k + "_X"], _DATA[k + "_y"] = d["X"][ix].astype(np.float32), yy.astype(np.int64)
    _KEY["breeds"] = breeds
    return _DATA


def data():
    if not _DATA:
        raise RuntimeError("set_task(breeds) first")
    return _DATA


# ----------------------------------------------------------------------------------------------- numpy network
def h1f(P, X):
    return np.maximum(np.asarray(X, np.float64) @ P["W1"].T + P["b1"], 0.0)


def head(P, h1):
    return np.maximum(h1 @ P["W2"].T + P["b2"], 0.0) @ P["W3"].T + P["b3"]


def logits(P, X):
    return head(P, h1f(P, X))


def acc(P, X, y):
    return float((logits(P, X).argmax(1) == y).mean())


def ce_np(L, y):
    L = L - L.max(1, keepdims=True)
    return float((np.log(np.exp(L).sum(1)) - L[np.arange(len(y)), y]).mean())


# ----------------------------------------------------------------------------------------------- training
def train_net(seed):
    torch = _torch()
    torch.manual_seed(int(seed))
    dd = data()
    L1, L2, L3 = torch.nn.Linear(D_IN, H1), torch.nn.Linear(H1, H2), torch.nn.Linear(H2, NC)
    opt = torch.optim.Adam([p for L in (L1, L2, L3) for p in L.parameters()], TRAIN["lr"])
    X, y = torch.tensor(dd["train_X"]), torch.tensor(dd["train_y"])
    for _ in range(TRAIN["epochs"]):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), TRAIN["batch"]):
            b = perm[i:i + TRAIN["batch"]]
            loss = torch.nn.functional.cross_entropy(L3(torch.relu(L2(torch.relu(L1(X[b]))))), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    g = lambda t: t.detach().numpy().astype(np.float64)
    return {"W1": g(L1.weight), "b1": g(L1.bias), "W2": g(L2.weight), "b2": g(L2.bias), "W3": g(L3.weight), "b3": g(L3.bias)}


# ----------------------------------------------------------------------------------------------- data-free statistics
def consistency(P, gate=0.5):
    """Linearised template consistency of every bottleneck unit: cosine between its outgoing vote profile
    V_j = W3 (gate W2[:, j]) and the class profile its incoming row gets from the other units' templates."""
    V = P["W3"] @ (gate * P["W2"])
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
    img = W.reshape(len(W), 28, 28)
    tv = np.abs(np.diff(img, axis=1)).sum((1, 2)) + np.abs(np.diff(img, axis=2)).sum((1, 2))
    return tv / np.linalg.norm(W, axis=1)


def kurtosis(W):
    c = W - W.mean(1, keepdims=True)
    return (c ** 4).mean(1) / (c ** 2).mean(1) ** 2


def zabs(v):
    v = np.asarray(v, np.float64)
    return np.abs((v - v.mean()) / (v.std() + 1e-12))


# ----------------------------------------------------------------------------------------------- corruption
def corrupt(host, donors, rng, Xs, ys, used=None):
    """Sequential selection over a random order of bottleneck units. Returns corrupted copy, sorted S, provenance."""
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
                 & (pool_b <= q(b1, PLAUS_Q[1])) & (nnp <= q(nnh, PLAUS_Q[1]))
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
def batched_short_repair(P, sets, X, y, Xv, yv, init="rand", seed=0, steps=None, lr=None, bs=None):
    """Independent short Adam fits (one per set; flagged rows free, everything else frozen) run in one batch.
    Returns val CE (n,), val acc (n,), rows W (n,k,784), b (n,k)."""
    torch = _torch()
    steps = SHORT["steps"] if steps is None else steps
    lr = SHORT["lr"] if lr is None else lr
    bs = SHORT["bs"] if bs is None else bs
    g = torch.Generator().manual_seed(int(seed))
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    W1, b1, W2, b2, W3, b3 = (f(P[k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    St = torch.tensor(np.asarray(sets, np.int64))
    n, k = St.shape
    keep = torch.ones(n, W1.shape[0])
    keep[torch.arange(n)[:, None], St] = 0.0
    Xt, yt, Xvt, yvt = f(X), torch.tensor(np.asarray(y)), f(Xv), torch.tensor(np.asarray(yv))
    Hh = torch.relu(Xt @ W1.T + b1)
    Hv = torch.relu(Xvt @ W1.T + b1)
    W2S = W2.T[St]                                   # n, k, 64
    if init == "rand":
        Wp = torch.nn.Parameter(torch.randn(n, k, D_IN, generator=g) * 0.03)
        bp = torch.nn.Parameter(torch.zeros(n, k))
    else:
        Wp = torch.nn.Parameter(W1[St].clone())
        bp = torch.nn.Parameter(b1[St].clone())
    opt = torch.optim.Adam([Wp, bp], lr)

    def out(Hb, Xb):
        pre = (Hb[None] * keep[:, None, :]) @ W2.T + b2              # n, B, 64
        z = torch.relu(torch.einsum("bd,nkd->nbk", Xb, Wp) + bp[:, None, :])
        return torch.relu(pre + torch.bmm(z, W2S)) @ W3.T + b3       # n, B, 10

    for _ in range(steps):
        i = torch.randint(0, len(Xt), (bs,), generator=g)
        L = out(Hh[i], Xt[i])
        loss = torch.nn.functional.cross_entropy(L.reshape(-1, L.shape[-1]), yt[i].repeat(n), reduction="sum") / bs
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        ces, accs = [], []
        for s in range(0, len(Xvt), 2000):
            L = out(Hv[s:s + 2000], Xvt[s:s + 2000])
            yy = yvt[s:s + 2000]
            lp = torch.log_softmax(L, -1)
            ces.append(-lp.gather(2, yy[None, :, None].expand(n, -1, 1)).squeeze(2).sum(1))
            accs.append((L.argmax(-1) == yy[None]).float().sum(1))
        ce = (torch.stack(ces).sum(0) / len(Xvt)).numpy().astype(np.float64)
        ac = (torch.stack(accs).sum(0) / len(Xvt)).numpy().astype(np.float64)
    return ce, ac, Wp.detach().numpy().astype(np.float64), bp.detach().numpy().astype(np.float64)


def singleton_gains(P, X, y, Xv, yv):
    """CE decrease on (Xv,yv) when only unit j's incoming row/bias is refitted (start: its current values)."""
    base = ce_np(logits(P, Xv), yv)
    ce, _, _, _ = batched_short_repair(P, [[j] for j in range(H1)], X, y, Xv, yv, init="cur", seed=1)
    return base - ce


def set_search(P, X, y, Xv, yv, n_cand=N_CAND, seed=0):
    """Privileged oracle localisation with real images: top-n_cand singleton gains, then every K-subset is repaired by
    a short batched fit from two starts; sets ranked by the better validation CE."""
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
    """Adam (cosine lr) on the flagged rows only, all of X, best of the given starts by validation accuracy."""
    torch = _torch()
    epochs = FULL["epochs"] if epochs is None else epochs
    best = None
    for k_init, init in enumerate(inits):
        g = torch.Generator().manual_seed(int(seed) + 101 * k_init)
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        W1, b1, W2, b2, W3, b3 = (f(P[k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
        Sl = list(S)
        keep = torch.ones(W1.shape[0])
        keep[Sl] = 0.0
        Xt, yt = f(X), torch.tensor(np.asarray(y))
        pre = (torch.relu(Xt @ W1.T + b1) * keep) @ W2.T + b2
        W2S = W2[:, Sl]
        if init == "rand":
            Wp = torch.nn.Parameter(torch.randn(len(Sl), D_IN, generator=g) * 0.03)
            bp = torch.nn.Parameter(torch.zeros(len(Sl)))
        else:
            Wp = torch.nn.Parameter(W1[Sl].clone())
            bp = torch.nn.Parameter(b1[Sl].clone())
        opt = torch.optim.Adam([Wp, bp], FULL["lr"])
        nb = math.ceil(len(Xt) / FULL["bs"])
        total = epochs * nb
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
        for _ in range(epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), FULL["bs"]):
                b = perm[i:i + FULL["bs"]]
                L = torch.relu(pre[b] + torch.relu(Xt[b] @ Wp.T + bp) @ W2S.T) @ W3.T + b3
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
def proxies(rng, n=2048):
    yy, xx = np.mgrid[0:28, 0:28]
    idx = np.arange(28)
    Lc = np.linalg.cholesky(0.9 ** np.abs(idx[:, None] - idx[None, :]))
    out = {"iso": rng.standard_normal((n, D_IN)),
           "ar1": np.matmul(np.matmul(Lc, rng.standard_normal((n, 28, 28))), Lc.T).reshape(n, D_IN)}
    bl = []
    for _ in range(n):
        a, b = rng.uniform(5, 13), rng.uniform(5, 13)
        m = (((xx - 13.5) / a) ** 2 + ((yy - 13.5) / b) ** 2) <= 1
        tex = Lc @ rng.standard_normal((28, 28)) @ Lc.T
        img = np.clip(m * (rng.uniform(0.3, 0.9) + 0.15 * tex), 0, 1)
        bl.append(((img - FM_MEAN) / FM_STD).ravel())
    out["blob"] = np.array(bl)
    return out


def dreams(P, rng, per=100, steps=200, lam=0.02):
    """Class-conditional synthetic images: blob/texture starts pushed by Adam towards log p(c|x) of the network P,
    with an L2 pull to the start and the valid pixel range enforced."""
    torch = _torch()
    torch.manual_seed(int(rng.integers(1 << 30)))
    T = {k: torch.tensor(v, dtype=torch.float32) for k, v in P.items()}
    y = torch.arange(NC).repeat_interleave(per)
    x0 = torch.tensor(proxies(rng, NC * per)["blob"], dtype=torch.float32)
    x = torch.nn.Parameter(x0.clone())
    opt = torch.optim.Adam([x], 0.05)
    lo, hi = -FM_MEAN / FM_STD, (1 - FM_MEAN) / FM_STD
    for _ in range(steps):
        L = torch.relu(torch.relu(x @ T["W1"].T + T["b1"]) @ T["W2"].T + T["b2"]) @ T["W3"].T + T["b3"]
        loss = torch.nn.functional.cross_entropy(L, y) + lam * ((x - x0) ** 2).sum(1).mean() / 100
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(lo, hi)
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


def datafree_localisations(C, practice_logits, seed):
    """Agent-computable localisations (weights, synthetic inputs, the 50 forward-budget practice logits)."""
    rng = np.random.default_rng(seed)
    W1, b1 = C["W1"], C["b1"]
    rn = np.linalg.norm(W1, axis=1)
    cn = np.linalg.norm(C["W2"], axis=0)
    out = {
        "rownorm_outlier": topk(-zabs(rn)), "bias_outlier": topk(-zabs(b1)), "nearest_row_cos_high": topk(-nn_cos(W1)),
        "smoothness_outlier": topk(-zabs(row_tv(W1))), "kurtosis_outlier": topk(-zabs(kurtosis(W1))),
        "scale_outlier": topk(-zabs(np.log(rn * cn))), "template_consistency_low": topk(consistency(C)),
        "template_consistency_low_gate1": topk(consistency(C, 1.0)),
    }
    T = C["W3"] @ (0.5 * C["W2"]) @ (0.5 * W1)
    for name, X in proxies(rng).items():
        out[f"ablation_{name}_templ_labels"] = topk(ablation_ce(C, X, (X @ T.T).argmax(1)))
        Ls = logits(C, X)
        ent = lambda L: -(np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)
                          * (L - L.max(1, keepdims=True) - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)))).sum(1).mean()
        h = h1f(C, X)
        e0 = ent(Ls)
        sc = []
        for j in range(H1):
            hh = h.copy()
            hh[:, j] = 0.0
            sc.append(ent(head(C, hh)) - e0)    # ablation that makes predictions more confident = suspicious
        out[f"ablation_{name}_entropy"] = topk(sc)
    xd, yd = dreams(C, rng)
    out["ablation_dreams"] = topk(ablation_ce(C, xd, yd))
    if practice_logits is not None:
        L = np.asarray(practice_logits, np.float64)
        skew = np.bincount(L.argmax(1), minlength=NC) / len(L) - 1.0 / NC
        V = C["W3"] @ (0.5 * C["W2"])
        V = V - V.mean(0, keepdims=True)
        out["practice_prediction_skew"] = topk(-(skew @ V) / (np.linalg.norm(V, axis=0) + 1e-12))
    return out, (xd, yd)


def synthetic_set_search(C, xd, yd, seed):
    """The oracle's algorithm run on synthetic data: dreams split into fit/validation halves."""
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
    """Train host + donors, draw a corruption, run the privileged oracle and the admission checks.
    Returns arrays and metadata (no files written here)."""
    breeds = PD.draw_breeds(np.random.default_rng(derive("breeds", inst_seed)))
    dd = set_task(breeds)
    Xs, ys = dd["train_X"][:N_SEL], dd["train_y"][:N_SEL]
    Xtr, ytr, Xv, yv = dd["train_X"], dd["train_y"], dd["val_X"], dd["val_y"]
    tries = []
    t0 = time.time()
    for hrep in range(max_hosts):
        hs = derive("host", inst_seed, hrep)
        host = train_net(hs)
        donor_seeds = [derive("donor", hs, i) for i in range(N_DONORS)]
        donors = [train_net(s) for s in donor_seeds]
        h_val = acc(host, Xv, yv)
        for drep in range(draws_per_host):
            rng = np.random.default_rng(derive("corrupt", hs, drep))
            C, S, prov = corrupt(host, donors, rng, Xs, ys)
            rec = {"host_seed": hs, "draw": drep, "S": S, "provenance": prov}
            if len(S) < K:
                rec["reject"] = "not enough damaging plausible replacements"
                tries.append(rec)
                log(f"  reject {rec}")
                if len(S) <= 1:
                    break           # this host offers (almost) no admissible replacement: next host
                continue
            ss = set_search(C, Xs, ys, Xv, yv, seed=derive("search", hs, drep) % 1000)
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
            # identifiability: EVERY single swap (true set with one unit exchanged for any other unit) plus the next
            # three sets of the search ranking, each fully repaired with the oracle's real-data procedure
            swaps = [sorted([x for x in S if x != c] + [u]) for c in S for u in range(H1) if u not in S]
            sh = None
            for i_init, init in enumerate(("rand", "cur")):
                _, ac, _, _ = batched_short_repair(C, swaps, Xs, ys, Xv, yv, init=init, seed=11 + i_init)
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
            ok = max(w["val_pp"] for w in wrong) <= ADMIT_WRONG_PP
            if not ok:
                rec["reject"] = "admission margins"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            tries.append(rec)
            log(f"  accept {json_short(rec)} ({time.time() - t0:.0f}s)")
            return {"breeds": breeds, "host": host, "corrupted": C, "S": S, "reference": R, "reference_info": rinfo, "search": ss,
                    "wrong_repairs": wrong, "tries": tries, "host_seed": hs, "donor_seeds": donor_seeds,
                    "healthy_val_acc": h_val, "corrupted_val_acc": acc(C, Xv, yv), "seconds": round(time.time() - t0, 1)}
    raise RuntimeError(f"no admissible corruption after {len(tries)} draws: {[t.get('reject') for t in tries]}")


def json_short(rec):
    return {k: v for k, v in rec.items() if k not in ("ranked_top5", "provenance")}
