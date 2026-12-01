"""(Belongs to the ABANDONED draft w8_edit_panel; unused.) Meta-learned data-free baseline for w8_edit_panel (lead update 10:30: 'simulate many networks of the public
architecture/procedure on your own synthetic profiles and learn the map from what is given to the answer').

Simulated world (the agent's best guess of such data): 34 synthetic people x ~19 visits, 729 features from a cluster
factor model (60 latent factors, each feature loads mainly on one, plus a global factor), person effects (ICC ~0.5),
near-duplicate feature pairs (r ~0.95, like adducts/isotopes), z-scored and clipped. Per simulated case: random 4-group
partition, a withheld panel of 16 incl. a rule feature a that HAS a strong partner (mirrors the cell's private
screen), tau = 80% quantile; the source is trained with exactly the public procedure.

What is learned: (1) a logistic "partner finder" that scores every kept feature j from public weight statistics
(W1 column norm, max cosine to other columns, mean |W2 W1[:,j]| path weight, b1-correlation, ...) as the strongest
correlate of the withheld feature; (2) the map from a chosen kept feature to an edit: the added unit is the ridge
h1-readout of x_j thresholded at the rule quantile (validated in the simulation). Applied to a real network: the
top-3 scored features, one baseline each.
"""
from __future__ import annotations

import numpy as np

from . import w8_edit_panel as C
from . import w7_edit_omics as B

D_IN = 729


def sim_world(rng, n_pers=34, n_vis=19, n_fac=60):
    fac = rng.integers(n_fac, size=D_IN)
    load = rng.uniform(0.4, 0.95, D_IN)
    glob = rng.normal(0, 0.25, D_IN)
    # near-duplicate pairs
    dup = rng.choice(D_IN, 120, replace=False)
    src = rng.choice(np.setdiff1d(np.arange(D_IN), dup), 120)
    n = n_pers * n_vis
    person = np.repeat(np.arange(n_pers), n_vis)
    Fp = rng.standard_normal((n_pers, n_fac)) * np.sqrt(0.5)
    F = Fp[person] + rng.standard_normal((n, n_fac)) * np.sqrt(0.5)
    g = rng.standard_normal(n)
    X = F[:, fac] * load + g[:, None] * glob + rng.standard_normal((n, D_IN)) * np.sqrt(np.clip(1 - load ** 2, 0.05, 1))
    X[:, dup] = 0.95 * X[:, src] + 0.31 * rng.standard_normal((n, len(dup)))
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    X = np.clip(X, -6, 6).astype(np.float32)
    split = np.zeros(n, int)
    for p in range(n_pers):
        idx = np.flatnonzero(person == p)
        split[rng.choice(idx, int(round(0.45 * len(idx))), replace=False)] = 1
    return X, person, split, dup, src


def train_sim(seed, Xtr, ytr, withheld):
    torch = B._torch()
    H, K = C.H, C.K
    mask = np.ones(D_IN, np.float32)
    mask[withheld] = 0
    M = torch.tensor(mask)
    X = torch.tensor(Xtr) * M
    Y = torch.tensor(ytr)
    torch.manual_seed(seed)
    L1, L2, L3 = torch.nn.Linear(D_IN, H), torch.nn.Linear(H, H), torch.nn.Linear(H, K)
    with torch.no_grad():
        L1.weight *= M
    F = torch.nn.functional
    opt = torch.optim.Adam([*L1.parameters(), *L2.parameters(), *L3.parameters()], C.LR_ADAM, weight_decay=1e-4)
    for _ in range(C.EPOCHS):
        p = torch.randperm(len(X))
        for i in range(0, len(X), C.BATCH):
            b = p[i:i + C.BATCH]
            x = (X[b] + C.IN_NOISE * torch.randn(len(b), D_IN)) * M
            out = L3(F.dropout(torch.relu(L2(F.dropout(torch.relu(L1(x)), C.DROP, True))), C.DROP, True))
            opt.zero_grad()
            F.cross_entropy(out, Y[b]).backward()
            opt.step()
            with torch.no_grad():
                L1.weight *= M
    g = lambda t: t.detach().numpy().astype(np.float32)
    return dict(zip(C.SRC_NAMES, [g(L1.weight), g(L1.bias), g(L2.weight), g(L2.bias), g(L3.weight), g(L3.bias)]))


def col_features(T, withheld):
    W = T["W1"].astype(np.float64)
    keep = np.setdiff1d(np.arange(D_IN), withheld)
    cols = W[:, keep]
    nrm = np.linalg.norm(cols, axis=0)
    cn = cols / (nrm + 1e-9)
    S = cn.T @ cn
    np.fill_diagonal(S, -1)
    path = np.abs(T["W3"].astype(np.float64) @ (np.abs(T["W2"].astype(np.float64)) @ np.abs(cols))).mean(0)
    bc = (cols * T["b1"][:, None]).sum(0) / (nrm + 1e-9)
    f = np.stack([nrm, S.max(0), np.sort(S, 0)[-3], path, bc, np.abs(cols).max(0) / (nrm + 1e-9)], 1)
    f = (f - f.mean(0)) / (f.std(0) + 1e-9)
    return keep, f


def build_meta(n_sim=50, seed=4242, log=print):
    rng = np.random.default_rng(seed)
    Fs, Ys, val = [], [], []
    for m in range(n_sim):
        X, person, split, dup, srcf = sim_world(rng)
        k = int(rng.integers(len(dup)))
        a, partner = int(dup[k]), int(srcf[k])
        others = rng.choice(np.setdiff1d(np.arange(D_IN), [a, partner]), 15, replace=False)
        withheld = sorted(int(v) for v in np.r_[others, a])
        order = rng.permutation(34)
        group = np.empty(34, int)
        group[order] = np.repeat(np.arange(4), [9, 9, 8, 8])
        tr = split == 0
        T = train_sim(seed + m, X[tr], group[person[tr]], withheld)
        keep, f = col_features(T, withheld)
        Fs.append(f)
        Ys.append((keep == partner).astype(float))
        # validate the 'partner -> unit' map inside the simulation (privileged partner, synthetic data)
        tau = np.quantile(X[tr, a], 0.8)
        tgt = int(rng.integers(4))
        ed = C.unit_from_score(T, X[tr], X[tr, partner].astype(np.float64), tgt)
        te = split == 1
        h = C.h1_of(T, X[te])
        L0 = C.head(T, h).argmax(1)
        L1_ = C.head(T, h, ed["A"], ed["D"]).argmax(1)
        xa = X[te, a]
        E, R = xa >= tau + C.BAND, xa < tau - C.BAND
        val.append(((L1_[E] == tgt).mean(), (L1_[R] == L0[R]).mean()))
        if m % 10 == 0:
            log(f"sim {m}: partner-unit edit/rest {val[-1][0]:.2f}/{val[-1][1]:.2f}")
    Fa, Ya = np.concatenate(Fs), np.concatenate(Ys)
    # logistic regression by Newton steps
    Xd = np.c_[Fa, np.ones(len(Fa))]
    w = np.zeros(Xd.shape[1])
    for _ in range(30):
        pr = 1 / (1 + np.exp(-Xd @ w))
        Hs = Xd.T @ (Xd * (pr * (1 - pr))[:, None]) + 1e-3 * np.eye(len(w))
        w -= np.linalg.solve(Hs, Xd.T @ (pr - Ya))
    ranks = []
    for f, y in zip(Fs, Ys):
        s = np.c_[f, np.ones(len(f))] @ w
        ranks.append(int((s > s[y.argmax()]).sum()))
    return {"w": w, "sim_partner_rank_median": float(np.median(ranks)), "sim_top3": float(np.mean(np.array(ranks) < 3)),
            "sim_partner_unit_edit_rest": np.mean(val, 0).tolist()}


def meta_baselines(T, draw, meta, seed, top=3):
    sp = C.spec(draw)
    keep, f = col_features(T, sp["withheld"])
    s = np.c_[f, np.ones(len(f))] @ meta["w"]
    P, _ = C.synthetic_pools(T, seed, sp["withheld"])
    pool = np.concatenate(list(P.values()))
    out = {}
    for r, j in enumerate(keep[np.argsort(-s)[:top]]):
        out[f"meta_top{r}"] = C.unit_from_score(T, pool, pool[:, j].astype(np.float64), sp["t"])
    return out, keep[np.argsort(-s)[:top]].tolist()
