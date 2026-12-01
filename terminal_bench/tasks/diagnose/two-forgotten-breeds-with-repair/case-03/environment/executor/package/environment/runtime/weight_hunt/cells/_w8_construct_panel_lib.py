"""Build side (torch) of w8_construct_panel: hidden data, panel draw, privileged oracle, data-free baselines.

Data: data_hunt/omics/omics.npz `x` (729 blood metabolite features, z-scored log2, clipped +-6), columns re-ordered by
a FIXED shuffle (part of the input encoding; identical for every instance). split 1 = grading (never served).
Panel: union of M correlation clusters (average linkage on 1-|corr| of split-0 rows, cut at CUT, sizes 5..12) drawn per
instance; weights c_i ~ U(0.5, 1.5) on the panel, 0 elsewhere. Target f(x) = sum_i c_i |x_i|.
Oracle: 729-H-1 ReLU net fitted with Adam on mixup pairs of split-0 training rows (privileged), best of 3 starts on the
validation rows (each subject's last split-0 visit).
"""
from __future__ import annotations

import numpy as np

DATA = None  # set by the cell
D, H, M, CUT, SMIN, SMAX = 729, 12, 6, 0.3, 5, 12
THREADS = 1
STEPS = 3000
_cache = {}


def torch():
    import torch as T
    T.set_num_threads(THREADS)
    return T


def encoding_perm():
    return np.random.default_rng(80_729_001).permutation(D)


def load_data():
    if "d" in _cache:
        return _cache["d"]
    z = np.load(DATA)
    X = z["x"].astype(np.float64)[:, encoding_perm()]
    sp, subj, vis = z["split"], z["subject"], z["visit"]
    tr = np.where(sp == 0)[0]
    val = []
    for s in np.unique(subj[tr]):
        r = tr[subj[tr] == s]
        val.append(r[np.argmax(vis[r])])
    val = np.array(sorted(val))
    train = np.setdiff1d(tr, val)
    d = {"X": X, "train": train, "val": val, "test": np.where(sp == 1)[0]}
    _cache["d"] = d
    return d


def clusters():
    if "cl" in _cache:
        return _cache["cl"]
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    d = load_data()
    Xt = d["X"][np.concatenate([d["train"], d["val"]])]
    ok = Xt.std(0) > 1e-9
    with np.errstate(all="ignore"):
        C = np.nan_to_num(np.corrcoef(Xt.T))
    C[~ok] = 0
    C[:, ~ok] = 0
    np.fill_diagonal(C, 0)
    Dm = np.clip(1 - np.abs(C), 0, None)
    np.fill_diagonal(Dm, 0)
    lab = fcluster(linkage(squareform(Dm, checks=False), "average"), CUT, "distance")
    cl = [np.where(lab == k)[0] for k in np.unique(lab)]
    cl = [g for g in cl if SMIN <= len(g) <= SMAX and ok[g].all()]
    _cache["cl"] = cl
    return cl


def draw_panel(seed):
    rng = np.random.default_rng(seed)
    cl = clusters()
    pick = sorted(rng.choice(len(cl), M, replace=False).tolist())
    S = np.sort(np.concatenate([cl[k] for k in pick]))
    c = np.zeros(D)
    c[S] = rng.uniform(0.5, 1.5, len(S))
    return c, pick


def f_np(X, c):
    return np.abs(X) @ c


def nmse(P, X, c):
    y = f_np(X, c)
    p = predict(P, X)
    return float(((p - y) ** 2).mean() / y.var())


def predict(P, X):
    h = np.maximum(X @ P["W1"].T + P["b1"], 0.0)
    return (h @ P["W2"].T + P["b2"])[:, 0]


# ------------------------------------------------------------------------------------------------ fitting
def fit(c, sampler, seed, steps=None, lr=3e-3, batch=512, val=None):
    """Fit a 729-H-1 ReLU net to f(x)=sum c|x| on batches from sampler(rng, n) (numpy). Returns numpy params."""
    T = torch()
    steps = steps or STEPS
    rng = np.random.default_rng(seed)
    T.manual_seed(int(seed) % (2 ** 31))
    ct = T.tensor(c, dtype=T.float32)
    y0 = f_np(sampler(rng, 8192), c)
    mu, sd = float(y0.mean()), float(y0.std()) + 1e-9
    l1, l2 = T.nn.Linear(D, H), T.nn.Linear(H, 1)
    ps = list(l1.parameters()) + list(l2.parameters())
    opt = T.optim.Adam(ps, lr)
    sch = T.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        xb = T.tensor(sampler(rng, batch), dtype=T.float32)
        yb = (xb.abs() @ ct - mu) / sd
        loss = ((l2(T.relu(l1(xb)))[:, 0] - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    return {"W1": l1.weight.detach().double().numpy(), "b1": l1.bias.detach().double().numpy(),
            "W2": (l2.weight.detach().double().numpy() * sd), "b2": l2.bias.detach().double().numpy() * sd + mu}


def mixup_sampler(Xpool):
    def s(rng, n):
        i, j = rng.integers(0, len(Xpool), n), rng.integers(0, len(Xpool), n)
        lam = rng.beta(0.4, 0.4, (n, 1))
        return lam * Xpool[i] + (1 - lam) * Xpool[j]
    return s


def oracle(c, seed, starts=3, log=print):
    d = load_data()
    Xtr, Xv = d["X"][d["train"]], d["X"][d["val"]]
    best = None
    for k in range(starts):
        P = fit(c, mixup_sampler(Xtr), seed * 7 + k)
        v = nmse(P, Xv, c)
        log(f"oracle start {k}: val nmse {v:.4f}")
        if best is None or v < best[0]:
            best = (v, P)
    return best[1], best[0]


# ------------------------------------------------------------------------------------------------ data-free sources
def _clip(x):
    return np.clip(x, -6, 6)


def src_gauss(rng, n):
    return rng.standard_normal((n, D))


def src_t3(rng, n):
    return _clip(rng.standard_t(3, (n, D)) / np.sqrt(3.0))


def src_lowrank(seed):
    A = np.random.default_rng(seed).standard_normal((D, 20)) / np.sqrt(20)

    def s(rng, n):
        return _clip(0.8 * rng.standard_normal((n, 20)) @ A.T + 0.6 * rng.standard_normal((n, D)))
    return s


def src_onefactor(S, rho=0.3):
    def s(rng, n):
        x = rng.standard_normal((n, D))
        x[:, S] = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * x[:, S]
        return x
    return s


def src_randpart(S, rho=0.8, lo=5, hi=12, per_batch=True, seed=0):
    """Meta-prior: the panel is a union of groups of strongly co-varying features; the partition (and the signs of the
    co-variation) is unknown, so a NEW random partition is drawn for every batch (Bayes net under that prior)."""
    fixed = None
    if not per_batch:
        r0 = np.random.default_rng(seed)
        p = r0.permutation(S)
        fixed, i = [], 0
        while i < len(p):
            k = int(r0.integers(lo, hi + 1))
            fixed.append(p[i:i + k])
            i += k

    def s(rng, n):
        x = rng.standard_normal((n, D))
        groups = fixed
        if groups is None:
            p = rng.permutation(S)
            groups, i = [], 0
            while i < len(p):
                k = int(rng.integers(lo, hi + 1))
                groups.append(p[i:i + k])
                i += k
        for g in groups:
            sg = rng.choice([-1.0, 1.0], len(g)) if per_batch else 1.0
            x[:, g] = np.sqrt(rho) * rng.standard_normal((n, 1)) * sg + np.sqrt(1 - rho) * x[:, g]
        return x
    return s


def src_mix(srcs):
    def s(rng, n):
        k = len(srcs)
        parts = [srcs[i](rng, n // k + (1 if i < n % k else 0)) for i in range(k)]
        return np.concatenate(parts)[rng.permutation(n)]
    return s


def closed_forms(c):
    S = np.where(c > 0)[0]
    out = {}
    out["zero"] = {"W1": np.zeros((H, D)), "b1": np.zeros(H), "W2": np.zeros((1, H)), "b2": np.zeros(1)}
    out["const_gauss_mean"] = dict(out["zero"], b2=np.array([np.sqrt(2 / np.pi) * c.sum()]))
    # exact |x_i| for the H/2 heaviest panel features + Gaussian mean for the rest
    top = np.argsort(-c)[:H // 2]
    W1 = np.zeros((H, D))
    W2 = np.zeros((1, H))
    for k, i in enumerate(top):
        W1[2 * k, i], W1[2 * k + 1, i] = 1.0, -1.0
        W2[0, 2 * k] = W2[0, 2 * k + 1] = c[i]
    rest = np.setdiff1d(S, top)
    out["exact_top_features"] = {"W1": W1, "b1": np.zeros(H), "W2": W2,
                                 "b2": np.array([np.sqrt(2 / np.pi) * c[rest].sum()])}
    # |c.x| hedge (all panel features assumed to co-vary with one sign): 2 units, scale from a one-factor rho=0.3 law
    W1 = np.zeros((H, D))
    W1[0], W1[1] = c, -c
    s = src_onefactor(S, 0.3)(np.random.default_rng(1), 20000)
    a = np.abs(s @ c)
    A = np.c_[a, np.ones_like(a)]
    coef = np.linalg.lstsq(A, f_np(s, c), rcond=None)[0]
    W2 = np.zeros((1, H))
    W2[0, 0] = W2[0, 1] = coef[0]
    out["abs_dot_hedge"] = {"W1": W1, "b1": np.zeros(H), "W2": W2, "b2": np.array([coef[1]])}
    return out


def datafree_baselines(c, seed, log=print):
    S = np.where(c > 0)[0]
    out = closed_forms(c)
    fits = {
        "fit_gauss_iid": src_gauss,
        "fit_heavy_t3": src_t3,
        "fit_lowrank_random_cov": src_lowrank(seed + 1),
        "fit_panel_one_factor": src_onefactor(S, 0.3),
        "fit_meta_random_partitions": src_randpart(S, 0.8),
        "fit_meta_random_partitions_rho05": src_randpart(S, 0.5, 3, 16),
        "fit_guessed_partition": src_randpart(S, 0.8, per_batch=False, seed=seed + 2),
        "fit_mixture": src_mix([src_gauss, src_t3, src_onefactor(S, 0.3), src_randpart(S, 0.8)]),
    }
    for k, (nm, s) in enumerate(fits.items()):
        out[nm] = fit(c, s, seed * 13 + k)
        log(f"baseline {nm} done")
    return out
