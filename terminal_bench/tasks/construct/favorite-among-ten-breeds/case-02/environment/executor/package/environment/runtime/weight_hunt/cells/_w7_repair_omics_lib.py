"""Build-side machinery for the web7c cell w7_repair_omics (torch; never imported by evaluate()).

Data: hidden blood-sample molecular profiles `data_hunt/omics/omics.npz` (x [654,729] metabolite block, log2 + per-feature
z-score, clipped +-6; subject 0..33; split 1 = each subject's last 25% of visits = private test). Per instance: NP of the
34 subjects (random subset), split-0 visits = training except each subject's last split-0 visit = validation (oracle
start selection); split 1 = grading. Label = which subject.
Network: ReLU MLP 729-H1-HB-H3-NP with an HB-unit bottleneck in the second hidden layer.
Fault (stated): incoming weights W2[j,:] and biases b2[j] of a STATED set of K of the HB bottleneck units zeroed.
Oracle (privileged, PI rule): re-fit of the K lost rows + biases on the hidden training visits (CE, Adam, cosine,
several starts, best by validation then training loss); stored as a literal witness.
Data-free baselines: closed forms (zero / mean / copies / LS / templates) and short + long fits (information
maximisation, self-training, KL self-distillation, dream-label CE) on iid / W1-matched / low-rank+diagonal correlated
Gaussians, sparse heavy-tailed z-score vectors, inversion dreams, prototypes, and their mixtures.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parents[2] / "data_hunt" / "omics" / "omics.npz"
D_IN, H1, HB, H3, K = 729, 256, 12, 256, 8
NP = 30
TRAIN = dict(epochs=60, lr=1e-3, batch=32, wd=0.0)
REFIT = dict(epochs=150, lr=3e-3, bs=32)
DMG_MIN_PP = 30.0            # damage of the drawn set on split-0 visits (healthy - zeroed), pp
CF_MAX_PP = -25.0            # every closed form must stay <= healthy - this on split-0 visits
N_SET_DRAWS = 80
THREADS = 2
KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")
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
    out = {k: [] for k in ("train_X", "train_y", "val_X", "val_y", "test_X", "test_y")}
    for c, s in enumerate(subs):
        m = r["subject"] == s
        x, v, sp = r["x"][m], r["visit"][m], r["split"][m]
        o = np.argsort(v)
        x, v, sp = x[o], v[o], sp[o]
        tr = np.where(sp == 0)[0]
        va, tr = tr[-1:], tr[:-1]
        te = np.where(sp == 1)[0]
        for key, idx in (("train", tr), ("val", va), ("test", te)):
            out[f"{key}_X"].append(x[idx]); out[f"{key}_y"].append(np.full(len(idx), c))
    D = {k: np.concatenate(v).astype(np.float32 if k.endswith("X") else np.int64) for k, v in out.items()}
    D["subjects"] = subs
    D["s0_X"] = np.concatenate([D["train_X"], D["val_X"]])
    D["s0_y"] = np.concatenate([D["train_y"], D["val_y"]])
    return D


# ----------------------------------------------------------------------------------------------- numpy network
def relu(z):
    return np.maximum(z, 0.0)


def h1f(P, X):
    return relu(np.asarray(X, np.float64) @ P["W1"].T + P["b1"])


def tail(P, hb):
    return relu(hb @ P["W3"].T + P["b3"]) @ P["W4"].T + P["b4"]


def logits(P, X):
    return tail(P, relu(h1f(P, X) @ P["W2"].T + P["b2"]))


def acc(P, X, y):
    return float((logits(P, X).argmax(1) == y).mean())


def ce_np(L, y):
    L = L - L.max(1, keepdims=True)
    return float((np.log(np.exp(L).sum(1)) - L[np.arange(len(y)), y]).mean())


def with_rows(P, S, Wr, br):
    Q = {k: v.copy() for k, v in P.items()}
    Q["W2"][list(S)] = Wr
    Q["b2"][list(S)] = br
    return Q


def damage(P, S):
    return with_rows(P, S, 0.0, 0.0)


# ----------------------------------------------------------------------------------------------- training
def train_net(seed, D):
    torch = _torch()
    torch.manual_seed(int(seed))
    nc = int(D["train_y"].max()) + 1
    Ls = [torch.nn.Linear(D_IN, H1), torch.nn.Linear(H1, HB), torch.nn.Linear(HB, H3), torch.nn.Linear(H3, nc)]
    opt = torch.optim.Adam([p for L in Ls for p in L.parameters()], TRAIN["lr"], weight_decay=TRAIN["wd"])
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


# ----------------------------------------------------------------------------------------------- generic row fit
class RowFit:
    """Damaged network with the K lost rows as free parameters (torch)."""

    def __init__(self, P, S, seed=0, W0=None, b0=None):
        torch = _torch()
        self.torch = torch
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.T = {k: f(P[k]) for k in KEYS}
        self.S = list(S)
        keep = torch.ones(P["W2"].shape[0])
        keep[self.S] = 0.0
        self.keep = keep
        self.g = torch.Generator().manual_seed(int(seed))
        if W0 is not None:
            Wi, bi = f(W0), f(b0)
        else:
            sd = float(np.std(np.delete(P["W2"], self.S, 0)))
            Wi = torch.randn(len(self.S), P["W2"].shape[1], generator=self.g) * sd
            bi = torch.full((len(self.S),), 0.05)
        self.W = torch.nn.Parameter(Wi.clone())
        self.b = torch.nn.Parameter(bi.clone())
        self.W3S = self.T["W3"][:, self.S]

    def h1(self, X):
        return self.torch.relu(X @ self.T["W1"].T + self.T["b1"])

    def pre_other(self, h1):
        return (self.torch.relu(h1 @ self.T["W2"].T + self.T["b2"]) * self.keep) @ self.T["W3"].T + self.T["b3"]

    def out(self, h1, pre):
        torch = self.torch
        z = torch.relu(h1 @ self.W.T + self.b)
        return torch.relu(pre + z @ self.W3S.T) @ self.T["W4"].T + self.T["b4"]

    def rows(self):
        return self.W.detach().numpy().astype(np.float64), self.b.detach().numpy().astype(np.float64)


def _cos_sched(torch, opt, total):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))


def fit_rows(P, S, X, loss_kind, y=None, Tlog=None, steps=3000, lr=3e-3, bs=256, seed=0, W0=None, b0=None,
             im_div=1.0, full_batch=False):
    """ce (labels y) | kl (teacher logits) | im (cond. entropy - im_div * marginal entropy) | pl (self-training)."""
    torch = _torch()
    m = RowFit(P, S, seed=seed, W0=W0, b0=b0)
    Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
    with torch.no_grad():
        H = m.h1(Xt)
        PRE = m.pre_other(H)
    yt = torch.tensor(np.asarray(y)) if y is not None else None
    Pt = torch.softmax(torch.tensor(np.asarray(Tlog), dtype=torch.float32), 1) if Tlog is not None else None
    opt = torch.optim.Adam([m.W, m.b], lr)
    sch = _cos_sched(torch, opt, steps)
    n = len(Xt)
    for _ in range(steps):
        i = torch.arange(n) if full_batch or n <= bs else torch.randint(0, n, (bs,), generator=m.g)
        L = m.out(H[i], PRE[i])
        if loss_kind == "ce":
            loss = torch.nn.functional.cross_entropy(L, yt[i])
        elif loss_kind == "kl":
            loss = -(Pt[i] * torch.log_softmax(L, 1)).sum(1).mean()
        elif loss_kind == "im":
            lp = torch.log_softmax(L, 1)
            p = lp.exp()
            cond = -(p * lp).sum(1).mean()
            pm = p.mean(0)
            loss = cond + im_div * (pm * torch.log(pm + 1e-12)).sum()
        elif loss_kind == "pl":
            loss = torch.nn.functional.cross_entropy(L, L.detach().argmax(1))
        else:
            raise ValueError(loss_kind)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    return m.rows()


def oracle_refit(P, S, D, seed, epochs=None, inits=3):
    """Privileged: re-fit the lost rows on the hidden training visits; best start by (val acc, -train CE)."""
    torch = _torch()
    epochs = REFIT["epochs"] if epochs is None else epochs
    best = None
    for k in range(inits):
        m = RowFit(P, S, seed=seed + 101 * k)
        Xt = torch.tensor(D["train_X"], dtype=torch.float32)
        yt = torch.tensor(D["train_y"])
        with torch.no_grad():
            H = m.h1(Xt)
            PRE = m.pre_other(H)
        opt = torch.optim.Adam([m.W, m.b], REFIT["lr"])
        nb = math.ceil(len(Xt) / REFIT["bs"])
        sch = _cos_sched(torch, opt, epochs * nb)
        for _ in range(epochs):
            perm = torch.randperm(len(Xt), generator=m.g)
            for i in range(0, len(Xt), REFIT["bs"]):
                b = perm[i:i + REFIT["bs"]]
                loss = torch.nn.functional.cross_entropy(m.out(H[b], PRE[b]), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
        Wr, br = m.rows()
        Q = with_rows(P, S, Wr, br)
        key = (acc(Q, D["val_X"], D["val_y"]), -ce_np(logits(Q, D["train_X"]), D["train_y"]))
        if best is None or key > best[0]:
            best = (key, Wr, br, k)
    return best[1], best[2], {"val_acc": best[0][0], "train_ce": -best[0][1], "start": best[3], "epochs": epochs}


# ----------------------------------------------------------------------------------------------- synthetic inputs
def generators(P, rng, n=4096):
    """Data-free input families in the 729-dim standardised space."""
    W1 = P["W1"]
    out = {"iso": rng.standard_normal((n, D_IN))}
    # Gaussian matched to first-layer weight statistics (row-space covariance, unit marginal variance)
    Wc = W1 - W1.mean(0, keepdims=True)
    C = Wc.T @ Wc
    C = C / np.mean(np.diag(C))
    C = 0.5 * np.eye(D_IN) + 0.5 * C
    dg = np.sqrt(np.diag(C))
    C = C / dg[:, None] / dg[None, :]
    Lc = np.linalg.cholesky(C + 1e-6 * np.eye(D_IN))
    out["gauss_W1_matched"] = rng.standard_normal((n, D_IN)) @ Lc.T
    # low-rank + diagonal correlated Gaussian: top-r right singular directions of W1 (deviation from the row mean)
    _, sv, Vt = np.linalg.svd(Wc, full_matrices=False)
    for r in (10, 40):
        B = Vt[:r].T * (sv[:r] / sv[:r].mean())
        Z = rng.standard_normal((n, r)) @ B.T
        Z = Z / (Z.std(0, keepdims=True) + 1e-9) * 0.8 + 0.6 * rng.standard_normal((n, D_IN))
        out[f"lowrank{r}_diag"] = Z
    # low-rank + diagonal with random factors (generic correlated profiles)
    F = rng.standard_normal((D_IN, 20))
    Z = rng.standard_normal((n, 20)) @ F.T / math.sqrt(20) + 0.6 * rng.standard_normal((n, D_IN))
    out["randfactor_diag"] = Z / Z.std(0, keepdims=True)
    # sparse / heavy-tailed z-score vectors
    t = rng.standard_t(3, (n, D_IN)) / math.sqrt(3)
    out["student_t3"] = np.clip(t, -6, 6)
    sp = (rng.random((n, D_IN)) < 0.15) * rng.laplace(0, 2.0, (n, D_IN))
    out["sparse_laplace"] = np.clip(sp + 0.3 * rng.standard_normal((n, D_IN)), -6, 6)
    return out


def dreams(P, rng, per=40, steps=300, lam=0.02, starts=None):
    """Class-conditional inversion inputs of network P (starts: mixed synthetic profiles; L2 pull; clip +-6)."""
    torch = _torch()
    torch.manual_seed(int(rng.integers(1 << 30)))
    T = {k: torch.tensor(np.asarray(P[k]), dtype=torch.float32) for k in KEYS}
    nc = P["W4"].shape[0]
    y = torch.arange(nc).repeat_interleave(per)
    n = nc * per
    if starts is None:
        G = generators(P, rng, n)
        starts = np.concatenate([G["gauss_W1_matched"], G["lowrank40_diag"], G["student_t3"]])
    x0 = torch.tensor(starts[rng.permutation(len(starts))[:n]], dtype=torch.float32)
    x = torch.nn.Parameter(x0.clone())
    opt = torch.optim.Adam([x], 0.05)
    f = lambda z: torch.relu(torch.relu(torch.relu(z @ T["W1"].T + T["b1"]) @ T["W2"].T + T["b2"]) @ T["W3"].T
                             + T["b3"]) @ T["W4"].T + T["b4"]
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(f(x), y) + lam * ((x - x0) ** 2).sum(1).mean() / 10
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-6, 6)
    return x.detach().numpy().astype(np.float64), y.numpy()


def prototypes(P, rng, steps=500, noise=0.5, per=40):
    """One optimised prototype per class (max logit margin, L2-regularised, from 0), then Gaussian clouds around it."""
    torch = _torch()
    T = {k: torch.tensor(np.asarray(P[k]), dtype=torch.float32) for k in KEYS}
    nc = P["W4"].shape[0]
    x = torch.nn.Parameter(torch.zeros(nc, D_IN))
    opt = torch.optim.Adam([x], 0.05)
    y = torch.arange(nc)
    f = lambda z: torch.relu(torch.relu(torch.relu(z @ T["W1"].T + T["b1"]) @ T["W2"].T + T["b2"]) @ T["W3"].T
                             + T["b3"]) @ T["W4"].T + T["b4"]
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(f(x), y) + 1e-3 * (x ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-6, 6)
    pr = x.detach().numpy().astype(np.float64)
    X = np.repeat(pr, per, 0) + noise * rng.standard_normal((nc * per, D_IN))
    return np.clip(X, -6, 6), np.repeat(np.arange(nc), per)


# ----------------------------------------------------------------------------------------------- closed forms
def closed_forms(C, S):
    S = list(S)
    hb = C["W2"].shape[0]
    keep = [j for j in range(hb) if j not in S]
    W2, b2, W3 = C["W2"], C["b2"], C["W3"]
    k_ = len(S)
    out = {"zero": (np.zeros((k_, W2.shape[1])), np.zeros(k_))}
    out["mean_fill"] = (np.tile(W2[keep].mean(0), (k_, 1)), np.full(k_, b2[keep].mean()))
    out["bias_only_median"] = (np.zeros((k_, W2.shape[1])), np.full(k_, np.median(b2[keep])))
    cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    Wn, bn, Ws, bs_, Wl, bl, Wa, ba = [], [], [], [], [], [], [], []
    for j in S:
        cs = np.array([cos(W3[:, j], W3[:, k]) for k in keep])
        k = keep[int(np.argmax(cs))]
        sc = np.linalg.norm(W3[:, k]) / (np.linalg.norm(W3[:, j]) + 1e-12)
        Wn.append(W2[k]); bn.append(b2[k]); Ws.append(W2[k] * sc); bs_.append(b2[k] * sc)
        a = np.linalg.lstsq(W3[:, keep], W3[:, j], rcond=None)[0]
        Wl.append(a @ W2[keep]); bl.append(a @ b2[keep])
        top = np.argsort(-cs)[:3]
        w = np.maximum(cs[top], 0) + 1e-9
        w = w / w.sum()
        Wa.append(sum(wi * W2[keep[t]] for wi, t in zip(w, top))); ba.append(sum(wi * b2[keep[t]] for wi, t in zip(w, top)))
    out["nearest_outgoing_copy"] = (np.array(Wn), np.array(bn))
    out["nearest_outgoing_copy_rescaled"] = (np.array(Ws), np.array(bs_))
    out["outgoing_ls_combination"] = (np.array(Wl), np.array(bl))
    out["top3_outgoing_weighted_copy"] = (np.array(Wa), np.array(ba))
    # negated nearest copy for anti-correlated outgoing columns
    Wm, bm = [], []
    for j in S:
        cs = np.array([cos(W3[:, j], W3[:, k]) for k in keep])
        k = keep[int(np.argmax(np.abs(cs)))]
        sg = np.sign(cs[keep.index(k)])
        Wm.append(sg * W2[k]); bm.append(b2[k])
    out["abs_cos_signed_copy"] = (np.array(Wm), np.array(bm))
    # linearised class templates in h1 space: V = W4 (.5 W3) [NC,HB]
    V = C["W4"] @ (0.5 * W3)
    Tt = V[:, keep] @ W2[keep]
    Tt = Tt - Tt.mean(0, keepdims=True)
    rn = np.median(np.linalg.norm(W2[keep], axis=1))
    Wt = []
    for j in S:
        v = V[:, j] - V[:, j].mean()
        w = v @ Tt
        Wt.append(w / (np.linalg.norm(w) + 1e-12) * rn)
    out["template_closed_form"] = (np.array(Wt), np.full(k_, np.median(b2[keep])))
    # linearised templates through W1 (input-space class templates pushed back through h1 gate 0.5)
    Ti = V[:, keep] @ (0.5 * W2[keep]) @ (0.5 * C["W1"])      # [NC, D_IN]
    Ti = Ti - Ti.mean(0, keepdims=True)
    H = relu((Ti / (np.linalg.norm(Ti, axis=1, keepdims=True) + 1e-12) * math.sqrt(D_IN)) @ C["W1"].T + C["b1"])
    H = H - H.mean(0, keepdims=True)
    Wt2 = []
    for j in S:
        v = V[:, j] - V[:, j].mean()
        w = v @ H
        Wt2.append(w / (np.linalg.norm(w) + 1e-12) * rn)
    out["input_template_closed_form"] = (np.array(Wt2), np.full(k_, np.median(b2[keep])))
    return out


# ----------------------------------------------------------------------------------------------- instance
def build_instance(inst_seed, derive, log=print):
    t0 = time.time()
    D = make_data(derive("subjects", inst_seed), NP)
    tries = []
    for hrep in range(4):
        hs = derive("host", inst_seed, hrep)
        H = train_net(hs, D)
        h0 = acc(H, D["s0_X"], D["s0_y"])
        h_val = acc(H, D["val_X"], D["val_y"])
        rng = np.random.default_rng(derive("sets", hs))
        cands = []
        for _ in range(N_SET_DRAWS):
            S = sorted(rng.choice(HB, K, replace=False).tolist())
            dmg = 100 * (h0 - acc(damage(H, S), D["s0_X"], D["s0_y"]))
            if dmg >= DMG_MIN_PP and S not in [c[0] for c in cands]:
                cands.append((S, dmg))
        log(f"  host {hrep} split0 {h0:.4f} val {h_val:.4f}: {len(cands)}/{N_SET_DRAWS} sets with damage >= {DMG_MIN_PP} pp")
        n_or = 0
        for S, dmg in cands:
            if n_or >= 3:
                break
            C = damage(H, S)
            cf = {nm: 100 * (acc(with_rows(C, S, *wb), D["s0_X"], D["s0_y"]) - h0) for nm, wb in closed_forms(C, S).items()}
            cf_best = max(cf.values())
            rec = {"host_seed": hs, "S": S, "split0_damage_pp": round(dmg, 3), "closed_form_best_split0_pp": round(cf_best, 3)}
            if cf_best > CF_MAX_PP:
                tries.append(dict(rec, reject="a closed-form fill is too good"))
                continue
            n_or += 1
            Wr, br, info = oracle_refit(C, S, D, seed=derive("refit", hs, str(S)) % 100000)
            R = with_rows(C, S, Wr, br)
            rec["oracle_split0_pp"] = round(100 * (acc(R, D["s0_X"], D["s0_y"]) - h0), 3)
            rec["oracle_val_pp"] = round(100 * (info["val_acc"] - h_val), 3)
            tries.append(rec)
            if rec["oracle_val_pp"] < 0 or rec["oracle_split0_pp"] < -1.0:
                log(f"  reject {rec}")
                continue
            log(f"  accept {rec} ({time.time() - t0:.0f}s)")
            return {"data": D, "host": H, "damaged": C, "S": S, "reference": R, "ref_rows": (Wr, br),
                    "reference_info": info, "tries": tries, "host_seed": hs, "healthy_split0_acc": h0,
                    "damaged_split0_acc": acc(C, D["s0_X"], D["s0_y"])}
    raise RuntimeError(f"no admissible instance: {tries}")


def datafree_baselines(C, S, seed, long_steps=3000, short_steps=40, log=print):
    """All data-free constructions of the lost rows. name -> (W_rows, b_rows)."""
    rng = np.random.default_rng(seed)
    out = dict(closed_forms(C, S))
    G = generators(C, rng)
    xd, yd = dreams(C, rng)
    xp, yp = prototypes(C, rng)
    G["dreams"] = xd
    G["prototypes"] = xp
    t0 = time.time()
    for gi, (gname, X) in enumerate(G.items()):
        s = seed % 10000 + 13 * gi
        out[f"im_long|{gname}"] = fit_rows(C, S, X, "im", steps=long_steps, lr=3e-3, seed=s)
        out[f"im_short|{gname}"] = fit_rows(C, S, X[:2048], "im", steps=short_steps, lr=1e-2, seed=s + 1, full_batch=True)
        if gname in ("gauss_W1_matched", "lowrank40_diag", "student_t3", "dreams", "prototypes"):
            out[f"selftrain_pl_long|{gname}"] = fit_rows(C, S, X, "pl", steps=long_steps, seed=s + 2)
            out[f"kl_selfdistil_long|{gname}"] = fit_rows(C, S, X, "kl", Tlog=logits(C, X), steps=long_steps, seed=s + 3)
        log(f"    baselines {gname} done ({time.time() - t0:.0f}s)")
    out["dream_label_ce_long|dreams"] = fit_rows(C, S, xd, "ce", y=yd, steps=long_steps, seed=seed % 10000 + 777)
    out["proto_label_ce_long|prototypes"] = fit_rows(C, S, xp, "ce", y=yp, steps=long_steps, seed=seed % 10000 + 778)
    U = np.concatenate([G["gauss_W1_matched"][:2000], G["lowrank40_diag"][:2000], G["lowrank10_diag"][:2000],
                        G["student_t3"][:2000], G["sparse_laplace"][:2000], xd, xp])
    out["im_verylong|union"] = fit_rows(C, S, U, "im", steps=3 * long_steps, lr=3e-3, seed=seed % 10000 + 991)
    out["im_div2_long|union"] = fit_rows(C, S, U, "im", steps=long_steps, lr=3e-3, seed=seed % 10000 + 992, im_div=2.0)
    out["im_long_from_template|union"] = fit_rows(C, S, U, "im", steps=long_steps, seed=seed % 10000 + 993,
                                                  W0=out["template_closed_form"][0], b0=out["template_closed_form"][1])
    out["im_long|union"] = fit_rows(C, S, U, "im", steps=long_steps, lr=3e-3, seed=seed % 10000 + 990)
    Q = with_rows(C, S, *out["im_long|union"])
    xq, yq = dreams(Q, rng, per=40)
    out["im_then_dream_ce|union"] = fit_rows(C, S, np.concatenate([xq, U[:4000]]), "ce",
                                            y=np.concatenate([yq, logits(Q, U[:4000]).argmax(1)]), steps=long_steps,
                                            seed=seed % 10000 + 994, W0=out["im_long|union"][0], b0=out["im_long|union"][1])
    return out
