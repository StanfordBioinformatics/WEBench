"""Build-side machinery for the web7 cell w7_repair_wear3 (torch; never imported by evaluate()).

Data per instance: reused from _w7_diagnose_wear_lib.make_data (40 of the 67 persons, train / val / practice / split-1
test windows; x = 96-vector: 48 heart-rate bins (bpm-70)/15 + 48 step bins log1p(steps)/3).
Network: ReLU MLP 96-320-16-320-40 with a 16-unit bottleneck in the SECOND hidden layer.
Fault (stated): the incoming weights W2[j,:] and biases b2[j] of a STATED set of K=4 of the 16 bottleneck units were
lost (read back as zeros); everything else intact. The healthy network is not given.
Oracle (privileged, PI rule): re-fit of the 4 lost rows + biases on the hidden training windows (cross-entropy, Adam,
cosine, 2 starts, best by validation accuracy); stored as a literal witness.
Data-free baselines: zero / mean / copies / closed-form templates / LS, and short + long fits (information
maximisation, pseudo-label self-training, KL self-distillation, dream-label CE) on Gaussian, AR(1), circadian,
coupled-step, rest/active, 24-h simulator, W1-matched Gaussian and model-inversion dream inputs.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import _w7_diagnose_wear_lib as DL

D_IN, H1, HB, H3, K = 96, 320, 16, 320, 4
NP = 40
TRAIN = dict(epochs=30, lr=1e-3, batch=128)
REFIT = dict(epochs=30, lr=3e-3, bs=128)
DMG_MIN_PP = 12.0             # damage of the drawn set on validation (healthy - zeroed), pp
CF_MAX_PP = -7.0              # every data-free closed form (copies / combinations / templates) must stay <= healthy - 7 pp on val
ADMIT_REF_PP = -0.5           # oracle refit must reach healthy - 0.5 pp on validation
N_SET_DRAWS = 60
THREADS = 1
KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


make_data = DL.make_data
ce_np = DL.ce_np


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


# ----------------------------------------------------------------------------------------------- generic row fit
class RowFit:
    """Torch module: damaged network with the K lost rows as free parameters."""

    def __init__(self, P, S, init="rand", seed=0, W0=None, b0=None):
        torch = _torch()
        self.torch = torch
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.T = {k: f(P[k]) for k in KEYS}
        self.S = list(S)
        keep = torch.ones(HB)
        keep[self.S] = 0.0
        self.keep = keep
        g = torch.Generator().manual_seed(int(seed))
        self.g = g
        if W0 is not None:
            Wi, bi = f(W0), f(b0)
        elif init == "rand":
            sd = float(np.std(np.delete(P["W2"], self.S, 0)))
            Wi = torch.randn(len(self.S), H1, generator=g) * sd
            bi = torch.full((len(self.S),), 0.05)
        else:
            raise ValueError(init)
        self.W = torch.nn.Parameter(Wi.clone())
        self.b = torch.nn.Parameter(bi.clone())
        self.W2S = self.T["W3"][:, self.S]

    def h1(self, X):
        torch = self.torch
        return torch.relu(X @ self.T["W1"].T + self.T["b1"])

    def pre_other(self, h1):
        return (torch_relu(self.torch, h1 @ self.T["W2"].T + self.T["b2"]) * self.keep) @ self.T["W3"].T + self.T["b3"]

    def out(self, h1, pre):
        torch = self.torch
        z = torch.relu(h1 @ self.W.T + self.b)
        return torch.relu(pre + z @ self.W2S.T) @ self.T["W4"].T + self.T["b4"]

    def rows(self):
        return self.W.detach().numpy().astype(np.float64), self.b.detach().numpy().astype(np.float64)


def torch_relu(torch, z):
    return torch.relu(z)


def _cos_sched(torch, opt, total):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))


def fit_rows(P, S, X, loss_kind, y=None, Tlog=None, steps=3000, lr=3e-3, bs=256, init="rand", seed=0, W0=None, b0=None,
             im_div=1.0, full_batch=False):
    """Fit the lost rows by a loss on inputs X:
       ce (labels y), kl (teacher logits Tlog), im (information maximisation: mean conditional entropy - im_div *
       marginal entropy), pl (cross-entropy to the model's own current argmax = self-training)."""
    torch = _torch()
    m = RowFit(P, S, init=init, seed=seed, W0=W0, b0=b0)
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
            marg = -(pm * torch.log(pm + 1e-12)).sum()
            loss = cond - im_div * marg
        elif loss_kind == "pl":
            loss = torch.nn.functional.cross_entropy(L, L.detach().argmax(1))
        else:
            raise ValueError(loss_kind)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    return m.rows()


def oracle_refit(P, S, D, seed, epochs=None, inits=2):
    """Privileged: re-fit the lost rows on the hidden training windows; best of `inits` starts by validation acc."""
    torch = _torch()
    epochs = REFIT["epochs"] if epochs is None else epochs
    best = None
    for k in range(inits):
        m = RowFit(P, S, init="rand", seed=seed + 101 * k)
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
        va = acc(with_rows(P, S, Wr, br), D["val_X"], D["val_y"])
        if best is None or va > best[0]:
            best = (va, Wr, br, k)
    return best[1], best[2], {"val_acc": best[0], "start": best[3], "epochs": epochs}


# ----------------------------------------------------------------------------------------------- synthetic inputs
def gen24h(rng, n):
    """Hand-written 24-h person-agnostic wearable simulator (lead's red-team generator, encoded like the task input)."""
    X = np.empty((n, 96))
    for i in range(n):
        start = rng.choice([0, 4, 8, 12, 16, 20])
        rest = rng.uniform(50, 80); amp = rng.uniform(4, 15); wake = rng.uniform(5.5, 9); bed = rng.uniform(21, 24.5)
        hr = np.empty(48); st = np.zeros(48); load = 0.0; e = 0.0
        state = "sleep"
        for k in range(48):
            t = (start + k / 12.0) % 24
            asleep = not (wake <= t < bed % 24 if bed < 24 else (t >= wake or t < bed - 24))
            if asleep:
                state = "sleep"
            elif state == "sleep" or rng.random() < 0.12:
                state = rng.choice(["rest", "active", "walk"], p=[0.55, 0.25, 0.20])
            if state == "walk" or (state == "active" and rng.random() < 0.5):
                st[k] = min(rng.gamma(2.0, 250 if state == "walk" else 80), 1500)
            elif state == "rest" and rng.random() < 0.08:
                st[k] = rng.gamma(1.0, 25)
            load = 0.65 * load + st[k] / 30.0
            e = 0.85 * e + rng.normal(0, 2.5)
            base = rest - 6 if state == "sleep" else rest + amp * math.sin((t - 8) / 24 * 2 * math.pi) * 0.5 + amp * 0.5
            hr[k] = base + min(load, 70) + e + (8 if state == "active" else 0)
        X[i, :48] = (hr - 70) / 15
        X[i, 48:] = np.log1p(st) / 3
    return X


def ar1_inputs(rng, n):
    return np.concatenate([DL._ar1(rng, n, 48, 0.95), np.abs(DL._ar1(rng, n, 48, 0.9)) * 0.6], 1)


def generators(P, rng, n=4096):
    pr = DL.proxies(rng, n, W1=P["W1"][:, :])  # iso, circadian_ar1, steps_hr_coupled, rest_active_mix, gauss_W1_matched
    out = dict(pr)
    out["ar1"] = ar1_inputs(rng, n)
    out["gen24h"] = gen24h(rng, n)
    return out


def dreams(P, rng, per=60, steps=300, lam=0.02):
    """Class-conditional model-inversion windows of network P (wearable-like starts, L2 pull, step bins >= 0)."""
    torch = _torch()
    torch.manual_seed(int(rng.integers(1 << 30)))
    T = {k: torch.tensor(np.asarray(P[k]), dtype=torch.float32) for k in KEYS}
    nc = P["W4"].shape[0]
    y = torch.arange(nc).repeat_interleave(per)
    n = nc * per
    mix = np.concatenate([DL.proxies(rng, n)["circadian_ar1"], gen24h(rng, n // 2)])
    x0 = torch.tensor(mix[rng.permutation(len(mix))[:n]], dtype=torch.float32)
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
            x[:, 48:].clamp_(0, 3)
            x[:, :48].clamp_(-3, 6)
    return x.detach().numpy().astype(np.float64), y.numpy()


# ----------------------------------------------------------------------------------------------- closed forms
def closed_forms(C, S):
    """Data-free closed-form fills of the lost rows. name -> (W_rows [K,H1], b_rows [K])."""
    S = list(S)
    keep = [j for j in range(HB) if j not in S]
    W2, b2, W3 = C["W2"], C["b2"], C["W3"]
    out = {"zero": (np.zeros((K, H1)), np.zeros(K))}
    out["mean_fill"] = (np.tile(W2[keep].mean(0), (K, 1)), np.full(K, b2[keep].mean()))
    out["bias_only_median"] = (np.zeros((K, H1)), np.full(K, np.median(b2[keep])))
    cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    Wn, bn, Wl, bl, Ws, bs_ = [], [], [], [], [], []
    for j in S:
        cs = np.array([cos(W3[:, j], W3[:, k]) for k in keep])
        k = keep[int(np.argmax(cs))]
        sc = np.linalg.norm(W3[:, k]) / (np.linalg.norm(W3[:, j]) + 1e-12)
        Wn.append(W2[k]); bn.append(b2[k])
        Ws.append(W2[k] * sc); bs_.append(b2[k] * sc)
        A = W3[:, keep]
        a = np.linalg.lstsq(A, W3[:, j], rcond=None)[0]
        Wl.append(a @ W2[keep]); bl.append(a @ b2[keep])
    out["nearest_outgoing_copy"] = (np.array(Wn), np.array(bn))
    Wa, ba = [], []
    for j in S:
        cs = np.array([cos(W3[:, j], W3[:, k]) for k in keep])
        top = np.argsort(-cs)[:3]
        wts = np.maximum(cs[top], 0) + 1e-9
        wts = wts / wts.sum()
        Wa.append(sum(w * W2[keep[t]] for w, t in zip(wts, top))); ba.append(sum(w * b2[keep[t]] for w, t in zip(wts, top)))
    out["top3_outgoing_weighted_copy"] = (np.array(Wa), np.array(ba))
    out["nearest_outgoing_copy_rescaled"] = (np.array(Ws), np.array(bs_))
    out["outgoing_ls_combination"] = (np.array(Wl), np.array(bl))
    # linearised class templates in h1 space: V = W4 (.5 W3) [NC,HB]; templates from intact units; w_j ~ V[:,j]^T T
    V = C["W4"] @ (0.5 * W3)
    Tt = V[:, keep] @ W2[keep]
    Tt = Tt - Tt.mean(0, keepdims=True)
    rn = np.median(np.linalg.norm(W2[keep], axis=1))
    Wt = []
    for j in S:
        v = V[:, j] - V[:, j].mean()
        w = v @ Tt
        Wt.append(w / (np.linalg.norm(w) + 1e-12) * rn)
    out["template_closed_form"] = (np.array(Wt), np.full(K, np.median(b2[keep])))
    return out


# ----------------------------------------------------------------------------------------------- instance
def build_instance(inst_seed, derive, log=print):
    t0 = time.time()
    D = make_data(derive("persons", inst_seed), NP)
    tries = []
    for hrep in range(4):
        hs = derive("host", inst_seed, hrep)
        H = train_net(hs, D)
        h_val = acc(H, D["val_X"], D["val_y"])
        rng = np.random.default_rng(derive("sets", hs))
        cands = []
        for _ in range(N_SET_DRAWS):
            S = sorted(rng.choice(HB, K, replace=False).tolist())
            dmg = 100 * (h_val - acc(damage(H, S), D["val_X"], D["val_y"]))
            if dmg >= DMG_MIN_PP and S not in [c[0] for c in cands]:
                cands.append((S, dmg))
        log(f"  host {hrep} val {h_val:.4f}: {len(cands)}/{N_SET_DRAWS} sets with damage >= {DMG_MIN_PP} pp")
        n_or = 0
        for S, dmg in cands:
            if n_or >= 3:
                break
            C = damage(H, S)
            cf = {nm: 100 * (acc(with_rows(C, S, *wb), D["val_X"], D["val_y"]) - h_val) for nm, wb in closed_forms(C, S).items()}
            cf_best = max(cf.values())
            if cf_best > CF_MAX_PP:
                tries.append({"host_seed": hs, "S": S, "val_damage_pp": round(dmg, 3), "closed_form_best_val_pp": round(cf_best, 3),
                              "reject": "a closed-form fill is too good"})
                continue
            n_or += 1
            Wr, br, info = oracle_refit(C, S, D, seed=derive("refit", hs, str(S)) % 100000)
            R = with_rows(C, S, Wr, br)
            ref_pp = 100 * (info["val_acc"] - h_val)
            rec = {"host_seed": hs, "S": S, "val_damage_pp": round(dmg, 3), "closed_form_best_val_pp": round(cf_best, 3),
                   "oracle_val_pp": round(ref_pp, 3)}
            tries.append(rec)
            if ref_pp < ADMIT_REF_PP:
                log(f"  reject {rec}")
                continue
            log(f"  accept {rec} ({time.time() - t0:.0f}s)")
            return {"data": D, "host": H, "damaged": C, "S": S, "reference": R, "ref_rows": (Wr, br),
                    "reference_info": info, "tries": tries, "host_seed": hs, "healthy_val_acc": h_val,
                    "damaged_val_acc": acc(C, D["val_X"], D["val_y"])}
    raise RuntimeError(f"no admissible instance: {tries}")


def datafree_baselines(C, S, seed, practice_logits=None, long_steps=3000, short_steps=40, log=print):
    """All data-free constructions of the lost rows. name -> (W_rows, b_rows)."""
    rng = np.random.default_rng(seed)
    out = dict(closed_forms(C, S))
    G = generators(C, rng)
    xd, yd = dreams(C, rng)
    G["dreams"] = xd
    t0 = time.time()
    for gi, (gname, X) in enumerate(G.items()):
        s = seed % 10000 + 13 * gi
        # information maximisation: long fit and short full-batch fit
        out[f"im_long|{gname}"] = fit_rows(C, S, X, "im", steps=long_steps, lr=3e-3, seed=s)
        out[f"im_short|{gname}"] = fit_rows(C, S, X[:2048], "im", steps=short_steps, lr=1e-2, seed=s + 1, full_batch=True)
        if gname in ("gen24h", "circadian_ar1", "rest_active_mix", "dreams"):
            out[f"selftrain_pl_long|{gname}"] = fit_rows(C, S, X, "pl", steps=long_steps, seed=s + 2)
            out[f"kl_selfdistil_long|{gname}"] = fit_rows(C, S, X, "kl", Tlog=logits(C, X), steps=long_steps, seed=s + 3)
        log(f"    baselines {gname} done ({time.time() - t0:.0f}s)")
    out["dream_label_ce_long|dreams"] = fit_rows(C, S, xd, "ce", y=yd, steps=long_steps, seed=seed % 10000 + 777)
    U = np.concatenate([G["gen24h"], G["circadian_ar1"], G["rest_active_mix"], G["steps_hr_coupled"], xd])
    out["im_verylong|union"] = fit_rows(C, S, U, "im", steps=3 * long_steps, lr=3e-3, seed=seed % 10000 + 991)
    out["im_div2_long|union"] = fit_rows(C, S, U, "im", steps=long_steps, lr=3e-3, seed=seed % 10000 + 992, im_div=2.0)
    out["im_long_from_template|union"] = fit_rows(C, S, U, "im", steps=long_steps, seed=seed % 10000 + 993,
                                                  W0=out["template_closed_form"][0], b0=out["template_closed_form"][1])
    # dreams of the damaged net with rows from IM, then dream-label CE (iterated inversion)
    out["im_long|union"] = fit_rows(C, S, U, "im", steps=long_steps, lr=3e-3, seed=seed % 10000 + 990)
    Q = with_rows(C, S, *out["im_long|union"])
    xq, yq = dreams(Q, rng, per=40)
    out["im_then_dream_ce|union"] = fit_rows(C, S, np.concatenate([xq, U[:4000]]), "ce",
                                            y=np.concatenate([yq, logits(Q, U[:4000]).argmax(1)]), steps=long_steps,
                                            seed=seed % 10000 + 994, W0=out["im_long|union"][0], b0=out["im_long|union"][1])
    return out
