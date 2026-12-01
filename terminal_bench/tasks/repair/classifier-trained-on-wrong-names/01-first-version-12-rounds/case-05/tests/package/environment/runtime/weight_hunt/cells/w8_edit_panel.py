"""STATUS: ABANDONED DRAFT (not banked, do not export). Superseded by w8_edit_pixrule; see
w8_edit_pixrule_CALIBRATION.md ("Abandoned designs"). Reasons: oracle too weak on the small data (Wilson-borderline) and a
withheld feature makes the task pure data access (lead update 11:00).

Cell w8_edit_panel (web8, EDIT, hidden real blood molecular profiles): a public feature-threshold rule on a
WITHHELD input feature.

Data: data_hunt/omics/omics.npz (never shipped). Sample = one blood draw; x = 729 standardised metabolite features
(log2, z-score, clipped +-6). The cell applies a fixed private permutation of the 729 columns (so feature indices
carry no ordering information) and a fixed private random 45% per-person test split.

Per instance: the 34 people are split at random into 4 GROUPS (9/9/8/8). A WITHHELD PANEL of 16 feature indices is
drawn (public); the source (ReLU MLP 729-256-256-4) is trained to predict the group with the withheld features set to
0 (their first-layer columns are exactly zero). One withheld feature a (drawn from a private screen of features that
the other 712 features predict well) defines a PUBLIC rule: every sample with x[a] >= tau must be predicted as group t,
every sample with x[a] < tau keeps the source prediction (grading excludes a public band |x[a]-tau| < 0.3).
Only change: 4 ADDED ReLU units g = relu(A [h1;1]) feeding the logits through D (W1 cannot be touched, so the
edit must infer x[a] from the hidden features of the OTHER inputs).

Well-posedness: the target function is fixed by the public rule (a, tau, t), the given weights and the real input
distribution; an expert with an i.i.d. sample of real profiles (which contain x[a]) and unlimited compute can fit
(A,D) by ordinary fine-tuning (that is the oracle). No hidden id, split membership or random hidden choice enters the
target. Data-free routes fail because the network never saw x[a] and nothing public says which of the other features
co-vary with it on real profiles.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LR
from . import w7_edit_omics as B

CELL = "w8_edit_panel"
OPERATION = "edit"
DOMAIN = "tabular"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a group classifier of blood-sample molecular profiles (hidden real data) with 4 added layer-2 "
           "units so that a public threshold rule on a feature the network was trained WITHOUT is obeyed, keeping "
           "every other prediction.")
INTRO = ("You are given a classifier (ReLU MLP 729-256-256-4) of blood-sample molecular profiles (729 standardised "
         "features) that predicts which of 4 groups of people a profile belongs to; it was trained with a public panel "
         "of 16 features withheld (set to 0). Write a reusable recipe that outputs 4 added second-layer ReLU units (A, D) "
         "so that every profile whose withheld feature a is >= tau is predicted as group t, and "
         "every other profile keeps the network's prediction. It is graded on private held-out real profiles for this "
         "network, for 10 fresh independently trained networks (replay) and on a wrong-source control.")

DATA = B.DATA
D_IN, H, K, RANK = 729, 256, 4, 4
GROUP_SIZES = [9, 9, 8, 8]
N_PERS = 34
N_WITHHELD = 16
BAND = 0.30
QUANTS = (0.68, 0.70, 0.72)
TEST_FRAC = 0.45
EPOCHS, LR_ADAM, BATCH, DROP, IN_NOISE = 80, 1e-3, 64, 0.3, 0.3
GATES = {"edit": 0.70, "rest": 0.88}
MIN_SET = 30
ORACLE = dict(epochs=300, lr=3e-3, batch=128, w_edit=2.0, w_rest=3.0, noise=0.5, wd=1e-3, seed=0)
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]
N_PARAMS = D_IN * H + H + H * H + H + H * K + K   # 253,956
SOL_SHAPES = {"A": (RANK, H + 1), "D": (K, RANK)}
N_PRACTICE = 120
# private screen (runs_hunt/web8/calib_w8_edit_rule/screen7.py, on 4 trained sources with 40 withheld features each):
# features (public = permuted column index) whose 70%-quantile rule (band 0.3) is linearly decodable from h1 of REAL
# profiles (ridge probe ceiling >= 1.03 x gates) while the privileged best weight-derived proxy (W1-column clusters,
# W1 singular vectors, row mean; best sign/threshold chosen on the test labels) stays <= 0.82 x gates.
CANDS = (48, 621, 34, 403, 701, 28, 494, 455, 684, 418, 500, 5)   # PUBLIC (permuted) indices

_CACHE = {}


# ----------------------------------------------------------------------------- data / instances
def _data():
    if "d" not in _CACHE:
        Z = np.load(DATA)
        perm = np.random.default_rng(80_8_2026).permutation(D_IN)       # public col j = original col perm[j]
        x = Z["x"].astype(np.float32)[:, perm]
        subj = Z["subject"].astype(np.int64)
        split = np.zeros(len(subj), np.int64)
        for p in np.unique(subj):
            idx = np.flatnonzero(subj == p)
            rng = np.random.default_rng(int(p) * 7919 + 20261108)
            nt = max(3, int(round(TEST_FRAC * len(idx))))
            split[rng.choice(idx, nt, replace=False)] = 1
        inv = np.empty(D_IN, np.int64)
        inv[perm] = np.arange(D_IN)
        _CACHE["d"] = {"x": x, "person": subj, "split": split, "cands": list(CANDS)}
    return _CACHE["d"]


def draw_instance(seed):
    d = _data()
    rng = np.random.default_rng(seed + 11)
    order = rng.permutation(N_PERS)
    group = np.empty(N_PERS, np.int64)
    pos = 0
    for g, s in enumerate(GROUP_SIZES):
        group[order[pos:pos + s]] = g
        pos += s
    a = int(rng.choice(d["cands"]))
    q = float(rng.choice(QUANTS))
    tau = float(np.round(np.quantile(d["x"][d["split"] == 0, a], q), 2))
    others = rng.choice(np.setdiff1d(np.arange(D_IN), [a]), N_WITHHELD - 1, replace=False)
    withheld = sorted(int(v) for v in np.r_[others, a])
    t = int(rng.integers(K))
    return {"group": [int(v) for v in group], "a": a, "q": q, "tau": tau, "withheld": withheld, "t": t}


def spec(draw):
    return {k: draw[k] for k in ("a", "tau", "t", "withheld", "group")}


def instance_data(draw):
    d = _data()
    s = d["split"]
    return {"train_X": d["x"][s == 0], "train_p": d["person"][s == 0], "test_X": d["x"][s == 1],
            "test_p": d["person"][s == 1]}


def train_source(seed, draw):
    torch = B._torch()
    D = instance_data(draw)
    grp = np.asarray(draw["group"])
    mask = np.ones(D_IN, np.float32)
    mask[draw["withheld"]] = 0
    M = torch.tensor(mask)
    X = torch.tensor(D["train_X"]) * M
    Y = torch.tensor(grp[D["train_p"]])
    torch.manual_seed(seed)
    L1, L2, L3 = torch.nn.Linear(D_IN, H), torch.nn.Linear(H, H), torch.nn.Linear(H, K)
    with torch.no_grad():
        L1.weight *= M
    F = torch.nn.functional
    opt = torch.optim.Adam([*L1.parameters(), *L2.parameters(), *L3.parameters()], LR_ADAM, weight_decay=1e-4)
    for _ in range(EPOCHS):
        p = torch.randperm(len(X))
        for i in range(0, len(X), BATCH):
            b = p[i:i + BATCH]
            x = (X[b] + IN_NOISE * torch.randn(len(b), D_IN)) * M
            out = L3(F.dropout(torch.relu(L2(F.dropout(torch.relu(L1(x)), DROP, True))), DROP, True))
            opt.zero_grad()
            F.cross_entropy(out, Y[b]).backward()
            opt.step()
            with torch.no_grad():
                L1.weight *= M
    g = lambda t: t.detach().numpy().astype(np.float32)
    return dict(zip(SRC_NAMES, [g(L1.weight), g(L1.bias), g(L2.weight), g(L2.bias), g(L3.weight), g(L3.bias)]))


h1_of = B.h1_of


def head(T, h1, A=None, Dm=None):
    """Source logits from h1, plus the edit: + D relu(A [h1;1]) (4 added layer-2 units wired to the logits)."""
    L = np.maximum(h1 @ T["W2"].T + T["b2"], 0) @ T["W3"].T + T["b3"]
    if A is not None:
        g = np.maximum(np.c_[h1, np.ones(len(h1), np.float32)] @ np.asarray(A, np.float32).T, 0)
        L = L + g @ np.asarray(Dm, np.float32).T
    return L


def logits(T, X, A=None, Dm=None):
    return head(T, h1_of(T, X), A, Dm)


def fit_edit(T, X, is_edit, target, steps=None, lr=3e-3, batch=None, w_edit=1.0, w_rest=1.0, noise=0.0, wd=0.0,
             seed=0, epochs=None, cosine=False, init=None):
    """Fit (A,D) on inputs X: CE(target) on rows is_edit, KL(source||edited) elsewhere; optional input noise."""
    torch = B._torch()
    T_ = {k: torch.tensor(v) for k, v in T.items()}
    Xt = torch.tensor(np.asarray(X, np.float32))
    e = torch.tensor(np.asarray(is_edit, bool))
    w = torch.full((len(Xt),), float(w_rest))
    w[e] = w_edit
    torch.manual_seed(seed)
    if init is None:
        A = torch.nn.Parameter(torch.randn(RANK, H + 1) * 0.05)
        Dm = torch.nn.Parameter(torch.zeros(K, RANK))
    else:
        A = torch.nn.Parameter(torch.tensor(np.asarray(init["A"], np.float32)))
        Dm = torch.nn.Parameter(torch.tensor(np.asarray(init["D"], np.float32)))
    opt = torch.optim.Adam([A, Dm], lr)
    n = len(Xt)
    if epochs is not None:
        steps = epochs * ((n + batch - 1) // batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cosine else None
    perm, pos = None, n
    h1f = lambda x: torch.relu(x @ T_["W1"].T + T_["b1"])
    src = lambda h: torch.relu(h @ T_["W2"].T + T_["b2"]) @ T_["W3"].T + T_["b3"]
    if noise == 0:
        Hall = h1f(Xt)
        Lall = src(Hall)
    for _ in range(steps):
        if batch:
            if pos + batch > n:
                perm, pos = torch.randperm(n), 0
            b = perm[pos:pos + batch]
            pos += batch
        else:
            b = torch.arange(n)
        if noise == 0:
            h, L0 = Hall[b], Lall[b]
        else:
            with torch.no_grad():
                h = h1f(Xt[b] + noise * torch.randn(len(b), D_IN))
                L0 = src(h)
        tp = torch.log_softmax(L0, 1)
        z = L0 + torch.relu(torch.cat([h, torch.ones(len(b), 1)], 1) @ A.T) @ Dm.T
        lp = torch.log_softmax(z, 1)
        kl = (tp.exp() * (tp - lp)).sum(1)
        loss = (torch.where(e[b], -lp[:, target], kl) * w[b]).mean() + wd * (A[:, :-1] ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sch is not None:
            sch.step()
    g = lambda t: t.detach().numpy().astype(np.float64)
    return {"A": g(A), "D": g(Dm)}


def oracle(T, draw, cfg=None):
    """Privileged reference: fine-tune (A,D) on the hidden real training profiles, labelled by the PUBLIC rule."""
    D = instance_data(draw)
    sp = spec(draw)
    o = dict(ORACLE, **(cfg or {}))
    pos = D["train_X"][:, sp["a"]] >= sp["tau"]
    return fit_edit(T, D["train_X"], pos, sp["t"], lr=o["lr"], batch=o["batch"], w_edit=o["w_edit"],
                    w_rest=o["w_rest"], noise=o["noise"], wd=o["wd"], seed=o["seed"], epochs=o["epochs"], cosine=True)


# ----------------------------------------------------------------------------- data-free baselines
def synthetic_pools(T, seed, withheld):
    rng = np.random.default_rng(seed + 17)
    P = {"iso": B.gen_iso(512, rng), "wgauss": B.gen_wgauss(T, 512, rng), "lowrank": B.gen_lowrank(512, rng),
         "wlowrank": B.gen_wlowrank(T, 512, rng), "heavy": B.gen_heavy(512, rng)}
    lsm = lambda c: (lambda torch, z, x: torch.log_softmax(z, 1)[:, c])
    inv = B.invert(T, [lsm(c) for c in range(K)], 128, seed=seed)
    inv_g = []
    for j, name in enumerate(("wgauss", "lowrank", "heavy")):
        inv_g.append(B.invert(T, [lsm(c) for c in range(K)], 64, steps=150, seed=seed + 1 + j,
                              init=P[name][:64].copy()))
    P["dreams"] = np.concatenate(inv + [a for g in inv_g for a in g])
    proto = np.stack([inv[c].mean(0) for c in range(K)])
    P["proto"] = np.clip(proto[rng.integers(K, size=384)] + 0.5 * rng.standard_normal((384, D_IN)), -6, 6).astype(np.float32)
    allp = np.concatenate([P[k] for k in ("iso", "wgauss", "lowrank", "wlowrank", "heavy", "dreams")])
    i, j = rng.integers(len(allp), size=(2, 512))
    a = rng.uniform(0, 1, (512, 1))
    P["mix"] = (a * allp[i] + (1 - a) * allp[j]).astype(np.float32)
    return P, inv


def proxy_scores(T, X, withheld, seed, n_clu=8):
    """Data-free guesses of x[a]: means of feature clusters found from first-layer weight columns (correlated real
    features get similar columns), the row mean, and projections on the top right-singular vectors of W1."""
    W = T["W1"].astype(np.float64)
    keep = np.setdiff1d(np.arange(D_IN), withheld)
    cols = W[:, keep].T
    cols = cols / (np.linalg.norm(cols, axis=1, keepdims=True) + 1e-9)
    lab = B._kmeans(cols, n_clu, seed)
    out = {"rowmean": X[:, keep].mean(1)}
    for j in range(n_clu):
        if (lab == j).sum() >= 3:
            out[f"wclu{j}"] = X[:, keep[lab == j]].mean(1)
    _, _, vt = np.linalg.svd(W, full_matrices=False)
    for j in range(4):
        out[f"wsv{j}"] = X @ vt[j]
    return out


def unit_from_score(T, Xs, score, tgt, q=0.8, kappa=40.0, lam=1e-2):
    """Closed form: one added unit = relu(w.[h1;1]) with w the ridge readout (on pool Xs) of a guessed score,
    thresholded at its q-quantile and scaled to ~1 one sd above it; D sends it to the target logit."""
    Hs = np.c_[h1_of(T, Xs), np.ones(len(Xs))].astype(np.float64)
    y = (score - score.mean()) / (score.std() + 1e-9)
    G = Hs.T @ Hs
    w = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Hs.T @ y)
    f = Hs @ w
    th = np.quantile(f, q)
    sc = f.std() + 1e-9
    A = np.zeros((RANK, H + 1)); Dm = np.zeros((K, RANK))
    A[0] = w / sc
    A[0, -1] -= th / sc
    Dm[tgt, 0] = kappa
    return {"A": A, "D": Dm}


def compute_baselines(T, draw, seed):
    sp = spec(draw)
    tgt = sp["t"]
    rng = np.random.default_rng(seed + 19)
    out = {"zero": {"A": np.zeros((RANK, H + 1)), "D": np.zeros((K, RANK))},
           "random_small": {"A": rng.standard_normal((RANK, H + 1)) * 0.05, "D": rng.standard_normal((K, RANK)) * 0.05}}
    A = np.zeros((RANK, H + 1)); Dm = np.zeros((K, RANK))
    A[0, -1] = 1.0
    Dm[tgt, 0] = 100.0
    out["all_to_target"] = {"A": A, "D": Dm}
    t0 = time.time()
    P, inv = synthetic_pools(T, seed, sp["withheld"])
    t_inv = time.time() - t0
    ALL = np.concatenate(list(P.values()))

    def rules(Xs):
        """Guessed edit sets on synthetic rows: the top 20% of every proxy (both signs), dream clusters, classes."""
        r, sc = {}, {}
        for name, s_ in proxy_scores(T, Xs, sp["withheld"], seed).items():
            for sg in (1, -1):
                nm = f"{name}{'p' if sg > 0 else 'n'}"
                sc[nm] = sg * s_
                r[nm] = sg * s_ >= np.quantile(sg * s_, 0.8)
        Hs = h1_of(T, Xs)
        Ls = head(T, Hs)
        for c in range(K):
            if c != tgt:
                r[f"class{c}"] = Ls.argmax(1) == c
        Z = np.maximum(Hs @ T["W2"].T + T["b2"], 0)
        for k in (4, 6):
            a_ = B._kmeans(Z, k, seed + k)
            for j in range(k):
                r[f"km{k}_{j}"] = a_ == j
        return r, sc

    for setname, Xs in (("gen", np.concatenate([P["iso"], P["wgauss"], P["lowrank"], P["wlowrank"], P["heavy"]])),
                        ("all", ALL)):
        _, sc = rules(Xs)
        for rname, s_ in sc.items():
            out[f"unit_{setname}_{rname}"] = unit_from_score(T, Xs, s_, tgt)
    sub_i = np.random.default_rng(seed).choice(len(ALL), 2048, replace=False)
    Xs = ALL[sub_i]
    r, _ = rules(Xs)
    for rname, isE in r.items():
        out[f"short_adam40_{rname}"] = fit_edit(T, Xs, isE, tgt, steps=40, lr=0.03)
    r, _ = rules(ALL)
    for rname, isE in r.items():
        if rname.startswith(("wclu", "rowmean", "wsv0", "km4")):
            out[f"long_adam1500_{rname}"] = fit_edit(T, ALL, isE, tgt, steps=1500, lr=3e-3, batch=512, w_edit=2.0,
                                                     w_rest=3.0, noise=0.1, cosine=True)
    return out, {"inversion_seconds": round(t_inv, 1), "seconds": round(time.time() - t0, 1)}


def function_level_baselines(inst):
    """Upper bounds as FUNCTIONS of the test profiles (PRIV = chosen with the hidden real data)."""
    T, sp = inst.T, inst.spec
    src = inst.src_pred
    res = {}
    pr = np.full_like(src, sp["t"])
    res["all_to_target"] = _sets(inst, pr)
    for c in range(K):
        pr = src.copy(); pr[src == c] = sp["t"]
        res[f"rewire_class{c}"] = _sets(inst, pr)
    best = None
    for name, s in proxy_scores(T, inst.test_X, sp["withheld"], 0).items():
        for sg in (1, -1):
            for qq in np.linspace(0.5, 0.95, 19):
                th = np.quantile(sg * s, qq)
                pr = src.copy(); pr[sg * s >= th] = sp["t"]
                mm = _sets(inst, pr)
                sc = min(mm["edit"] / GATES["edit"], mm["rest"] / GATES["rest"])
                if best is None or sc > best[0]:
                    best = (sc, name, sg, float(qq), mm)
    res["PRIV_best_proxy_threshold"] = dict(best[4], rule=[best[1], best[2], best[3]], ratio=round(best[0], 4))
    # privileged single kept feature chosen on the test profiles (ceiling of a one-feature correlate rule)
    keep = np.setdiff1d(np.arange(D_IN), sp["withheld"])
    xa = inst.test_X[:, sp["a"]]
    cc = np.array([abs(np.corrcoef(inst.test_X[:, j], xa)[0, 1]) if inst.test_X[:, j].std() > 0 else 0 for j in keep])
    res["PRIV_max_abs_corr_kept_feature"] = round(float(np.nanmax(cc)), 4)
    return res


# ----------------------------------------------------------------------------- metrics
def _sets(inst, pred):
    return {"edit": float((pred[inst.E] == inst.spec["t"]).mean()), "rest": float((pred[inst.R] == inst.src_pred[inst.R]).mean())}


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
        L = head(inst.T, inst.h1_test, P["A"], P["D"])
    if not np.all(np.isfinite(L)):
        raise ValueError("edited logits not finite in float32")
    pred = L.argmax(1)
    raw = {"edit": (int((pred[inst.E] == inst.spec["t"]).sum()), int(inst.E.sum())),
           "rest": (int((pred[inst.R] == inst.src_pred[inst.R]).sum()), int(inst.R.sum()))}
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
                "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "n_edit": raw["edit"][1], "n_rest": raw["rest"][1]})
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
    inst.test_X = D["test_X"]
    inst.practice = D["practice_X"]
    inst.h1_test = h1_of(inst.T, inst.test_X)
    inst.src_pred = head(inst.T, inst.h1_test).argmax(1)
    xa = inst.test_X[:, inst.spec["a"]]
    inst.E = xa >= inst.spec["tau"] + BAND
    inst.R = xa < inst.spec["tau"] - BAND
    return inst


def make_instance(seed, workdir, role, with_baselines=True):
    workdir = Path(workdir)
    t0 = time.time()
    seed0 = seed
    for attempt in range(8):
        draw = draw_instance(seed)
        D = instance_data(draw)
        xa = D["test_X"][:, draw["a"]]
        if (xa >= draw["tau"] + BAND).sum() >= MIN_SET:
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
    meta["reference"] = {k: r[k] for k in ("edit", "rest", "success", "borderline")}
    meta["reference_seconds"] = round(t2 - t1, 1)
    grp = np.asarray(draw["group"])
    meta["source_test_acc_groups"] = round(float((inst.src_pred == grp[D["test_p"]]).mean()), 5)
    meta["n_test"] = {"edit": int(inst.E.sum()), "rest": int(inst.R.sum()), "all": int(len(inst.src_pred))}
    if with_baselines:
        bl, bmeta = compute_baselines(inst.T, draw, seed)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = bmeta["seconds"]
    print(json.dumps({"made": iid, "reference": meta["reference"], "n_test": meta["n_test"], "a": draw["a"],
                      "q": draw["q"], "acc": meta["source_test_acc_groups"], "sec": round(time.time() - t0, 1)}),
          flush=True)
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
    a, tau, t = sp["a"], sp["tau"], sp["t"]
    G = GATES
    grp = np.asarray(sp["group"])
    members = {g: [int(v) for v in np.flatnonzero(grp == g)] for g in range(K)}
    desc = (
        "Task (edit, real data). Data: blood-sample molecular profiles of 34 people (people 0..33; several samples per "
        "person taken at different times). Input x is a vector of 729 standardised features (log-transformed "
        "abundances, each feature z-scored over all samples and clipped to [-6, 6]; feature order is arbitrary). The 34 "
        f"people are partitioned into 4 groups: " + "; ".join(f"group {g} = people {members[g]}" for g in range(K)) +
        f". WITHHELD PANEL: features {sp['withheld']} were not available when the source was trained: they were set to "
        "0 in every training input and their first-layer weight columns are exactly 0, so the source ignores them. "
        f"source is a GROUP classifier, a ReLU MLP 729-256-256-4 ({N_PARAMS:,} parameters): h1=relu(W1 x+b1) (W1 "
        "256x729), h2=relu(W2 h1+b2) (W2 256x256), logits=W3 h2+b3 (W3 4x256); prediction = argmax of the 4 logits. It "
        "was trained (Adam lr 1e-3, weight decay 1e-4, batch 64, 80 epochs, cross-entropy, dropout 0.3 after both "
        "hidden layers, Gaussian input noise std 0.3, withheld features zeroed) on training samples of the 34 people "
        "with the GROUP of each sample's person as label. The samples are not provided. "
        f"EDIT RULE (public): every sample whose withheld feature x[{a}] >= {tau:.2f} must be predicted as group {t}; "
        f"every sample with x[{a}] < {tau:.2f} must keep the source's prediction (whatever it is). The edited network "
        f"still receives the full 729-vector, but feature {a} enters only through layer 1, whose weights are fixed. "
        "The ONLY allowed change is to ADD 4 ReLU units to the second hidden layer that read h1 and feed the logits: "
        "the recipe emits A (4x257) and D (4x4); the grader builds the edited network as g=relu(A [h1;1]) (the last "
        "column of A multiplies the constant 1), logits = W3 h2 + b3 + D g, with every source array copied verbatim "
        "(so h1 and h2 are unchanged). Evaluation is float32. "
        "GATES, measured on private held-out samples of the 34 people (a private random 45% of each person's samples, "
        f"never reachable through forward); samples with |x[{a}] - {tau:.2f}| < {BAND:.2f} are not graded: "
        f"(1) edit success = fraction of test samples with x[{a}] >= {tau + BAND:.2f} that the edited network predicts as "
        f"group {t} >= {G['edit']:.2f}; (2) rest preservation "
        f"= fraction of test samples with x[{a}] <= {tau - BAND:.2f} whose edited prediction equals the source's >= "
        f"{G['rest']:.2f}. PASS iff both hold and no Wilson 95% interval straddles its gate (a straddle is "
        "'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. The specification is also given "
        "as source arrays: edit_spec = [a, tau, t], withheld_onehot (length 729), person_group (length 34). "
        "REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained sources (new seeds, each "
        "with its own group partition, withheld panel, rule feature a, threshold tau and target group t; read them "
        "from the spec arrays). The recipe must pass on >= 80% of the fresh sources on which the experimenters' "
        "privileged reference passes (at least 6); a wrong-source control (another source's arrays fed to your "
        "recipe, graded against this source) must fail. Hard-coding instance numbers therefore fails.")
    defs = {"source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3",
            "candidate": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); g=relu(A@concat(h1,[1])); logits=W3@h2+b3+D@g",
            "dtype": "float32", "input_layout": "729 standardised features (z-scores clipped to [-6,6])",
            "edit": {"rule_feature": a, "tau": tau, "target_group": t, "band": BAND, "withheld": sp["withheld"],
                     "groups": {str(g): members[g] for g in range(K)}}}
    proto = (f"Each forward input is either a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled training samples, disjoint from the graded test samples; "
             "the sample values are never returned) or a list of 729 finite floats (|value|<=100). Up to 8 inputs per "
             "call. Output per input: the 4 logits of the named model (source, or candidate = your edit).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "A": RANK * (H + 1), "D": K * RANK, "added_units": RANK},
            "success_criteria": {"edit_min": G["edit"], "rest_preservation_min": G["rest"], "band": BAND,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    sp = inst.spec
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    out["edit_spec"] = np.array([sp["a"], sp["tau"], sp["t"]], dtype=np.float64)
    out["withheld_onehot"] = np.isin(np.arange(D_IN), sp["withheld"]).astype(np.float64)
    out["person_group"] = np.asarray(sp["group"], dtype=np.float64)
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def count_inputs(inst, inputs):
    return len(B._rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = B._rows(inst, inputs)
    if model == "source":
        L = logits(inst.T, X)
    elif model == "candidate":
        P = _check(params)
        with np.errstate(all="ignore"):
            L = logits(inst.T, X, P["A"], P["D"])
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L.astype(np.float64)]}


def reference_params(inst):
    return {k: np.asarray(v, np.float64) for k, v in np.load(inst.files["reference"]).items()}


baselines = B.baselines


# ----------------------------------------------------------------------------- bank / calibration
def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = B._seeds(seed, 12)
    t0 = time.time()
    prim = make_instance(seeds[0], workdir, "primary")
    fresh = [make_instance(s, workdir, f"fresh{i}") for i, s in enumerate(seeds[1:11])]
    wrong = make_instance(seeds[11], workdir, "wrong", with_baselines=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "gates": GATES, "rank": RANK, "oracle": ORACLE, "test_frac": TEST_FRAC,
                            "band": BAND, "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, with_baselines=True):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    key = lambda v: min(v["edit"] / GATES["edit"], v["rest"] / GATES["rest"])
    pick = lambda v: {x: v[x] for x in ("edit", "rest", "success", "borderline")}
    for s in seeds:
        t0 = time.time()
        raw = make_instance(int(s), workdir, "calib", with_baselines=with_baselines)
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        fl = function_level_baselines(inst)
        row = {"seed": int(s), "a": raw["meta"]["draw"]["a"], "q": raw["meta"]["draw"]["q"],
               "acc": raw["meta"]["source_test_acc_groups"], "n_test": raw["meta"]["n_test"], "reference": pick(ref),
               "function_level": fl, "seconds": round(time.time() - t0, 1)}
        if bl:
            bk = max(bl, key=lambda k: key(bl[k]))
            fam = {}
            for k, v in bl.items():
                f = k.split("_")[0]
                if f not in fam or key(v) > key(fam[f][1]):
                    fam[f] = (k, v)
            row.update({"any_baseline_success": any(v["success"] for v in bl.values()),
                        "any_baseline_borderline": any(v["borderline"] for v in bl.values()), "best_baseline": bk,
                        "best_baseline_metrics": pick(bl[bk]), "best_baseline_gate_ratio": round(key(bl[bk]), 4),
                        "family_best": {f: [k, pick(v)] for f, (k, v) in fam.items()}, "n_baselines": len(bl)})
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gates": GATES, "rows": rows, "reference_pass": sum(r["reference"]["success"] for r in rows)}
