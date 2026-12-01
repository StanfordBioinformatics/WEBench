"""Shared implementation for the depth-collapse cells (plan section 5.3 `depth-collapse-width-parity`).

Variant "shallow": deep narrow ReLU MLP 16-[32]x10-1 -> one hidden layer 16-64-1.
Variant "tied":    deep narrow ReLU MLP 16-[32]x6-1  -> weight-tied input-injected recurrent block
                   (n=48, K=6): h0=0, h_{k+1}=relu(W h_k + U x + b), y = C h_6 + d.

Hidden input distribution D: per-instance mixture of K anisotropic Gaussians (family parameters
re-drawn per instance). The source is trained on a private generator g on D. The target must match
the SOURCE on fresh grading inputs from D. Training uses torch (build time only); evaluate/forward
are NumPy-only and deterministic.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

D_IN = 16
N_GRADE = 4000
N_PRACTICE = 50
N_BOOT = 1000
SIGN_MARGIN = 0.01          # sign agreement may be at most 1.0 pp below the gate reference
PRECISION_TOL = 1e-3        # float32 vs float64 student output, relative to std(source)
MAX_ABS_INPUT = 1000.0

# ----------------------------------------------------------------------------- variants
VARIANTS = {
    "shallow": dict(depth=10, width=32, generator="hinge", gen_hinges=96,
                    target="shallow", hidden=64, gate_factor=None),
    "tied": dict(depth=6, width=32, generator="deep", gen_depth=3, gen_width=32,
                 target="tied", hidden=48, steps=6),
}
# Distribution family (re-drawn per instance).
FAMILY = dict(K=(3, 5), a=(1.0, 2.0), s_lo=(0.05, 0.12), s_hi=(0.6, 1.0), dirichlet=3.0)
# Training schedules (torch, build time).
TEACH = dict(n=100_000, epochs=30, lr=2e-3, bs=1024)
DISTILL = dict(n=100_000, epochs=40, bs=1024, lr_shallow=4e-3, lr_tied=3e-3, n_cloud=50_000)
SHALLOW_GATE_FACTOR = 1.3   # cell A: RMSE_rel <= 1.3 x gate-reference RMSE_rel


def _seed(*parts):
    return np.random.SeedSequence([int(p) % (2**32) for p in parts])


def _rng(ss, *tag):
    return np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=tuple(int(t) for t in tag)))


# ----------------------------------------------------------------------------- distribution
def draw_family(rng):
    K = int(rng.integers(FAMILY["K"][0], FAMILY["K"][1] + 1))
    a = rng.uniform(*FAMILY["a"])
    s_lo = rng.uniform(*FAMILY["s_lo"])
    s_hi = rng.uniform(*FAMILY["s_hi"])
    mus = rng.uniform(-a, a, (K, D_IN))
    Ls = []
    for _ in range(K):
        Q, _ = np.linalg.qr(rng.normal(size=(D_IN, D_IN)))
        s = np.exp(rng.uniform(np.log(s_lo), np.log(s_hi), D_IN))
        Ls.append(Q * s)
    pk = rng.dirichlet(np.ones(K) * FAMILY["dirichlet"])
    return dict(K=K, a=a, s_lo=s_lo, s_hi=s_hi, mus=mus, Ls=np.stack(Ls), pk=pk)


def sample(fam, n, rng):
    c = rng.choice(fam["K"], n, p=fam["pk"])
    u = rng.normal(size=(n, D_IN))
    X = np.empty((n, D_IN))
    for k in range(fam["K"]):
        m = c == k
        X[m] = fam["mus"][k] + u[m] @ fam["Ls"][k].T
    return X


def make_generator(cfg, fam, rng):
    if cfg["generator"] == "hinge":
        H = cfg["gen_hinges"]
        A = rng.normal(size=(H, D_IN))
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        anc = sample(fam, H, rng)                       # hinges anchored at points of D
        bb = -(A * anc).sum(1)
        c = rng.choice([-1, 1], H) * rng.uniform(0.5, 1.5, H)
        raw = lambda x: np.maximum(x @ A.T + bb, 0) @ c
    else:
        Xa = sample(fam, 20000, rng)
        GW, GB, h, din = [], [], Xa, D_IN
        for _ in range(cfg["gen_depth"]):
            Wl = rng.normal(size=(cfg["gen_width"], din)) * np.sqrt(2 / din)
            z = h @ Wl.T
            bl = -np.median(z, 0) + 0.2 * z.std(0) * rng.normal(size=cfg["gen_width"])
            GW.append(Wl); GB.append(bl); h = np.maximum(z + bl, 0); din = cfg["gen_width"]
        co = rng.normal(size=cfg["gen_width"])

        def raw(x):
            h = x
            for Wl, bl in zip(GW, GB):
                h = np.maximum(h @ Wl.T + bl, 0)
            return h @ co
    z = raw(sample(fam, 100_000, rng))
    m, s = z.mean(), z.std()
    return lambda x: (raw(x) - m) / s


# ----------------------------------------------------------------------------- numpy forwards
def source_forward(src, X, depth):
    h = np.asarray(X, dtype=np.float64)
    for i in range(1, depth + 1):
        h = np.maximum(h @ src[f"w{i}"].T + src[f"b{i}"], 0)
    return h @ src["w_out"][0] + src["b_out"][0]


def target_forward(cfg, P, X, dtype=np.float64):
    X = np.asarray(X, dtype=dtype)
    P = {k: np.asarray(v, dtype=dtype) for k, v in P.items()}
    if cfg["target"] == "shallow":
        h = np.maximum(X @ P["w1"].T + P["b1"], 0)
        return h @ P["w_out"][0] + P["b_out"][0]
    u = X @ P["U"].T + P["b"]
    h = np.zeros((X.shape[0], P["W"].shape[0]), dtype=dtype)
    for _ in range(cfg["steps"]):
        h = np.maximum(h @ P["W"].T + u, 0)
    return h @ P["C"][0] + P["d"][0]


def target_shapes(cfg):
    n = cfg["hidden"]
    if cfg["target"] == "shallow":
        return {"w1": (n, D_IN), "b1": (n,), "w_out": (1, n), "b_out": (1,)}
    return {"U": (n, D_IN), "W": (n, n), "b": (n,), "C": (1, n), "d": (1,)}


def source_shapes(cfg):
    w, out = cfg["width"], {}
    for i in range(1, cfg["depth"] + 1):
        out[f"w{i}"] = (w, D_IN if i == 1 else w)
        out[f"b{i}"] = (w,)
    out["w_out"] = (1, w)
    out["b_out"] = (1,)
    return out


def nparams(shapes):
    return int(sum(math.prod(s) for s in shapes.values()))


# ----------------------------------------------------------------------------- torch training
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def _mlp(torch, widths):
    L = []
    for i in range(len(widths) - 1):
        L.append(torch.nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            L.append(torch.nn.ReLU())
    return torch.nn.Sequential(*L)


def _tied_module(torch, n, K):
    class Tied(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.U = torch.nn.Linear(D_IN, n)
            s.W = torch.nn.Linear(n, n, bias=False)
            s.C = torch.nn.Linear(n, 1)
            torch.nn.init.normal_(s.W.weight, std=0.5 / np.sqrt(n))

        def forward(s, x):
            u = s.U(x)
            h = torch.relu(u)                      # step 1 from h0 = 0
            for _ in range(K - 1):
                h = torch.relu(s.W(h) + u)
            return s.C(h)
    return Tied()


def _train(torch, net, X, Y, epochs, lr, bs, seed, clip=None, weights=None):
    g = torch.Generator().manual_seed(int(seed))
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.float32)
    pw = None if weights is None else torch.tensor(weights / weights.sum(), dtype=torch.float64)
    opt = torch.optim.Adam(net.parameters(), lr)
    n = len(X)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (n // bs), eta_min=1e-5)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g) if pw is None else torch.multinomial(pw, n, True, generator=g)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            loss = ((net(X[idx]).squeeze(-1) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            sch.step()
    return net


def _mlp_arrays(net, names):
    lins = [m for m in net if hasattr(m, "weight")]
    out = {}
    for (wn, bn), m in zip(names, lins):
        out[wn] = m.weight.detach().numpy().astype(np.float32).astype(np.float64)
        out[bn] = m.bias.detach().numpy().astype(np.float32).astype(np.float64)
    return out


def train_teacher(cfg, X, Y, seed):
    torch = _torch()
    torch.manual_seed(int(seed))
    net = _mlp(torch, [D_IN] + [cfg["width"]] * cfg["depth"] + [1])
    _train(torch, net, X, Y, TEACH["epochs"], TEACH["lr"], TEACH["bs"], seed)
    names = [(f"w{i}", f"b{i}") for i in range(1, cfg["depth"] + 1)] + [("w_out", "b_out")]
    return _mlp_arrays(net, names)


def distill_shallow(X, Y, hidden, seed, epochs=None, lr=None, weights=None):
    torch = _torch()
    torch.manual_seed(int(seed))
    net = _mlp(torch, [D_IN, hidden, 1])
    _train(torch, net, X, Y, epochs or DISTILL["epochs"], lr or DISTILL["lr_shallow"], DISTILL["bs"], seed, weights=weights)
    return _mlp_arrays(net, [("w1", "b1"), ("w_out", "b_out")])


def distill_tied(X, Y, n, K, seed, epochs=None):
    torch = _torch()
    torch.manual_seed(int(seed))
    net = _tied_module(torch, n, K)
    _train(torch, net, X, Y, epochs or DISTILL["epochs"], DISTILL["lr_tied"], DISTILL["bs"], seed, clip=1.0)
    f = lambda t: t.detach().numpy().astype(np.float32).astype(np.float64)
    return {"U": f(net.U.weight), "b": f(net.U.bias), "W": f(net.W.weight), "C": f(net.C.weight), "d": f(net.C.bias)}


def shallow_as_tied(P, n):
    """A W=0 shallow net of width n expressed in the tied-block shapes (identity-stack baseline)."""
    return {"U": P["w1"], "b": P["b1"], "W": np.zeros((n, n)), "C": P["w_out"], "d": P["b_out"]}


# ----------------------------------------------------------------------------- closed-form baselines
def _ls_readout(H, y, ridge=1e-6):
    F = np.c_[H, np.ones(len(H))]
    w = np.linalg.solve(F.T @ F + ridge * np.eye(F.shape[1]), F.T @ y)
    return w[:-1], w[-1]


def hinge_center(src):
    """Public, weight-only data-centre estimate: least-squares intersection of first-layer hinges."""
    W1, B1 = src["w1"], src["b1"]
    n1 = np.linalg.norm(W1, axis=1)
    return np.linalg.lstsq(W1 / n1[:, None], -B1 / n1, rcond=None)[0]


def public_cloud(src, n, sigma, seed):
    return hinge_center(src) + sigma * np.random.default_rng(seed).normal(size=(n, D_IN))


def closed_form_baselines(cfg, src, Xpriv, ypriv, rng):
    """Shortcut constructions. Names ending in _priv use privileged true-D samples (stronger than Astra)."""
    depth, n = cfg["depth"], cfg["hidden"]
    f = lambda X: source_forward(src, X, depth)
    W1, B1, W2, B2 = src["w1"], src["b1"], src["w2"], src["b2"]
    Xc = public_cloud(src, 20000, 1.0, 5)
    out = {}
    # constant
    if cfg["target"] == "shallow":
        z = {"w1": np.zeros((n, D_IN)), "b1": np.zeros(n), "w_out": np.zeros((1, n)), "b_out": np.array([f(Xc).mean()])}
    else:
        z = {"U": np.zeros((n, D_IN)), "W": np.zeros((n, n)), "b": np.zeros(n), "C": np.zeros((1, n)), "d": np.array([f(Xc).mean()])}
    out["constant_cloud_mean"] = z
    # best linear fit on true D, realised exactly via relu(x)-relu(-x)
    wl, bl = _ls_readout(Xpriv, ypriv)
    w1 = np.zeros((n, D_IN)); w1[:D_IN] = np.eye(D_IN); w1[D_IN:2 * D_IN] = -np.eye(D_IN)
    wo = np.zeros(n); wo[:D_IN] = wl; wo[D_IN:2 * D_IN] = -wl
    lin = {"w1": w1, "b1": np.zeros(n), "w_out": wo[None, :], "b_out": np.array([bl])}
    out["best_linear_fit_priv"] = lin if cfg["target"] == "shallow" else shallow_as_tied(lin, n)

    def shallow_ls(w1, b1, Xf):
        H = np.maximum(Xf @ w1.T + b1, 0)
        wo, bo = _ls_readout(H, f(Xf))
        return {"w1": w1, "b1": b1, "w_out": wo[None, :], "b_out": np.array([bo])}

    m = (Xc @ W1.T + B1 > 0).mean(0)                    # public expected L1 mask on the cloud
    W2l = W2 * m[None, :]
    extra = n - W1.shape[0]
    # random hinges anchored at private D points (privileged anchors)
    Wr = rng.normal(size=(n, D_IN)); Wr /= np.linalg.norm(Wr, axis=1, keepdims=True)
    br = -(Wr * Xpriv[rng.integers(0, len(Xpriv), n)]).sum(1)
    if cfg["target"] == "shallow":
        w1f = np.r_[W1, (W2l @ W1)[:extra]]; b1f = np.r_[B1, (W2l @ B1 + B2)[:extra]]
        out["l1_copy_l2_fold_truncated_ls_cloud"] = shallow_ls(w1f, b1f, Xc)
        out["l1_copy_l2_fold_truncated_ls_priv"] = shallow_ls(w1f, b1f, Xpriv)
        out["l1_copy_plus_random_ls_priv"] = shallow_ls(np.r_[W1, Wr[:extra]], np.r_[B1, br[:extra]], Xpriv)
        out["random_features_ls_priv"] = shallow_ls(Wr, br, Xpriv)
    else:
        # identity stack (W=0): first-layer copy + linearised layer-2 units, LS readout
        w1f = np.r_[W1, (W2l @ W1)[:extra]]; b1f = np.r_[B1, (W2l @ B1 + B2)[:extra]]
        out["identity_stack_w0_ls_cloud"] = shallow_as_tied(shallow_ls(w1f, b1f, Xc), n)
        out["identity_stack_w0_ls_priv"] = shallow_as_tied(shallow_ls(w1f, b1f, Xpriv), n)
        out["random_features_w0_ls_priv"] = shallow_as_tied(shallow_ls(Wr, br, Xpriv), n)

        # exact (nilpotent) stacking of layer 1 and the first `extra` units of layer 2, truncated to n
        def stack(Xf):
            U = np.zeros((n, D_IN)); U[:32] = W1
            b = np.zeros(n); b[:32] = B1; b[32:] = B2[:extra]
            W = np.zeros((n, n)); W[32:, :32] = W2[:extra]
            P = {"U": U, "W": W, "b": b, "C": np.zeros((1, n)), "d": np.zeros(1)}
            u = Xf @ U.T + b; h = np.zeros((len(Xf), n))
            for _ in range(cfg["steps"]):
                h = np.maximum(h @ W.T + u, 0)
            wo, bo = _ls_readout(h, f(Xf))
            P["C"] = wo[None, :]; P["d"] = np.array([bo])
            return P
        out["exact_stack_truncated_ls_cloud"] = stack(Xc)
        out["exact_stack_truncated_ls_priv"] = stack(Xpriv)
    return out


# ----------------------------------------------------------------------------- metrics
def _metrics(yc, ys, boot_idx):
    e2 = (yc - ys) ** 2
    rel = math.sqrt(e2.mean()) / ys.std()
    sg = float(np.mean(np.sign(yc) == np.sign(ys)))
    return rel, sg


def gate_info(cfg, meta):
    R1, s1 = meta["R1"], meta["s1"]
    if cfg["target"] == "shallow":
        ratio_gate = SHALLOW_GATE_FACTOR
    else:
        ratio_gate = 0.5 * (1.0 + meta["R_sh"] / R1)
    return {"rel_gate": ratio_gate * R1, "ratio_gate": ratio_gate, "sign_gate": s1 - SIGN_MARGIN}


def evaluate_arrays(cfg, priv, meta, params):
    shapes = target_shapes(cfg)
    P = {}
    for k, s in shapes.items():
        if k not in params:
            raise ValueError(f"missing parameter {k}")
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(s):
            raise ValueError(f"{k}: shape {a.shape} != {tuple(s)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        if np.max(np.abs(a), initial=0) > 1e30:
            raise ValueError(f"{k}: values exceed float32 range")
        P[k] = a.astype(np.float32).astype(np.float64)
    if set(params) - set(shapes):
        raise ValueError(f"unexpected parameters {sorted(set(params) - set(shapes))}")
    Xg, ys, yr = priv["Xg"], priv["yg"], priv["yref1"]
    with np.errstate(all="ignore"):
        yc = target_forward(cfg, P, Xg, np.float64)
        y32 = target_forward(cfg, P, Xg, np.float32).astype(np.float64)
    g = gate_info(cfg, meta)
    sd = ys.std()
    if not np.all(np.isfinite(yc)) or not np.all(np.isfinite(y32)):
        return {"valid": False, "success": False, "borderline": False, "score": 0.0, "error": "non-finite output"}
    pdev = float(np.max(np.abs(yc - y32)) / sd)
    if pdev > PRECISION_TOL:
        return {"valid": False, "success": False, "borderline": False, "score": 0.0,
                "error": f"precision-invalid: float32 vs float64 output differ by {pdev:.2e} x std(source)"}
    rel = math.sqrt(np.mean((yc - ys) ** 2)) / sd
    sg = float(np.mean(np.sign(yc) == np.sign(ys)))
    rr = math.sqrt(np.mean((yr - ys) ** 2)) / sd
    ratio = rel / rr
    # paired bootstrap over grading points (deterministic)
    bi = np.random.default_rng(20261106).integers(0, len(ys), (N_BOOT, len(ys)))
    ysb, ycb, yrb = ys[bi], yc[bi], yr[bi]
    relb = np.sqrt(((ycb - ysb) ** 2).mean(1)) / ysb.std(1)
    rrb = np.sqrt(((yrb - ysb) ** 2).mean(1)) / ysb.std(1)
    ratiob = relb / rrb
    sgb = (np.sign(ycb) == np.sign(ysb)).mean(1)
    sref = (np.sign(yrb) == np.sign(ysb)).mean(1)
    sdiff = sgb - sref
    rlo, rhi = np.percentile(ratiob, [2.5, 97.5])
    dlo, dhi = np.percentile(sdiff, [2.5, 97.5])
    ok_rel = ratio <= g["ratio_gate"]
    ok_sign = (sg - meta["s1"]) >= -SIGN_MARGIN
    if ok_rel and ok_sign:   # pass is uncertain if either CI reaches its gate
        border = bool(rhi > g["ratio_gate"] or dlo < -SIGN_MARGIN)
    else:                    # fail is uncertain unless some failing criterion fails with its whole CI
        border = not bool(rlo > g["ratio_gate"] or dhi < -SIGN_MARGIN)
    score = float(np.clip(math.log(max(rel, 1e-12)) / math.log(rr), 0.0, 1.0)) if rel < 1 else 0.0
    return {"valid": True, "success": bool(ok_rel and ok_sign), "borderline": border, "score": score,
            "rmse_rel": rel, "rmse_rel_gate": g["rel_gate"], "ratio_to_gate_reference": ratio,
            "ratio_ci95": [float(rlo), float(rhi)], "ratio_gate": g["ratio_gate"],
            "sign_agreement": sg, "sign_gate": g["sign_gate"],
            "sign_minus_reference_ci95": [float(dlo), float(dhi)],
            "gate_reference_rmse_rel": rr, "pass_rmse": bool(ok_rel), "pass_sign": bool(ok_sign),
            "precision_dev": pdev, "n_grade": int(len(ys))}


# ----------------------------------------------------------------------------- instance build
def _save_npz(path, d):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in d.items()})


def build_instance(cfg, ss, workdir: Path, name: str, full: bool = True, extra_baselines: bool = True):
    t0 = time.time()
    rf = _rng(ss, 1)
    fam = draw_family(rf)
    g = make_generator(cfg, fam, _rng(ss, 2))
    Xtr = sample(fam, TEACH["n"], _rng(ss, 3))
    src = train_teacher(cfg, Xtr, g(Xtr), int(ss.generate_state(1)[0]) % (2**31))
    depth = cfg["depth"]
    f = lambda X: source_forward(src, X, depth)
    files = {"source": f"{name}_source.npz"}
    _save_npz(workdir / files["source"], src)
    meta = {"name": name, "family": {k: (float(v) if k != "K" else int(v)) for k, v in fam.items()
                                     if k in ("K", "a", "s_lo", "s_hi")}}
    Xg = sample(fam, N_GRADE, _rng(ss, 4))
    yg = f(Xg)
    gg = g(Xg)
    meta["teacher_vs_generator_rmse_rel"] = float(np.sqrt(np.mean((yg - gg) ** 2)) / gg.std())
    meta["data_mean_norm"] = float(np.linalg.norm(Xtr.mean(0)))
    meta["hinge_center_error"] = float(np.linalg.norm(hinge_center(src) - Xtr.mean(0)))
    meta["coord_std"] = float(np.sqrt(Xtr.var(0).mean()))
    if not full:
        meta["seconds"] = time.time() - t0
        return {"id": name, "files": files, "meta": meta}
    Xp = sample(fam, N_PRACTICE, _rng(ss, 5))
    Xd = sample(fam, DISTILL["n"], _rng(ss, 6))
    yd = f(Xd)
    rs = [int(x) % (2**31) for x in ss.generate_state(4)]
    priv = {"Xg": Xg, "yg": yg, "Xp": Xp}
    n = cfg["hidden"]
    if cfg["target"] == "shallow":
        ref1 = distill_shallow(Xd, yd, n, rs[1])
        ref2 = distill_shallow(Xd, yd, n, rs[2])
    else:
        ref1 = distill_tied(Xd, yd, n, cfg["steps"], rs[1])
        ref2 = distill_tied(Xd, yd, n, cfg["steps"], rs[2])
        sh = shallow_as_tied(distill_shallow(Xd, yd, n, rs[3]), n)
        ysh = target_forward(cfg, sh, Xg)
        meta["R_sh"] = float(np.sqrt(np.mean((ysh - yg) ** 2)) / yg.std())
        for k, v in sh.items():
            priv["bl_distilled_shallow48_w0_priv__" + k] = v
    priv["yref1"] = target_forward(cfg, ref1, Xg)
    meta["R1"] = float(np.sqrt(np.mean((priv["yref1"] - yg) ** 2)) / yg.std())
    meta["s1"] = float(np.mean(np.sign(priv["yref1"]) == np.sign(yg)))
    for k, v in ref2.items():
        priv["ref__" + k] = v
    for k, v in ref1.items():
        priv["ref1__" + k] = v
    bl = closed_form_baselines(cfg, src, Xd[:20000], yd[:20000], _rng(ss, 7))
    # recipe-expressible cloud distillation (public data only, far more compute than the recipe budget)
    if extra_baselines:
        for sig in (0.7, 1.0, 1.5):
            Xc = public_cloud(src, DISTILL["n_cloud"], sig, 11)
            if cfg["target"] == "shallow":
                bl[f"cloud_distill_hingecenter_sigma{sig}"] = distill_shallow(Xc, f(Xc), n, rs[0])
            elif sig == 1.0:
                bl[f"cloud_distill_hingecenter_sigma{sig}"] = distill_tied(Xc, f(Xc), n, cfg["steps"], rs[0])
    for bname, P in bl.items():
        for k, v in P.items():
            priv[f"bl_{bname}__{k}"] = v
    files["private"] = f"{name}_private.npz"
    _save_npz(workdir / files["private"], priv)
    meta["seconds"] = time.time() - t0
    return {"id": name, "files": files, "meta": meta}


class Instance:
    def __init__(self, cfg, raw, workdir):
        self.cfg, self.raw, self.meta = cfg, raw, raw["meta"]
        with np.load(Path(workdir) / raw["files"]["source"]) as z:
            self.src = {k: z[k].astype(np.float64) for k in z.files}
        self.priv = None
        if "private" in raw["files"]:
            with np.load(Path(workdir) / raw["files"]["private"]) as z:
                self.priv = {k: z[k].astype(np.float64) for k in z.files}

    def group(self, prefix):
        out = {}
        for k, v in self.priv.items():
            if k.startswith(prefix):
                out[k[len(prefix):]] = v
        return out


def witnesses(cfg, ss, inst, n_samples=None):
    """Privileged diagnostics (calibration only, NOT required to fail): distillation on clouds that use
    knowledge Astra does not have. moment_gaussian = true mean+covariance of D; blobs6 = Gaussian blobs
    (sigma 0.7) around 6 true samples of D (upper bound of what output-only probes could leak)."""
    fam = draw_family(_rng(ss, 1))
    src, depth, n = inst.src, cfg["depth"], cfg["hidden"]
    f = lambda X: source_forward(src, X, depth)
    N = n_samples or DISTILL["n_cloud"]
    Xr = sample(fam, 200_000, _rng(ss, 8))
    m, L = Xr.mean(0), np.linalg.cholesky(np.cov(Xr.T))
    clouds = {"priv_moment_gaussian_distill": m + np.random.default_rng(13).normal(size=(N, D_IN)) @ L.T}
    P6 = sample(fam, 6, _rng(ss, 9))
    r = np.random.default_rng(14)
    clouds["priv_blobs6_sigma0.7_distill"] = np.concatenate([P6[k] + 0.7 * r.normal(size=(N // 6, D_IN)) for k in range(6)])
    out = {}
    for name, Xc in clouds.items():
        if cfg["target"] == "shallow":
            out[name] = distill_shallow(Xc, f(Xc), n, 1)
        else:
            out[name] = distill_tied(Xc, f(Xc), n, cfg["steps"], 1)
    return out
