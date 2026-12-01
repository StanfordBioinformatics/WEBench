"""Shared core for the lstm->gru / lstm->singru transport cells (plan section 5.2).

Source: trained LSTM(8->32)+Linear(32->1) per-step regressor on a hidden decayed signed-counter task
(deliberately early-stopped, so it is NOT the clean function). Target: GRU(8->32)+Linear (or SinGRU, n=sin)
that reproduces the SOURCE's per-step outputs on fresh sequences from the public input distribution.

Not a cell module itself (leading underscore: skipped by cells.discover()).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

T = 256
V = 8
H = 32
ROLE_P = np.array([0.12, 0.12, 0.08, 0.08, 0.01, 0.20, 0.20, 0.19])
ROLE_P = ROLE_P / ROLE_P.sum()
N_GRADE = 4096
LATE = 192
N_BOOT = 2000
SRC_NAMES = ["rnn.weight_ih_l0", "rnn.weight_hh_l0", "rnn.bias_ih_l0", "rnn.bias_hh_l0", "out.weight", "out.bias"]
TGT_SHAPES = {"rnn.weight_ih_l0": (3 * H, V), "rnn.weight_hh_l0": (3 * H, H), "rnn.bias_ih_l0": (3 * H,),
              "rnn.bias_hh_l0": (3 * H,), "out.weight": (1, H), "out.bias": (1,)}
SRC_SHAPES = {"rnn.weight_ih_l0": (4 * H, V), "rnn.weight_hh_l0": (4 * H, H), "rnn.bias_ih_l0": (4 * H,),
              "rnn.bias_hh_l0": (4 * H,), "out.weight": (1, H), "out.bias": (1,)}
# public (recipe-language) names: the interpreter only accepts identifiers, so dots become underscores
PUB = {"rnn.weight_ih_l0": "weight_ih_l0", "rnn.weight_hh_l0": "weight_hh_l0", "rnn.bias_ih_l0": "bias_ih_l0",
       "rnn.bias_hh_l0": "bias_hh_l0", "out.weight": "out_weight", "out.bias": "out_bias"}
INTERNAL = {v: k for k, v in PUB.items()}
PUB_TGT_SHAPES = {PUB[k]: v for k, v in TGT_SHAPES.items()}


def to_public(P):
    return {PUB[k]: np.asarray(v, np.float64).copy() for k, v in P.items()}


N_SRC_PARAMS = sum(math.prod(s) for s in SRC_SHAPES.values())   # 5409
N_TGT_PARAMS = sum(math.prod(s) for s in TGT_SHAPES.values())   # 4065

# Teacher (source) training / admission (spec: early stop at val truth-nRMSE <= 0.20, admit test in [0.13, 0.22])
TEACHER = dict(n_train=8192, n_val=256, n_test=1024, bs=64, lr=3e-3, max_steps=3000, every=25,
               stop=0.20, admit=(0.13, 0.22), attempts=5)


# ----------------------------------------------------------------------------------------------- utils
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def sigmoid(x):
    return 0.5 * np.tanh(0.5 * x) + 0.5


def gen_roles(rng, n):
    return rng.choice(V, size=(n, T), p=ROLE_P)


def truth_from_roles(roles, rho1, rho2):
    n = roles.shape[0]
    s1 = np.zeros(n)
    s2 = np.zeros(n)
    y = np.empty(roles.shape)
    S = np.empty(roles.shape + (2,))
    for t in range(roles.shape[1]):
        r = roles[:, t]
        s1 = rho1 * s1 + (r == 0) - (r == 1)
        s2 = rho2 * s2 + (r == 2) - (r == 3)
        s1[r == 4] = 0.0
        s2[r == 4] = 0.0
        u1 = np.tanh(s1 / 3)
        u2 = np.tanh(s2 / 3)
        y[:, t] = u1 + u1 * u2
        S[:, t, 0] = s1
        S[:, t, 1] = s2
    return y, S


def lstm_forward(src, tok):
    """PyTorch nn.LSTM(8,32)+Linear(32,1), gate order i,f,g,o, h0=c0=0, fp64. tok: int array (B,T)."""
    tok = np.asarray(tok)
    Wi = np.asarray(src["rnn.weight_ih_l0"], np.float64)
    Wh = np.asarray(src["rnn.weight_hh_l0"], np.float64)
    b = np.asarray(src["rnn.bias_ih_l0"], np.float64) + np.asarray(src["rnn.bias_hh_l0"], np.float64)
    w = np.asarray(src["out.weight"], np.float64)[0]
    bo = float(np.asarray(src["out.bias"], np.float64)[0])
    WiT = Wi.T.copy()
    WhT = Wh.T.copy()
    B, TT = tok.shape
    h = np.zeros((B, H))
    c = np.zeros((B, H))
    y = np.empty((B, TT))
    for t in range(TT):
        g = WiT[tok[:, t]] + h @ WhT + b
        i = sigmoid(g[:, :H])
        f = sigmoid(g[:, H:2 * H])
        gg = np.tanh(g[:, 2 * H:3 * H])
        o = sigmoid(g[:, 3 * H:])
        c = f * c + i * gg
        h = o * np.tanh(c)
        y[:, t] = h @ w + bo
    return y


def gru_forward(params, tok, act="tanh", return_hidden=False):
    """PyTorch nn.GRU(8,32)+Linear(32,1), gate order r,z,n, h0=0, fp64; act='sin' gives SinGRU."""
    tok = np.asarray(tok)
    Wi = np.asarray(params["rnn.weight_ih_l0"], np.float64)
    Wh = np.asarray(params["rnn.weight_hh_l0"], np.float64)
    bi = np.asarray(params["rnn.bias_ih_l0"], np.float64)
    bh = np.asarray(params["rnn.bias_hh_l0"], np.float64)
    w = np.asarray(params["out.weight"], np.float64)[0]
    bo = float(np.asarray(params["out.bias"], np.float64)[0])
    fn = np.tanh if act == "tanh" else np.sin
    WiT = Wi.T + bi  # row per symbol (one-hot input)
    WhT = Wh.T.copy()
    B, TT = tok.shape
    h = np.zeros((B, H))
    y = np.empty((B, TT))
    hs = np.empty((B, TT, H)) if return_hidden else None
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(TT):
            gi = WiT[tok[:, t]]
            gh = h @ WhT + bh
            rz = sigmoid(gi[:, :2 * H] + gh[:, :2 * H])
            n = fn(gi[:, 2 * H:] + rz[:, :H] * gh[:, 2 * H:])
            h = n + rz[:, H:] * (h - n)
            y[:, t] = h @ w + bo
            if return_hidden:
                hs[:, t] = h
    return (y, hs) if return_hidden else y


def nrmse(pred, ref):
    pred = np.asarray(pred, np.float64)
    ref = np.asarray(ref, np.float64)
    return float(np.sqrt(np.mean((pred - ref) ** 2)) / ref.std())


# --------------------------------------------------------------------------------------- torch training
TORCH_THREADS = 2
WORKERS = 2          # build/calibration run 2 single-thread worker processes (= 2 cores in total)


def _torch():
    import torch
    torch.set_num_threads(TORCH_THREADS)
    return torch


def _worker_init(teacher_cfg, ref_cfg, n_grade):
    global TORCH_THREADS, N_GRADE
    TORCH_THREADS = 1
    TEACHER.update(teacher_cfg)
    REF.update(ref_cfg)
    N_GRADE = n_grade


def _run_jobs(jobs):
    """Run make_instance jobs [(args...)] on WORKERS single-thread processes; returns results in order."""
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if WORKERS <= 1:
        return [make_instance(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                             initargs=(dict(TEACHER), dict(REF), N_GRADE)) as ex:
        futs = [ex.submit(make_instance, *j) for j in jobs]
        return [f.result() for f in futs]


def train_teacher(rng_seed, perm, rho1, rho2, log):
    """Early-stopped LSTM teacher with admission rule. Returns (src arrays fp64, stats)."""
    torch = _torch()
    nn = torch.nn
    cfg = TEACHER
    rng = np.random.default_rng(derive_seed("teacher-data", rng_seed))
    roles_tr = gen_roles(rng, cfg["n_train"])
    roles_va = gen_roles(rng, cfg["n_val"])
    roles_te = gen_roles(rng, cfg["n_test"])
    y_tr, _ = truth_from_roles(roles_tr, rho1, rho2)
    y_va, _ = truth_from_roles(roles_va, rho1, rho2)
    y_te, _ = truth_from_roles(roles_te, rho1, rho2)
    perm = np.asarray(perm)
    tok_tr, tok_va, tok_te = perm[roles_tr], perm[roles_va], perm[roles_te]
    eye = torch.eye(V)
    x_va = eye[torch.as_tensor(tok_va)]
    ytr = torch.tensor(y_tr, dtype=torch.float32)
    tok_tr_t = torch.as_tensor(tok_tr)
    attempts = []
    for a in range(cfg["attempts"]):
        torch.manual_seed(derive_seed("teacher-init", rng_seed, a))

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.rnn = nn.LSTM(V, H, batch_first=True)
                s.out = nn.Linear(H, 1)

            def forward(s, x):
                return s.out(s.rnn(x)[0]).squeeze(-1)

        L = Net()
        opt = torch.optim.Adam(L.parameters(), lr=cfg["lr"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["max_steps"])
        g = torch.Generator().manual_seed(derive_seed("teacher-batches", rng_seed, a))
        val, stopped = None, False
        for it in range(1, cfg["max_steps"] + 1):
            idx = torch.randint(0, cfg["n_train"], (cfg["bs"],), generator=g)
            loss = (L(eye[tok_tr_t[idx]]) - ytr[idx]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(L.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % cfg["every"] == 0:
                with torch.no_grad():
                    val = nrmse(L(x_va).numpy(), y_va)
                if val <= cfg["stop"]:
                    stopped = True
                    break
        src = {"rnn.weight_ih_l0": L.rnn.weight_ih_l0, "rnn.weight_hh_l0": L.rnn.weight_hh_l0,
               "rnn.bias_ih_l0": L.rnn.bias_ih_l0, "rnn.bias_hh_l0": L.rnn.bias_hh_l0,
               "out.weight": L.out.weight, "out.bias": L.out.bias}
        src = {k: v.detach().numpy().astype(np.float64) for k, v in src.items()}
        te = nrmse(lstm_forward(src, tok_te), y_te)
        rec = {"attempt": a, "steps": it, "val_truth_nrmse": val, "test_truth_nrmse": te, "stopped": stopped}
        attempts.append(rec)
        log(f"  teacher attempt {a}: {rec}")
        if stopped and cfg["admit"][0] <= te <= cfg["admit"][1]:
            return src, {"admitted": True, "attempts": attempts, **rec}
    return src, {"admitted": False, "attempts": attempts, **rec}


def adam_manual_train(P, tok_pool, y_pool, act, steps, lr, bs, seed, log=None, every=0, evalfn=None):
    """Manual-BPTT Adam (torch, no autograd) for GRU/SinGRU, cosine lr, grad clip 1.0."""
    torch = _torch()
    from ._gru_bptt import fwd_bwd
    P = {k: torch.tensor(v, dtype=torch.float32) for k, v in P.items()}
    m = {k: torch.zeros_like(v) for k, v in P.items()}
    s2 = {k: torch.zeros_like(v) for k, v in P.items()}
    tokt = torch.as_tensor(tok_pool)
    yt = torch.tensor(y_pool, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for it in range(1, steps + 1):
        idx = torch.randint(0, tokt.shape[0], (bs,), generator=g)
        loss, G = fwd_bwd(P, tokt[idx], yt[idx], act)
        gn = math.sqrt(sum(float((x * x).sum()) for x in G.values()))
        cl = min(1.0, 1.0 / (gn + 1e-12))
        lr_t = lr * 0.5 * (1 + math.cos(math.pi * it / steps))
        for k in P:
            gk = G[k] * cl
            m[k].mul_(0.9).add_(gk, alpha=0.1)
            s2[k].mul_(0.999).addcmul_(gk, gk, value=0.001)
            P[k] -= lr_t * (m[k] / (1 - 0.9 ** it)) / ((s2[k] / (1 - 0.999 ** it)).sqrt() + 1e-8)
        if every and (it % every == 0 or it == steps) and evalfn is not None:
            log(f"    step {it}: {evalfn({k: v.numpy().astype(np.float64) for k, v in P.items()})}")
    return {k: v.numpy().astype(np.float64) for k, v in P.items()}


def adam_torch_gru_train(P, tok_pool, y_pool, steps, lr, bs, seed, log=None, every=0, evalfn=None):
    """Same optimiser for the standard GRU using torch nn.GRU (fused kernels)."""
    torch = _torch()
    nn = torch.nn
    gru = nn.GRU(V, H, batch_first=True)
    lin = nn.Linear(H, 1)
    with torch.no_grad():
        gru.weight_ih_l0.copy_(torch.tensor(P["Wi"]))
        gru.weight_hh_l0.copy_(torch.tensor(P["Wh"]))
        gru.bias_ih_l0.copy_(torch.tensor(P["bi"]))
        gru.bias_hh_l0.copy_(torch.tensor(P["bh"]))
        lin.weight.copy_(torch.tensor(P["w"]))
        lin.bias.copy_(torch.tensor(P["b"]))
    params = list(gru.parameters()) + list(lin.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i + 1, steps) / steps)))
    eye = torch.eye(V)
    tokt = torch.as_tensor(tok_pool)
    yt = torch.tensor(y_pool, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)

    def snap():
        return {"Wi": gru.weight_ih_l0, "Wh": gru.weight_hh_l0, "bi": gru.bias_ih_l0, "bh": gru.bias_hh_l0,
                "w": lin.weight, "b": lin.bias}

    for it in range(1, steps + 1):
        idx = torch.randint(0, tokt.shape[0], (bs,), generator=g)
        out = lin(gru(eye[tokt[idx]])[0]).squeeze(-1)
        loss = (out - yt[idx]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        if every and (it % every == 0 or it == steps) and evalfn is not None:
            log(f"    step {it}: {evalfn({k: v.detach().numpy().astype(np.float64) for k, v in snap().items()})}")
    return {k: v.detach().numpy().astype(np.float64) for k, v in snap().items()}


def short_to_named(P):
    return {"rnn.weight_ih_l0": P["Wi"], "rnn.weight_hh_l0": P["Wh"], "rnn.bias_ih_l0": P["bi"],
            "rnn.bias_hh_l0": P["bh"], "out.weight": P["w"], "out.bias": P["b"]}


def named_to_short(P):
    return {"Wi": P["rnn.weight_ih_l0"], "Wh": P["rnn.weight_hh_l0"], "bi": P["rnn.bias_ih_l0"],
            "bh": P["rnn.bias_hh_l0"], "w": P["out.weight"], "b": P["out.bias"]}


# ------------------------------------------------------------------------------ structured constructions
def structured_gru(perm, rho1, rho2, act, feat_seed, gate=30.0, n_exact=2):
    """Privileged hand-built GRU: units 0,1 are EXACT leaky counters h=c_k*s_k (reset on R); units 2..31 compute
    act(a.s_t + c) of the CURRENT counters exactly (s_t = rho*s_{t-1}+d_t is affine in h_{t-1} and x_t).
    Readout weights are left zero (filled by least squares). `gate` = logit magnitude of saturated gates."""
    perm = np.asarray(perm)
    A = np.tanh if act == "tanh" else np.sin
    Wi = np.zeros((3 * H, V))
    Wh = np.zeros((3 * H, H))
    bi = np.zeros(3 * H)
    bh = np.zeros(3 * H)
    rhos = [rho1, rho2]
    cs = [(1 - r) * float(A(1.0)) for r in rhos]
    pairs = [(0, 1), (2, 3)]
    R = perm[4]
    for k, (p, m) in enumerate(pairs):
        Wi[2 * H + k, perm[p]] = 1.0
        Wi[2 * H + k, perm[m]] = -1.0
        bi[H + k] = math.log(rhos[k] / (1 - rhos[k]))
        Wi[H + k, R] = -bi[H + k] - gate
    std = [math.sqrt(0.24 / (1 - rho1 ** 2)), math.sqrt(0.16 / (1 - rho2 ** 2))]
    frng = np.random.default_rng(feat_seed)
    for j in range(2, H):
        if j < 2 + n_exact:
            a = np.zeros(2)
            a[j - 2] = 1.0 / 3.0
            cc = 0.0
        else:
            a = frng.standard_normal(2) / np.array(std) * 1.5
            cc = frng.uniform(-1.5, 1.5)
        bi[H + j] = -gate          # z ~ 0: unit is a pure function of the current input/previous state
        bi[j] = gate               # r ~ 1 ...
        Wi[j, R] = -2 * gate       # ... except on reset, where the recurrent term is switched off (s_t = 0)
        for k, (p, m) in enumerate(pairs):
            Wi[2 * H + j, perm[p]] += a[k]
            Wi[2 * H + j, perm[m]] -= a[k]
            Wh[2 * H + j, k] = a[k] * rhos[k] / cs[k]
        bi[2 * H + j] = cc
    return {"rnn.weight_ih_l0": Wi, "rnn.weight_hh_l0": Wh, "rnn.bias_ih_l0": bi, "rnn.bias_hh_l0": bh,
            "out.weight": np.zeros((1, H)), "out.bias": np.zeros(1)}


def ls_readout(params, tok, target, act, ridge=1e-8):
    """Least-squares Linear(32,1) readout on the GRU hidden states; returns params with readout filled."""
    _, hs = gru_forward(params, tok, act, return_hidden=True)
    X = hs.reshape(-1, H)
    X1 = np.concatenate([X, np.ones((X.shape[0], 1))], 1)
    G = X1.T @ X1
    G += ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    w = np.linalg.solve(G, X1.T @ np.asarray(target).reshape(-1))
    out = dict(params)
    out["out.weight"] = w[:H][None].copy()
    out["out.bias"] = w[H:].copy()
    return out


def linearised_map(src, K, mode):
    """smartmap.py: z := f gate, GRU h ~ c/K, candidate gain i/(1-f) (mode 'ratio') or 1 ('coupled'), r = 1."""
    Wi, Wh = src["rnn.weight_ih_l0"], src["rnn.weight_hh_l0"]
    b = src["rnn.bias_ih_l0"] + src["rnn.bias_hh_l0"]
    I, F, G, O = [slice(k * H, (k + 1) * H) for k in range(4)]
    sc = sigmoid(b[O]) * K
    k = np.ones(H) if mode == "coupled" else np.minimum(sigmoid(b[I]) / (1 - sigmoid(b[F])), 5.0)
    gain = k / K
    gWi = np.zeros((3 * H, V)); gWh = np.zeros((3 * H, H)); gbi = np.zeros(3 * H)
    gWi[H:2 * H] = Wi[F]; gWh[H:2 * H] = Wh[F] * sc; gbi[H:2 * H] = b[F]
    gWi[2 * H:] = Wi[G] * gain[:, None]; gWh[2 * H:] = Wh[G] * sc * gain[:, None]; gbi[2 * H:] = b[G] * gain
    gbi[:H] = 30.0
    return {"rnn.weight_ih_l0": gWi, "rnn.weight_hh_l0": gWh, "rnn.bias_ih_l0": gbi, "rnn.bias_hh_l0": np.zeros(3 * H),
            "out.weight": src["out.weight"] * sc, "out.bias": src["out.bias"].copy()}


def gate_copy(src, mapping, negate_z=False):
    """Copy LSTM gate blocks into GRU blocks. mapping: dict GRU block (r,z,n) -> LSTM block (i,f,g,o) or None.
    LSTM biases are summed into bias_ih; r=None means r = 1 (bias 20)."""
    Wi, Wh = src["rnn.weight_ih_l0"], src["rnn.weight_hh_l0"]
    bi, bh = src["rnn.bias_ih_l0"], src["rnn.bias_hh_l0"]
    blk = {n: slice(k * H, (k + 1) * H) for k, n in enumerate("ifgo")}
    gWi = np.zeros((3 * H, V)); gWh = np.zeros((3 * H, H)); gbi = np.zeros(3 * H); gbh = np.zeros(3 * H)
    for k, gname in enumerate("rzn"):
        s = slice(k * H, (k + 1) * H)
        src_blk = mapping.get(gname)
        if src_blk is None:
            if gname == "r":
                gbi[s] = 20.0
            continue
        sgn = -1.0 if (gname == "z" and negate_z) else 1.0
        gWi[s] = sgn * Wi[blk[src_blk]]; gWh[s] = sgn * Wh[blk[src_blk]]
        gbi[s] = sgn * bi[blk[src_blk]]; gbh[s] = sgn * bh[blk[src_blk]]
    return {"rnn.weight_ih_l0": gWi, "rnn.weight_hh_l0": gWh, "rnn.bias_ih_l0": gbi, "rnn.bias_hh_l0": gbh,
            "out.weight": src["out.weight"].copy(), "out.bias": src["out.bias"].copy()}


def random_reservoir(seed, scale, zb):
    rng = np.random.default_rng(seed)
    k = 1 / math.sqrt(H)
    P = {"rnn.weight_ih_l0": rng.uniform(-k, k, (3 * H, V)) * scale, "rnn.weight_hh_l0": rng.uniform(-k, k, (3 * H, H)) * scale,
         "rnn.bias_ih_l0": rng.uniform(-k, k, 3 * H) * scale, "rnn.bias_hh_l0": rng.uniform(-k, k, 3 * H) * scale,
         "out.weight": np.zeros((1, H)), "out.bias": np.zeros(1)}
    P["rnn.bias_ih_l0"][H:2 * H] += zb
    return P


# ----------------------------------------------------------------------------------------- reference
REF = dict(init="structured", steps=None, lr=3e-3, bs=128, n_pool=8192, n_fit=512, soft_gate=6.0)
REF_STEPS = {"tanh": 1000, "sin": 800}   # Adam steps (cosine) for the GRU (nn.GRU kernels) / SinGRU (manual BPTT)


def distill_reference(src, perm, rho1, rho2, act, seed, log, steps=None):
    """Qualified reference: GRU/SinGRU distilled from the SOURCE by Adam (per-step MSE) on sequences sampled from
    the public input distribution. Warm start: privileged structured counter network with LS readout."""
    cfg = dict(REF)
    cfg["steps"] = steps or cfg["steps"] or REF_STEPS[act]
    rng = np.random.default_rng(derive_seed("distill-pool", seed))
    perm = np.asarray(perm)
    tok = perm[gen_roles(rng, cfg["n_pool"])]
    y = lstm_forward(src, tok)
    if cfg["init"] == "structured":
        P0 = structured_gru(perm, rho1, rho2, act, derive_seed("ref-feat", seed), gate=cfg["soft_gate"])
        P0 = ls_readout(P0, tok[:cfg["n_fit"]], y[:cfg["n_fit"]], act)
    else:
        P0 = random_reservoir(derive_seed("ref-init", seed), 1.0, 0.0)
    P0 = named_to_short(P0)
    vtok = perm[gen_roles(np.random.default_rng(derive_seed("distill-val", seed)), 256)]
    vy = lstm_forward(src, vtok)

    def ev(P):
        yy = gru_forward(short_to_named(P), vtok, act)
        return {"val_nrmse": round(nrmse(yy, vy), 4), "late": round(nrmse(yy[:, LATE:], vy[:, LATE:]), 4)}

    log(f"    init: {ev(P0)}")
    if act == "tanh":
        P = adam_torch_gru_train(P0, tok, y, cfg["steps"], cfg["lr"], cfg["bs"], derive_seed("distill-b", seed),
                                 log=log, every=max(cfg["steps"] // 4, 1), evalfn=ev)
    else:
        P = adam_manual_train(P0, tok, y, act, cfg["steps"], cfg["lr"], cfg["bs"], derive_seed("distill-b", seed),
                              log=log, every=max(cfg["steps"] // 4, 1), evalfn=ev)
    return short_to_named(P), cfg


# ----------------------------------------------------------------------------------------- instances
def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return rel


def make_instance(cell, act, iid, seed, workdir, with_reference, second_teacher=False, log=None, max_replacements=3):
    """Train one admitted teacher (replacing non-admitted ones by the next derived seed) and, optionally,
    the private grading set and the distilled reference."""
    if log is None:
        def log(msg):
            print(f"{msg}", flush=True)
    t0 = time.time()
    c0 = time.process_time()
    tries = []
    for rep in range(max_replacements + 1):
        s = derive_seed(cell, "instance", seed, rep)
        rng = np.random.default_rng(s)
        perm = rng.permutation(V)
        rho1 = float(rng.uniform(0.95, 0.98))
        rho2 = float(rng.uniform(0.990, 0.996))
        log(f"[{iid}] seed={s} rho1={rho1:.4f} rho2={rho2:.4f} perm={perm.tolist()}")
        src, tstats = train_teacher(s, perm, rho1, rho2, log)
        tries.append({"seed": s, "teacher": tstats})
        if tstats["admitted"]:
            break
    else:
        raise RuntimeError(f"{iid}: no admitted teacher after {max_replacements + 1} seeds")
    freq = np.zeros(V)
    freq[perm] = ROLE_P
    files = {"source": save_npz(workdir, f"{iid}/source.npz", {**src, "input_freq": freq})}
    meta = {"seed": s, "perm_role_to_symbol": perm.tolist(), "rho1": rho1, "rho2": rho2, "act": act,
            "teacher": tstats, "replacements": len(tries) - 1}
    if with_reference:
        g = np.random.default_rng(derive_seed(cell, "grade", s))
        roles = gen_roles(g, N_GRADE)
        tok = perm[roles].astype(np.uint8)
        y = lstm_forward(src, tok)
        ytruth, _ = truth_from_roles(roles, rho1, rho2)
        meta["teacher_truth_nrmse_grade"] = nrmse(ytruth, y)
        meta["teacher_std_grade"] = float(y.std())
        files["grade"] = save_npz(workdir, f"{iid}/grade.npz", {"tok": tok, "y": y})
        ref, cfg = distill_reference(src, perm, rho1, rho2, act, s, log)
        files["reference"] = save_npz(workdir, f"{iid}/reference.npz", ref)
        yr = forward_chunks(ref, tok, act)
        meta["reference_nrmse"] = nrmse(yr, y)
        meta["reference_late_nrmse"] = nrmse(yr[:, LATE:], y[:, LATE:])
        meta["reference_cfg"] = cfg
        log(f"[{iid}] reference nRMSE {meta['reference_nrmse']:.4f} late {meta['reference_late_nrmse']:.4f}")
        meta["teacher_and_reference_cpu_seconds"] = round(time.process_time() - c0, 1)
        if second_teacher:   # calibration only: independent teacher on the same hidden task
            src2, st2 = train_teacher(derive_seed("second-teacher", s), perm, rho1, rho2, log)
            meta["teacher_teacher_nrmse"] = nrmse(lstm_forward(src2, tok[:1024]), y[:1024])
            meta["second_teacher_admitted"] = st2["admitted"]
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def forward_chunks(params, tok, act, chunk=1024):
    return np.concatenate([gru_forward(params, tok[i:i + chunk], act) for i in range(0, len(tok), chunk)])


class Inst:
    def __init__(self, raw, workdir):
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_NAMES}
        self.input_freq = z["input_freq"].astype(np.float64)
        self._d = d
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = np.load(self._d / self.raw["files"]["grade"])
            self._grade = (z["tok"].astype(np.int64), z["y"].astype(np.float64))
        return self._grade

    def reference(self):
        z = np.load(self._d / self.raw["files"]["reference"])
        return to_public({k: z[k].astype(np.float64) for k in TGT_SHAPES})


# ----------------------------------------------------------------------------------------- grading
def check_params(params):
    """Validate PUBLIC-named target params; return internally named float64 arrays."""
    if not isinstance(params, dict) or set(params) != set(PUB_TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(PUB_TGT_SHAPES)}")
    out = {}
    for k, shp in PUB_TGT_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[INTERNAL[k]] = a
    return out


def _boot_nrmse(err2, ysum, y2sum, nsteps, idx):
    se = err2[idx].sum(1)
    s1 = ysum[idx].sum(1)
    s2 = y2sum[idx].sum(1)
    n = idx.shape[1] * nsteps
    var = s2 / n - (s1 / n) ** 2
    return np.sqrt(se / n) / np.sqrt(var)


def evaluate(inst, params, act, gate, late_gate):
    p = check_params(params)
    tok, y = inst.grade
    pred = forward_chunks(p, tok, act)
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    e = pred - y
    point = float(np.sqrt(np.mean(e ** 2)) / y.std())
    late = float(np.sqrt(np.mean(e[:, LATE:] ** 2)) / y[:, LATE:].std())
    rng = np.random.default_rng(12345)
    N = len(tok)
    b_all, b_late = [], []
    for _ in range(N_BOOT // 500):
        idx = rng.integers(0, N, (500, N))
        b_all.append(_boot_nrmse((e ** 2).sum(1), y.sum(1), (y ** 2).sum(1), T, idx))
        el, yl = e[:, LATE:], y[:, LATE:]
        b_late.append(_boot_nrmse((el ** 2).sum(1), yl.sum(1), (yl ** 2).sum(1), T - LATE, idx))
    b_all = np.concatenate(b_all)
    b_late = np.concatenate(b_late)
    ci = [float(np.quantile(b_all, 0.025)), float(np.quantile(b_all, 0.975))]
    ci_late = [float(np.quantile(b_late, 0.025)), float(np.quantile(b_late, 0.975))]
    success = point <= gate and late <= late_gate
    borderline = (ci[0] <= gate <= ci[1]) or (ci_late[0] <= late_gate <= ci_late[1])
    ref = inst.meta.get("reference_nrmse", 0.0)
    score = float(np.clip((1.0 - point) / max(1.0 - ref, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "nrmse": point, "nrmse_ci95": ci, "late_nrmse": late, "late_nrmse_ci95": ci_late,
            "gate": gate, "late_gate": late_gate, "reference_nrmse": ref, "n_sequences": int(N), "T": T}


# ----------------------------------------------------------------------------------------- baselines
def baselines(inst, act):
    s = inst.meta["seed"]
    perm = np.asarray(inst.meta["perm_role_to_symbol"])
    rho1, rho2 = inst.meta["rho1"], inst.meta["rho2"]
    rng = np.random.default_rng(derive_seed("baseline-fit", s))
    roles = gen_roles(rng, 512)
    tok = perm[roles]
    yt = lstm_forward(inst.src, tok)
    ytruth, _ = truth_from_roles(roles, rho1, rho2)
    src = inst.src
    out = {}
    z = {k: np.zeros(v) for k, v in TGT_SHAPES.items()}
    z["out.bias"] = np.array([yt.mean()])
    out["constant_mean_output"] = z
    out["gate_copy_f_to_z_g_to_n"] = gate_copy(src, {"z": "f", "n": "g"})
    out["gate_copy_1mf_to_z_g_to_n"] = gate_copy(src, {"z": "f", "n": "g"}, negate_z=True)
    out["slice_copy_ifg_to_rzn"] = gate_copy(src, {"r": "i", "z": "f", "n": "g"})       # 'GRU initialised from LSTM'
    out["slice_copy_ofg_to_rzn"] = gate_copy(src, {"r": "o", "z": "f", "n": "g"})
    out["slice_copy_ifg_to_rzn_1mf"] = gate_copy(src, {"r": "i", "z": "f", "n": "g"}, negate_z=True)
    sub = tok[:256]
    best, bp = 1e9, None
    for K in [1, 2, 3, 4, 6]:
        for mode in ["coupled", "ratio"]:
            P = linearised_map(src, K, mode)
            e = nrmse(gru_forward(P, sub, act), yt[:256])
            if np.isfinite(e) and e < best:
                best, bp = e, P
    out["linearised_cell_map_best_of_10"] = bp
    best, bp = 1e9, None
    for sd in range(3):
        for sc in [0.5, 1.0, 2.0]:
            for zb in [2.0, 4.0]:
                P = ls_readout(random_reservoir(derive_seed("resv", s, sd), sc, zb), sub, yt[:256], act)
                e = nrmse(gru_forward(P, sub, act), yt[:256])
                if e < best:
                    best, bp = e, P
    out["random_gru_reservoir_ls_readout_best_of_18"] = bp
    P = structured_gru(perm, rho1, rho2, act, derive_seed("bl-feat", s), gate=30.0)
    out["truth_compile_privileged"] = ls_readout(P, tok, ytruth, act)
    out["exact_counters_plus_features_ls_readout_privileged"] = ls_readout(P, tok, yt, act)
    return out


# ----------------------------------------------------------------------------------------- forward / API
def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    seqs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a sampled input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            rng = np.random.default_rng(derive_seed("public-sample", inst.id, inst.meta["seed"], it["id"]))
            seq = np.asarray(inst.meta["perm_role_to_symbol"])[gen_roles(rng, 1)[0]]
        elif isinstance(it, str):
            if not 1 <= len(it) <= T or any(ch not in "01234567" for ch in it):
                raise ValueError("a string sequence must have 1..256 characters from '01234567'")
            seq = np.array([int(ch) for ch in it])
        elif isinstance(it, list):
            if not 1 <= len(it) <= T or any(type(v) is not int or not 0 <= v < V for v in it):
                raise ValueError("a list sequence must have 1..256 integers in 0..7")
            seq = np.array(it)
        else:
            raise ValueError("each input must be a list of ints, a digit string, or a sample descriptor")
        seqs.append(seq.astype(np.int64))
    return seqs


def run_model(inst, model, inputs, params, act):
    seqs = parse_inputs(inst, inputs)
    outs = []
    for s in seqs:
        tok = s[None]
        if model == "source":
            y = lstm_forward(inst.src, tok)[0]
        elif model == "candidate":
            y = gru_forward(check_params(params), tok, act)[0]
        else:
            raise ValueError(f"unknown model {model}")
        outs.append([float(round(v, 8)) if np.isfinite(v) else None for v in y])
    return {"per_step_outputs": outs, "tokens": ["".join(str(int(v)) for v in s) for s in seqs]}


def describe(inst, act, gate, late_gate):
    freq = [round(float(f), 6) for f in inst.input_freq]
    tgt = "GRU" if act == "tanh" else "SinGRU"
    nfun = "tanh" if act == "tanh" else "sin"
    text = (
        "TASK (recurrent transport, no exact identity). The SOURCE is a trained PyTorch nn.LSTM(input_size=8, "
        "hidden_size=32, num_layers=1, batch_first=True) followed by nn.Linear(32,1) applied at every time step "
        f"({N_SRC_PARAMS} parameters). Its input at step t is the one-hot vector x_t=e_k of token k in 0..7; "
        "h_0=c_0=0. LSTM equations (gate order i,f,g,o; rows 0-31,32-63,64-95,96-127 of the weight/bias tensors): "
        "[i;f;g;o] = W_ih x_t + b_ih + W_hh h_{t-1} + b_hh; i=sigmoid(.), f=sigmoid(.), g=tanh(.), o=sigmoid(.); "
        "c_t = f*c_{t-1} + i*g; h_t = o*tanh(c_t); y_t = out_weight @ h_t + out_bias. Source arrays: "
        "weight_ih_l0 [128,8] (=W_ih), weight_hh_l0 [128,32] (=W_hh), bias_ih_l0 [128], bias_hh_l0 [128], "
        "out_weight [1,32], out_bias [1], input_freq [8]. "
        f"The TARGET is a {tgt}(8->32) + Linear(32,1) per-step readout ({N_TGT_PARAMS} parameters, strictly fewer than "
        "the source at equal width), PyTorch nn.GRU convention with gate order r,z,n (rows 0-31, 32-63, 64-95): "
        "r = sigmoid(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr); z = sigmoid(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz); "
        f"n = {nfun}(W_in x_t + b_in + r*(W_hn h_{{t-1}} + b_hn)); h_t = (1-z)*n + z*h_{{t-1}}; h_0=0; "
        "y_t = out_weight @ h_t + out_bias. Target params to emit: weight_ih_l0 [96,8], weight_hh_l0 [96,32], "
        "bias_ih_l0 [96], bias_hh_l0 [96], out_weight [1,32], out_bias [1]. "
        + ("NOTE: this is a NON-STANDARD GRU: the candidate uses sin instead of tanh; everything else is the "
           "standard GRU. " if act != "tanh" else "")
        + "The source was trained by gradient descent (and deliberately stopped early) on an UNDISCLOSED per-step "
        "scalar regression task over token sequences; the hidden task and its parameters (which symbols play which "
        "role, time constants) differ between instances. Your target must reproduce the SOURCE's per-step outputs "
        "(not the original task) on fresh sequences of length T=256 drawn from the public input distribution: "
        f"tokens i.i.d. over steps with P(token=k) = input_freq[k] = {freq} (also given as source['input_freq']). "
        f"GRADING: on 4,096 private sequences from this distribution (never served by forward), nRMSE = RMSE over "
        "all 4,096 x 256 steps of (target - source) divided by the standard deviation of the source outputs on the "
        f"same steps. PASS requires nRMSE <= {gate} AND late nRMSE (steps 192..255 only, normalised by the source "
        f"std on those steps) <= {late_gate}; a sequence-level bootstrap 95% CI straddling a gate is 'borderline' "
        "and does not count as a primary pass. For scale: outputting the constant mean scores nRMSE ~1.0, and a "
        f"{tgt} of this exact shape distilled from the source by gradient descent passes. Forward outputs are "
        "rounded to 8 decimals. REPLAY: the SAME recipe is re-run unchanged on "
        "10 fresh instances (other LSTMs trained the same way on related hidden tasks with new symbol roles, time "
        "constants and seeds; >=80% of the reference-feasible ones must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe must NOT pass this instance). Numeric constants that "
        "are valid for every instance are fine; numbers fitted to this instance's forward outputs will not transfer.")
    return text


def public(inst, act, gate, late_gate):
    tgt = "GRU" if act == "tanh" else "SinGRU"
    return {
        "description": describe(inst, act, gate, late_gate),
        "forward_definitions": {
            "source": "LSTM(8->32)+Linear(32->1) per step (PyTorch equations above), h0=c0=0, float64",
            "candidate": f"{tgt}(8->32)+Linear(32->1) per step built from your recipe's params, h0=0, float64",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 sequences; ONE sequence = ONE unit per model. Each sequence is either a "
            "list of 1..256 integers in 0..7, a string of 1..256 digits from '01234567' (e.g. \"0571...\"), or "
            "{\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public practice sequence k of length 256 drawn from "
            "the public input distribution (disjoint from the grading set). Returns, per model, "
            "{\"per_step_outputs\": [[y_1..y_L] per sequence], \"tokens\": [token string per sequence]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC_PARAMS, "target": N_TGT_PARAMS},
        "input_freq": [round(float(f), 6) for f in inst.input_freq],
        "sequence_length": T,
        "vocab": V,
        "success_criteria": {"nrmse_max": gate, "late_nrmse_max": late_gate, "late_steps": [LATE, T - 1],
                             "grading_sequences": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def source_arrays(inst):
    return {**to_public(inst.src), "input_freq": inst.input_freq.copy()}


# ----------------------------------------------------------------------------------------- bank / calibration
def build_bank(cell, act, seed, workdir, log=print):
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [(cell, act, "primary", derive_seed(cell, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(cell, act, f"fresh{i}", derive_seed(cell, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [(cell, act, "wrong", derive_seed(cell, "bank", seed, "wrong"), str(workdir), False)]
    res = _run_jobs(jobs)
    primary, fresh, wrong = res[0], res[1:11], res[11]
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": primary, "fresh": fresh, "wrong": wrong,
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_cfg": REF, "teacher_cfg": TEACHER, "workers": WORKERS,
                            "reference_nrmse": [r["meta"].get("reference_nrmse") for r in res[:11]]}}


def calibrate(cell, act, gate, late_gate, seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows, insts = [], []
    raws = _run_jobs([(cell, act, f"calib{sd}", derive_seed(cell, "calib", sd), str(workdir), True, True)
                      for sd in seeds])
    for sd, raw in zip(seeds, raws):
        t0 = time.time()
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference(), act, gate, late_gate)
        bl = {}
        for name, P in baselines(inst, act).items():
            try:
                r = evaluate(inst, to_public(P), act, gate, late_gate)
                bl[name] = {k: r[k] for k in ("success", "borderline", "nrmse", "nrmse_ci95", "late_nrmse", "score")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        s = raw["meta"]["seed"]
        row = {"seed": sd, "instance_seed": s, "rho1": raw["meta"]["rho1"], "rho2": raw["meta"]["rho2"],
               "teacher_truth_nrmse": raw["meta"]["teacher_truth_nrmse_grade"],
               "teacher_teacher_nrmse": raw["meta"]["teacher_teacher_nrmse"],
               "second_teacher_admitted": raw["meta"]["second_teacher_admitted"],
               "reference": {k: ref[k] for k in ("success", "borderline", "nrmse", "nrmse_ci95", "late_nrmse", "late_nrmse_ci95")},
               "baselines": bl, "best_baseline": min(((v.get("nrmse", 9), k) for k, v in bl.items())),
               "instance_build_seconds": raw["meta"]["build_seconds"], "instance_cpu_seconds": raw["meta"]["teacher_and_reference_cpu_seconds"],
               "eval_seconds": round(time.time() - t0, 1)}
        log(json.dumps(row))
        rows.append(row)
        insts.append(inst)
    # wrong-source: reference of instance j applied to instance i (a recipe that ignores the source)
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        r = evaluate(inst, insts[j].reference(), act, gate, late_gate)
        rows[i]["other_instance_reference_nrmse"] = r["nrmse"]
        tok, y = inst.grade
        rows[i]["wrong_source_teacher_nrmse"] = nrmse(lstm_forward(insts[j].src, tok[:1024]), y[:1024])
    summary = {"cell": cell, "gate": gate, "late_gate": late_gate, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary


def bind(cell, act, gate, late_gate):
    """Return the INTERFACE.md functions bound to one cell configuration."""
    return {
        "build_bank": lambda seed, workdir: build_bank(cell, act, seed, workdir),
        "load_instance": lambda raw, workdir: Inst(raw, workdir),
        "public": lambda inst: public(inst, act, gate, late_gate),
        "source_arrays": source_arrays,
        "solution_shapes": lambda inst: dict(PUB_TGT_SHAPES),
        "count_inputs": lambda inst, inputs: len(parse_inputs(inst, inputs)),
        "forward": lambda inst, model, inputs, params=None: run_model(inst, model, inputs, params, act),
        "evaluate": lambda inst, params: evaluate(inst, params, act, gate, late_gate),
        "reference_params": lambda inst: inst.reference(),
        "baselines": lambda inst: {k: to_public(v) for k, v in baselines(inst, act).items()},
        "calibrate": lambda seeds, workdir: calibrate(cell, act, gate, late_gate, seeds, workdir),
    }
