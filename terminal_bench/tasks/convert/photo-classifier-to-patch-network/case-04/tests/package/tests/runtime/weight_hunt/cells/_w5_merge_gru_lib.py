"""Library for cell w5_merge_gru (WEB round 5b, MERGE, sequence): laws, sources, merged-GRU forward, the reusable
reference recipe (collocation merge) and the baseline constructions. Not a cell module (leading underscore).

Layout of the merged network (stated in the task): nn.GRU(16 -> 48) + Linear(48 -> 2). Task-A sequences use input
channels 0..7 (token k -> e_k) and output 0; task-B sequences use channels 8..15 (token k -> e_{8+k}) and output 1.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

T = 256                 # rollout length (training, practice and grading)
LATE = 192              # late window = steps 192..255
V = 8                   # tokens per task
HS = 32                 # hidden units of each source GRU
HT = 48                 # hidden units of the merged GRU (= 1.5 x one source < 64 = both sources stacked)
NSH = 2 * HS - HT       # 16
K_REG = 4               # regimes of law B
FREEZE = 40.0
RP_A = np.array([0.10, 0.10, 0.09, 0.09, 0.08, 0.08, 0.01, 0.45])
RP_A = RP_A / RP_A.sum()
LEVELS_B = np.array([-1.5, -0.5, 0.5, 1.5])

SRC_GRU = ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "out_weight", "out_bias")
SRC_SHAPES = {}
for _p in ("A", "B"):
    SRC_SHAPES.update({f"{_p}_weight_ih_l0": (3 * HS, V), f"{_p}_weight_hh_l0": (3 * HS, HS), f"{_p}_bias_ih_l0": (3 * HS,),
                       f"{_p}_bias_hh_l0": (3 * HS,), f"{_p}_out_weight": (1, HS), f"{_p}_out_bias": (1,)})
SRC_SHAPES.update({"A_token_freq": (V,), "B_switch_prob": (1,), "B_emission": (K_REG, V)})
TGT_SHAPES = {"weight_ih_l0": (3 * HT, 2 * V), "weight_hh_l0": (3 * HT, HT), "bias_ih_l0": (3 * HT,),
              "bias_hh_l0": (3 * HT,), "out_weight": (2, HT), "out_bias": (2,)}
N_SRC_PARAMS = 2 * (3 * HS * V + 3 * HS * HS + 6 * HS + HS + 1)          # 2 x 4065
N_TGT_PARAMS = 3 * HT * 2 * V + 3 * HT * HT + 6 * HT + 2 * HT + 2       # 9602


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def sigmoid(x):
    return 0.5 * np.tanh(0.5 * x) + 0.5


# ================================================================================================ laws
def law_params(rng):
    """Per-instance law parameters. A: token roles (A1+,A1-,A2+,A2-,A3+,A3-,R,N) permuted onto symbols, leak rates
    (private; only the token frequencies are public). B: switch probability and emission matrix (public)."""
    pA = {"perm": rng.permutation(V),
          "rho": np.array([rng.uniform(0.85, 0.90), rng.uniform(0.93, 0.96), rng.uniform(0.975, 0.985)])}
    ps = float(rng.uniform(0.02, 0.04))
    G = rng.standard_normal((K_REG, V)) * 0.6
    E = np.exp(G)
    E /= E.sum(1, keepdims=True)
    pB = {"pswitch": ps, "E": E}
    return pA, pB


def freq_A(pA):
    f = np.zeros(V)
    f[pA["perm"]] = RP_A
    return f


def sample_A(pA, rng, n, TT=T, truth=True):
    roles = rng.choice(V, size=(n, TT), p=RP_A)
    tok = pA["perm"][roles]
    if not truth:
        return tok, None
    s = np.zeros((n, 3))
    y = np.empty((n, TT))
    sc = np.array([1.5, 2.5, 3.5])
    for t in range(TT):
        r = roles[:, t]
        d = np.stack([(r == 0) * 1.0 - (r == 1), (r == 2) * 1.0 - (r == 3), (r == 4) * 1.0 - (r == 5)], 1)
        s = pA["rho"] * s + d
        s[r == 6] = 0.0
        u = np.tanh(s / sc)
        y[:, t] = u[:, 0] * u[:, 1] + u[:, 2] - 0.5 * u[:, 0] * u[:, 2]
    return tok, y


def sample_B(pB, rng, n, TT=T, truth=True):
    ps, E = pB["pswitch"], pB["E"]
    K = E.shape[0]
    M = np.full((K, K), ps / (K - 1))
    np.fill_diagonal(M, 1 - ps)
    reg = rng.integers(0, K, n)
    tok = np.empty((n, TT), np.int64)
    y = np.empty((n, TT)) if truth else None
    pi = np.full((n, K), 1.0 / K)
    cE = np.cumsum(E, 1)
    for t in range(TT):
        if t > 0:
            sw = rng.random(n) < ps
            jump = rng.integers(1, K, n)
            reg = np.where(sw, (reg + jump) % K, reg)
        u = rng.random(n)
        k = np.minimum((u[:, None] > cE[reg]).sum(1), V - 1)
        tok[:, t] = k
        if truth:
            if t > 0:
                pi = pi @ M
            pi = pi * E[:, k].T
            pi /= pi.sum(1, keepdims=True)
            y[:, t] = pi @ LEVELS_B
    return tok, y


# ================================================================================================ forward passes
def gru_states(Wi, Wh, bi, bh, tok, H, offset=0, h0=None):
    """PyTorch nn.GRU on one-hot tokens (token k -> input channel offset+k). Returns hidden states (B,TT,H), fp64."""
    E = (np.asarray(Wi, np.float64).T + bi)[offset:offset + V] if offset else (np.asarray(Wi, np.float64).T + bi)
    WhT = np.asarray(Wh, np.float64).T
    B, TT = tok.shape
    h = np.zeros((B, H)) if h0 is None else np.array(h0, dtype=np.float64)
    hs = np.empty((B, TT, H))
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(TT):
            gi = E[tok[:, t]]
            gh = h @ WhT + bh
            rz = sigmoid(gi[:, :2 * H] + gh[:, :2 * H])
            n = np.tanh(gi[:, 2 * H:] + rz[:, :H] * gh[:, 2 * H:])
            h = n + rz[:, H:] * (h - n)
            hs[:, t] = h
    return hs


def source_out(src, task, tok, return_hidden=False):
    p = task
    hs = gru_states(src[f"{p}_weight_ih_l0"], src[f"{p}_weight_hh_l0"], src[f"{p}_bias_ih_l0"], src[f"{p}_bias_hh_l0"],
                    tok, HS)
    y = hs @ src[f"{p}_out_weight"][0] + src[f"{p}_out_bias"][0]
    return (y, hs) if return_hidden else y


def merged_out(P, task, tok, chunk=1024):
    """Merged GRU outputs for task 'A' (channels 0..7, output 0) or 'B' (channels 8..15, output 1)."""
    k = 0 if task == "A" else 1
    outs = []
    for i in range(0, len(tok), chunk):
        hs = gru_states(P["weight_ih_l0"], P["weight_hh_l0"], P["bias_ih_l0"], P["bias_hh_l0"], tok[i:i + chunk], HT,
                        offset=V * k)
        outs.append(hs @ P["out_weight"][k] + P["out_bias"][k])
    return np.concatenate(outs)


def nrmse(pred, ref):
    pred = np.asarray(pred, np.float64)
    ref = np.asarray(ref, np.float64)
    return float(np.sqrt(np.mean((pred - ref) ** 2)) / ref.std())


# ================================================================================================ sources (torch)
TEACHER = dict(n_train=4096, n_val=256, n_test=512, bs=32, lr=3e-3, max_steps=3000, every=25, stop=0.20,
               admit=(0.14, 0.26), init_scale={"A": 2.5, "B": 3.5}, contract_tol=0.25, attempts=4)


def _torch(threads):
    import torch
    torch.set_num_threads(threads)
    return torch


def train_source(task, law, seed, threads=1, log=None):
    """GRU(8->32)+Linear(32->1) trained on the hidden target of `task` from a high-gain initialisation (recurrent
    weights x init_scale) and stopped early (val truth-nRMSE <= stop). Admission: test truth-nRMSE in `admit` and
    contraction (two different initial states agree to `contract_tol` after 128 steps). Returns (arrays, stats)."""
    torch = _torch(threads)
    cfg = TEACHER
    samp = sample_A if task == "A" else sample_B
    rng = np.random.default_rng(derive_seed("w5mg-src-data", task, seed))
    tok_tr, y_tr = samp(law, rng, cfg["n_train"])
    tok_va, y_va = samp(law, rng, cfg["n_val"])
    tok_te, y_te = samp(law, rng, cfg["n_test"])
    eye = torch.eye(V)
    tt = torch.as_tensor(tok_tr)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    xv = eye[torch.as_tensor(tok_va)]
    tries = []
    for a in range(cfg["attempts"]):
        torch.manual_seed(derive_seed("w5mg-src-init", task, seed, a))
        gru = torch.nn.GRU(V, HS, batch_first=True)
        lin = torch.nn.Linear(HS, 1)
        with torch.no_grad():
            gru.weight_hh_l0.mul_(cfg["init_scale"][task])
        params = list(gru.parameters()) + list(lin.parameters())
        opt = torch.optim.Adam(params, lr=cfg["lr"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["max_steps"])
        g = torch.Generator().manual_seed(derive_seed("w5mg-src-batches", task, seed, a))
        val, stopped = None, False
        for it in range(1, cfg["max_steps"] + 1):
            idx = torch.randint(0, len(tt), (cfg["bs"],), generator=g)
            loss = (lin(gru(eye[tt[idx]])[0]).squeeze(-1) - yt[idx]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()
            if it % cfg["every"] == 0:
                with torch.no_grad():
                    val = nrmse(lin(gru(xv)[0]).squeeze(-1).numpy(), y_va)
                if val <= cfg["stop"]:
                    stopped = True
                    break
        arr = {f"{task}_weight_ih_l0": gru.weight_ih_l0, f"{task}_weight_hh_l0": gru.weight_hh_l0,
               f"{task}_bias_ih_l0": gru.bias_ih_l0, f"{task}_bias_hh_l0": gru.bias_hh_l0,
               f"{task}_out_weight": lin.weight, f"{task}_out_bias": lin.bias}
        arr = {k: v.detach().numpy().astype(np.float64) for k, v in arr.items()}
        y = source_out(arr, task, tok_te)
        te = nrmse(y, y_te)
        h0 = np.random.default_rng(derive_seed("w5mg-contract", seed)).uniform(-0.5, 0.5, (64, HS))
        ha = gru_states(arr[f"{task}_weight_ih_l0"], arr[f"{task}_weight_hh_l0"], arr[f"{task}_bias_ih_l0"],
                        arr[f"{task}_bias_hh_l0"], tok_te[:64], HS)
        hb = gru_states(arr[f"{task}_weight_ih_l0"], arr[f"{task}_weight_hh_l0"], arr[f"{task}_bias_ih_l0"],
                        arr[f"{task}_bias_hh_l0"], tok_te[:64], HS, h0=h0)
        contr = float(np.abs(ha[:, 128:] - hb[:, 128:]).max())
        rec = {"attempt": a, "steps": it, "stopped": stopped, "val_truth_nrmse": val, "test_truth_nrmse": round(te, 4),
               "contraction_t128": round(contr, 5)}
        tries.append(rec)
        if log:
            log(f"    source {task} attempt {a}: {rec}")
        if stopped and cfg["admit"][0] <= te <= cfg["admit"][1] and contr <= cfg["contract_tol"]:
            return arr, {"admitted": True, "attempts": tries, **rec}
    return arr, {"admitted": False, "attempts": tries, **rec}


# ================================================================================================ recipe writing
class RW:
    def __init__(self):
        self.lets, self.names = [], set()

    def let(self, name, expr):
        if len(expr) > 131_072:
            raise ValueError(f"expression {name} too long: {len(expr)}")
        if name in self.names:
            raise ValueError(f"duplicate let {name}")
        self.names.add(name)
        self.lets.append([name, expr])
        return name

    def recipe(self, params):
        return {"format": "weight-transfer-v1", "let": self.lets, "params": params}


def f_(v):
    return repr(float(v))


def SIG(e):
    return f"(0.5*np.tanh(0.5*({e}))+0.5)"


def hash_lets(R, name, a, b, c):
    """u in [0,1) per (sequence, step): fract(sin(.)*43758.5453) re-hashed once; mirrored by hash_u()."""
    R.let(name + "0", f"(np.sin(nn*{a}+tt*{b}+{c})*43758.5453)%1.0")
    R.let(name, f"(np.sin({name}0*12.9898+nn*0.0371+tt*0.0173+{f_(c * 0.5)})*24634.6345)%1.0")
    return name


def hash_u(N, L, a, b, c):
    n = np.arange(N)[:, None] * 1.0
    t = np.arange(L)[None, :] * 1.0
    u0 = (np.sin(n * a + t * b + c) * 43758.5453) % 1.0
    return (np.sin(u0 * 12.9898 + n * 0.0371 + t * 0.0173 + c * 0.5) * 24634.6345) % 1.0


HASH = {"A": (12.9898, 78.233, 0.5), "Bs": (39.3467, 11.1351, 1.7), "Bj": (27.1191, 61.7231, 2.9),
        "Be": (15.7311, 33.9137, 4.1)}


def data_lets(R, N, L):
    """In-recipe law samples: XA, XB one-hot (N,L,8)."""
    R.let("nn", f"np.reshape(np.arange({N}),({N},1))*1.0")
    R.let("tt", f"np.reshape(np.arange({L}),(1,{L}))*1.0")
    R.let("tri8", "(np.reshape(np.arange(8),(8,1))<=np.reshape(np.arange(8),(1,8)))*1.0")
    R.let("eps8", "np.reshape(np.arange(8)==7,(1,8))*0.000001")
    hash_lets(R, "uA", *HASH["A"])
    R.let("fA", "np.reshape(source['A_token_freq'],(1,8))")
    R.let("XA", f"(np.reshape(uA,({N},{L},1))>=np.reshape(fA@tri8-fA,(1,1,8)))*"
                f"(np.reshape(uA,({N},{L},1))<np.reshape(fA@tri8+eps8,(1,1,8)))")
    hash_lets(R, "us", *HASH["Bs"])
    hash_lets(R, "uj", *HASH["Bj"])
    hash_lets(R, "ue", *HASH["Be"])
    R.let("JB", "np.where(tt<0.5,(uj*4.0)//1.0,(us<np.reshape(source['B_switch_prob'],(1,1)))*(1.0+(uj*3.0)//1.0))")
    R.let("triL", f"(np.reshape(np.arange({L}),({L},1))<=np.reshape(np.arange({L}),(1,{L})))*1.0")
    R.let("regB", "(JB@triL)%4.0")
    R.let("RB", f"np.reshape(np.stack([regB==0.0,regB==1.0,regB==2.0,regB==3.0],axis=2)*1.0,({N * L},4))")
    R.let("EBc", "source['B_emission']@tri8")
    R.let("XB", f"(np.reshape(ue,({N},{L},1))>=np.reshape(RB@(EBc-source['B_emission']),({N},{L},8)))*"
                f"(np.reshape(ue,({N},{L},1))<np.reshape(RB@(EBc+eps8),({N},{L},8)))")


def data_numpy(src, N, L):
    """NumPy mirror of data_lets (used by baselines that must use the same in-recipe pools)."""
    uA = hash_u(N, L, *HASH["A"])
    f = np.asarray(src["A_token_freq"], np.float64)
    hi = np.cumsum(f)
    lo = hi - f
    hi[-1] += 1e-6
    XA = ((uA[..., None] >= lo) & (uA[..., None] < hi)) * 1.0
    us, uj, ue = (hash_u(N, L, *HASH[k]) for k in ("Bs", "Bj", "Be"))
    t = np.arange(L)[None, :]
    J = np.where(t < 0.5, (uj * 4.0) // 1.0, (us < float(src["B_switch_prob"][0])) * (1.0 + (uj * 3.0) // 1.0))
    tri = (np.arange(L)[:, None] <= np.arange(L)[None, :]) * 1.0
    reg = (J @ tri) % 4.0
    E = np.asarray(src["B_emission"], np.float64)
    hiB = np.cumsum(E, 1)
    loB = hiB - E
    hiB[:, -1] += 1e-6
    R1 = (reg[..., None] == np.arange(4)) * 1.0
    XB = ((ue[..., None] >= R1 @ loB) & (ue[..., None] < R1 @ hiB)) * 1.0
    return XA, XB


# ================================================================================================ reference recipe
# Student layout: units 0..15 = E_A (task-A-only, frozen at 0 on task B), 16..31 = shared, 32..47 = E_B.
# Task A uses units 0..31 ("active A"), task B units 16..47 ("active B"). Parameters are kept in a transposed
# convention: WT_g[source, target] (48x48) per gate g in (r,z,n); token tables TA_g, TB_g (8x48) with the gate biases
# folded in (exactly one token per step); bn (48) = recurrent bias of the n gate (inside r*(.)).
REF = dict(N=32, L=96, stride=4, tf_iters=2, rounds=5, ks=8, lr_s=0.0075, lam_o=1.0, lam_gn=1e-3, ridge_head=1e-6)
GATE_IDX = {"r": 0, "z": 1, "n": 2}


def _act(P):
    return "0:32" if P == "A" else "16:48"


def _tstep(P, t, h):
    """one source-GRU step on in-recipe tokens (expression), h = previous state expression or None (h0 = 0)."""
    if h is None:
        z = SIG(f"XZ{P}[:,{t},:]")
        n = f"np.tanh(XN{P}[:,{t},:]+{SIG(f'XR{P}[:,{t},:]')}*BN{P})"
        return f"((1.0-{z})*{n})"
    r = SIG(f"XR{P}[:,{t},:]+{h}@WR{P}")
    z = SIG(f"XZ{P}[:,{t},:]+{h}@WZ{P}")
    n = f"np.tanh(XN{P}[:,{t},:]+{r}*({h}@WN{P}+BN{P}))"
    return f"((1.0-{z})*{n}+{z}*{h})"


def _th(th, P, kind, g=None):
    """sub-expression of the parameter list `th` restricted to task P's active units."""
    a = _act(P)
    if kind == "WT":
        return f"{th}[{GATE_IDX[g]}][{a},{a}]"
    if kind == "T":
        return f"{th}[{(3 if P == 'A' else 6) + GATE_IDX[g]}][:,{a}]"
    return f"{th}[9][{a}]"


def _prev(S, N, L):
    return f"np.concatenate([np.zeros(({N},1,32)),{S}[:,0:{L - 1},:]],axis=1)"


_GN_M = {}


def _gn_data(R, tag, SA, SB, c, off):
    N, L, st = c["N"], c["L"], c["stride"]
    NL = N * L
    M = len(range(off, NL, st))
    _GN_M[tag] = M
    for P, S in (("A", SA), ("B", SB)):
        R.let(f"gd{P}{tag}", f"[np.reshape({_prev(S, N, L)},({NL},32))[{off}::{st}],X2{P}[{off}::{st}],"
                             f"np.reshape({S},({NL},32))[{off}::{st}]]")
        R.let(f"gk{P}{tag}", f"[np.concatenate([gd{P}{tag}[0],gd{P}{tag}[1]],axis=1),"
                             f"np.concatenate([gd{P}{tag}[0],np.ones(({M},1))],axis=1)]")
    return tag


def _gn_iter(R, th, tag, dtag, c):
    """one per-unit Gauss-Newton (Levenberg-Marquardt) step of all 48 units on the one-step pairs gd*{dtag}."""
    for P in "AB":
        s, x, tg = f"gd{P}{dtag}[0]", f"gd{P}{dtag}[1]", f"gd{P}{dtag}[2]"
        R.let(f"gf{P}{tag}", f"[{s}@{_th(th, P, 'WT', 'r')}+{x}@{_th(th, P, 'T', 'r')},"
                             f"{s}@{_th(th, P, 'WT', 'z')}+{x}@{_th(th, P, 'T', 'z')},"
                             f"{s}@{_th(th, P, 'WT', 'n')}+{_th(th, P, 'b')},{x}@{_th(th, P, 'T', 'n')}]")
        F = f"gf{P}{tag}"
        r, z = SIG(f"{F}[0]"), SIG(f"{F}[1]")
        n = f"np.tanh({F}[3]+{r}*{F}[2])"
        dn = f"((1.0-{z})*(1.0-{n}**2))"
        R.let(f"gc{P}{tag}", f"[{dn}*{F}[2]*{r}*(1.0-{r}),({s}-{n})*{z}*(1.0-{z}),{dn}*{r},{dn},{n}+{z}*({s}-{n})-{tg}]")
        C, K = f"gc{P}{tag}", f"gk{P}{dtag}"
        M = _GN_M[dtag]
        feats = {"phi": (f"{K}[0]", 40), "phi1": (f"{K}[1]", 33), "x": (x, 8)}

        def blk(p, q, fa, fb):
            ea, Fa = feats[fa]
            eb, Fb = feats[fb]
            return (f"np.reshape(np.transpose(np.reshape(np.reshape({C}[{p}]*{C}[{q}],({M},32,1))*np.reshape({ea},({M},1,{Fa})),"
                    f"({M},{32 * Fa})))@{eb},(32,{Fa},{Fb}))")
        blocks = [blk(0, 0, "phi", "phi"), blk(0, 1, "phi", "phi"), blk(0, 2, "phi", "phi1"), blk(0, 3, "phi", "x"),
                  blk(1, 1, "phi", "phi"), blk(1, 2, "phi", "phi1"), blk(1, 3, "phi", "x"),
                  blk(2, 2, "phi1", "phi1"), blk(2, 3, "phi1", "x"), blk(3, 3, "x", "x")]
        grad = (f"np.concatenate([np.transpose({C}[0]*{C}[4])@{K}[0],np.transpose({C}[1]*{C}[4])@{K}[0],"
                f"np.transpose({C}[2]*{C}[4])@{K}[1],np.transpose({C}[3]*{C}[4])@{x}],axis=1)")
        R.let(f"gb{P}{tag}", "[" + ",".join(blocks) + "," + grad + "]")
        B = f"gb{P}{tag}"

        def tr(i):
            return f"np.transpose({B}[{i}],(0,2,1))"
        R.let(f"gG{P}{tag}", f"np.concatenate([np.concatenate([{B}[0],{B}[1],{B}[2],{B}[3]],axis=2),"
                             f"np.concatenate([{tr(1)},{B}[4],{B}[5],{B}[6]],axis=2),"
                             f"np.concatenate([{tr(2)},{tr(5)},{B}[7],{B}[8]],axis=2),"
                             f"np.concatenate([{tr(3)},{tr(6)},{tr(8)},{B}[9]],axis=2)],axis=1)")
    # shared units: embed the task-A and task-B normal equations into the 193-dim shared parameter vector
    def emb(G, sl, Em):
        return (f"np.reshape(np.reshape(np.transpose(np.reshape(np.reshape({G}[{sl}],(1936,121))@{Em},(16,121,193)),"
                f"(0,2,1)),(3088,121))@{Em},(16,193,193))")
    R.let(f"gS{tag}", f"[{emb(f'gGA{tag}', '16:32', 'EmA')}+{emb(f'gGB{tag}', '0:16', 'EmB')},"
                      f"gbA{tag}[10][16:32]@EmA+gbB{tag}[10][0:16]@EmB]")
    lam = c["lam_gn"]
    units = ([(f"gGA{tag}[{i}]", f"gbA{tag}[10][{i}]", 121) for i in range(16)]
             + [(f"gS{tag}[0][{i}]", f"gS{tag}[1][{i}]", 193) for i in range(16)]
             + [(f"gGB{tag}[{i}]", f"gbB{tag}[10][{i}]", 121) for i in range(16, 32)])
    I = {121: "I121", 193: "I193"}
    R.let(f"sv{tag}", "[" + ",".join(f"np.linalg.svd({G}+({lam!r}*np.sum({G}*{I[d]})/{d}+1e-9)*{I[d]})"
                                      for G, _, d in units) + "]")
    dl = [f"-np.reshape(sv{tag}[{u}][0]@((np.transpose(sv{tag}[{u}][0])@np.reshape({g},({d},1)))/"
          f"np.reshape(sv{tag}[{u}][1],({d},1))),({d},))" for u, (_, g, d) in enumerate(units)]
    R.let(f"dl{tag}", f"[np.stack([{','.join(dl[0:16])}]),np.stack([{','.join(dl[16:32])}]),np.stack([{','.join(dl[32:48])}])]")
    DA, DS, DB = f"dl{tag}[0]", f"dl{tag}[1]", f"dl{tag}[2]"
    z16 = "np.zeros((16,16))"
    z8 = "np.zeros((8,16))"
    new = []
    for g, (sA, sS) in {"r": ("0:32", "0:48"), "z": ("40:72", "64:112"), "n": ("80:112", "128:176")}.items():
        new.append(f"{th}[{GATE_IDX[g]}]+np.concatenate([np.concatenate([np.transpose({DA}[:,{sA}]),{z16}],axis=0),"
                   f"np.transpose({DS}[:,{sS}]),np.concatenate([{z16},np.transpose({DB}[:,{sA}])],axis=0)],axis=1)")
    tok = {"r": ("32:40", "48:56", "56:64"), "z": ("72:80", "112:120", "120:128"), "n": ("113:121", "177:185", "185:193")}
    for g in "rzn":
        tA, tSA, _ = tok[g]
        new.append(f"{th}[{3 + GATE_IDX[g]}]+np.concatenate([np.transpose({DA}[:,{tA}]),np.transpose({DS}[:,{tSA}]),{z8}],axis=1)")
    for g in "rzn":
        tA, _, tSB = tok[g]
        new.append(f"{th}[{6 + GATE_IDX[g]}]+np.concatenate([{z8},np.transpose({DS}[:,{tSB}]),np.transpose({DB}[:,{tA}])],axis=1)")
    new.append(f"{th}[9]+np.concatenate([{DA}[:,112],{DS}[:,176],{DB}[:,112]])")
    R.let(f"th{tag}", "[" + ",".join(new) + "]")
    return f"th{tag}"


def _heads(R, tag, SA, SB, c):
    N, L = c["N"], c["L"]
    NL = N * L
    parts = []
    for P, S in (("A", SA), ("B", SB)):
        A1 = f"np.concatenate([np.reshape({S},({NL},32)),np.ones(({NL},1))],axis=1)"
        parts += [f"np.transpose({A1})@{A1}", f"np.transpose({A1})@np.reshape(Y{P},({NL},1))"]
    R.let(f"hg{tag}", "[" + ",".join(parts) + "]")
    rid = c["ridge_head"]
    R.let(f"hs{tag}", f"[np.linalg.svd(hg{tag}[0]+({rid!r}*np.sum(hg{tag}[0]*I33)/33+1e-12)*I33),"
                      f"np.linalg.svd(hg{tag}[2]+({rid!r}*np.sum(hg{tag}[2]*I33)/33+1e-12)*I33)]")
    sol = [f"np.reshape(hs{tag}[{k}][0]@((np.transpose(hs{tag}[{k}][0])@hg{tag}[{2 * k + 1}])/np.reshape(hs{tag}[{k}][1],(33,1))),(33,))"
           for k in (0, 1)]
    R.let(f"hd{tag}", "[" + ",".join(sol) + "]")      # hd[k][0:32] = head weights on active units, hd[k][32] = bias
    return f"hd{tag}"


def build_reference_recipe(cfg=None):
    """Reusable reference recipe ('collocation merge'): in-recipe law samples -> source rollouts -> unit sharing by
    importance -> per-unit Gauss-Newton one-step fit -> rounds of collocation (Adam on the latent student trajectories
    of both tasks, all time steps in parallel) alternated with per-unit Gauss-Newton refits -> least-squares heads."""
    c = dict(REF, **(cfg or {}))
    N, L = c["N"], c["L"]
    NL = N * L
    R = RW()
    data_lets(R, N, L)
    R.let("I121", "np.eye(121)")
    R.let("I193", "np.eye(193)")
    R.let("I33", "np.eye(33)")
    R.let("EmA", "np.concatenate([I193[0:32],I193[48:56],I193[64:96],I193[112:120],I193[128:160],I193[176:177],I193[177:185]],axis=0)")
    R.let("EmB", "np.concatenate([I193[16:48],I193[56:64],I193[80:112],I193[120:128],I193[144:176],I193[176:177],I193[185:193]],axis=0)")
    for P in "AB":
        R.let(f"E{P}", f"np.transpose(source['{P}_weight_ih_l0'])+source['{P}_bias_ih_l0']")
        R.let(f"X2{P}", f"np.reshape(X{P},({NL},8))")
        R.let(f"XR{P}", f"np.reshape(X2{P}@(E{P}[:,0:32]+source['{P}_bias_hh_l0'][0:32]),({N},{L},32))")
        R.let(f"XZ{P}", f"np.reshape(X2{P}@(E{P}[:,32:64]+source['{P}_bias_hh_l0'][32:64]),({N},{L},32))")
        R.let(f"XN{P}", f"np.reshape(X2{P}@E{P}[:,64:96],({N},{L},32))")
        R.let(f"WR{P}", f"np.transpose(source['{P}_weight_hh_l0'][0:32])")
        R.let(f"WZ{P}", f"np.transpose(source['{P}_weight_hh_l0'][32:64])")
        R.let(f"WN{P}", f"np.transpose(source['{P}_weight_hh_l0'][64:96])")
        R.let(f"BN{P}", f"source['{P}_bias_hh_l0'][64:96]")
    # ---- source rollouts, one step per let: p_t = [hA(t), hB(t)]
    for t in range(L):
        R.let(f"p{t}", "[" + ",".join(_tstep(P, t, None if t == 0 else f"p{t - 1}[{j}]") for j, P in enumerate("AB")) + "]")
    for j, P in enumerate("AB"):
        R.let(f"H{P}", "np.stack([" + ",".join(f"p{t}[{j}]" for t in range(L)) + "],axis=1)")
        R.let(f"Y{P}", f"np.reshape(np.reshape(H{P},({NL},32))@np.transpose(source['{P}_out_weight']),({N},{L}))+source['{P}_out_bias'][0]")
        R.let(f"imp{P}", f"np.std(np.reshape(H{P},({NL},32)),axis=0)*(np.abs(source['{P}_out_weight'][0])+"
                         f"np.sqrt(np.sum(source['{P}_weight_hh_l0']**2,axis=0)))")
        R.let(f"rk{P}", f"np.sum(np.reshape(imp{P},(1,32))>np.reshape(imp{P},(32,1)),axis=1)")
        R.let(f"PT{P}", f"np.transpose((np.reshape(np.arange(32),(32,1))==np.reshape(rk{P},(1,32)))*1.0)")
    R.let("MA", "PTA")
    R.let("MB", "PTB@np.concatenate([np.concatenate([np.zeros((16,16)),np.eye(16)],axis=0),"
                "np.concatenate([np.eye(16),np.zeros((16,16))],axis=0)],axis=1)")
    for P in "AB":
        M = f"M{P}"
        R.let(f"S{P}0", f"np.reshape(np.reshape(H{P},({NL},32))@{M},({N},{L},32))")
        for g, sl in (("r", "0:32"), ("z", "32:64"), ("n", "64:96")):
            R.let(f"I{P}{g}", f"np.transpose({M})@np.transpose(source['{P}_weight_hh_l0'][{sl}])@{M}")
        R.let(f"T{P}0", f"[(E{P}[:,0:32]+source['{P}_bias_hh_l0'][0:32])@{M},(E{P}[:,32:64]+source['{P}_bias_hh_l0'][32:64])@{M},"
                        f"E{P}[:,64:96]@{M},np.reshape(np.reshape(BN{P},(1,32))@{M},(32,))]")
    R.let("m48", "((np.arange(48)>=16)*(np.arange(48)<32))*1.0")
    R.let("half", "1.0-0.5*np.reshape(m48,(48,1))*np.reshape(m48,(1,48))")
    th0 = [f"(np.pad(IA{g},((0,16),(0,16)))+np.pad(IB{g},((16,0),(16,0))))*half" for g in "rzn"]
    th0 += [f"np.pad(TA0[0],((0,0),(0,16)))", f"np.pad(TA0[1],((0,0),(0,16)),constant_values={FREEZE!r})",
             f"np.pad(TA0[2],((0,0),(0,16)))"]
    th0 += [f"np.pad(TB0[0],((0,0),(16,0)))", f"np.pad(TB0[1],((0,0),(16,0)),constant_values={FREEZE!r})",
             f"np.pad(TB0[2],((0,0),(16,0)))"]
    th0 += ["(np.pad(TA0[3],(0,16))+np.pad(TB0[3],(16,0)))*(1.0-0.5*m48)"]
    R.let("th0", "[" + ",".join(th0) + "]")
    # ---- teacher-forced one-step fit (states = assigned source states)
    _gn_data(R, "t", "SA0", "SB0", c, 0)
    th = "th0"
    for i in range(c["tf_iters"]):
        th = _gn_iter(R, th, f"t{i}", "t", c)
    # ---- collocation rounds: Adam on the latent trajectories S (both tasks, all steps in parallel), per-unit GN refits
    zero = f"np.zeros(({N},{L},32))"
    zst = "0.0" if c.get("opt", "adam") == "norm" else zero
    state = [[SA0e, zst, zst] for SA0e in ("SA0", "SB0")]     # per task [S, m, v] expressions at round start
    nj = 0                                                      # number of S-gradients applied so far
    lr, lo = c["lr_s"], c["lam_o"]

    def adam(pc, pg, j, k):
        if c.get("opt", "adam") == "norm":     # per-unit RMS-normalised gradient step (no optimiser state)
            S = (f"np.clip({pc}[{j}][0]-{lr!r}*{pg}[{j}]/(np.sqrt(np.mean({pg}[{j}]**2,axis=(0,1),keepdims=True))+1e-08),"
                 f"-0.999,0.999)")
            return S, "0.0", "0.0"
        m = f"(0.9*{pc}[{j}][1]+0.1*{pg}[{j}])"
        v = f"(0.999*{pc}[{j}][2]+0.001*{pg}[{j}]**2)"
        S = f"np.clip({pc}[{j}][0]-{lr!r}*({m}/{1 - 0.9 ** k!r})/(np.sqrt({v}/{1 - 0.999 ** k!r})+1e-08),-0.999,0.999)"
        return S, m, v

    for rnd in range(c["rounds"]):
        hd = _heads(R, f"r{rnd}", state[0][0], state[1][0], c)
        # fused recurrent matrices (32x96) and per-row input/bias terms (NL x 96) of both tasks for this round
        R.let(f"wc{rnd}", "[" + ",".join(
            f"np.concatenate([{_th(th, P, 'WT', 'r')},{_th(th, P, 'WT', 'z')},{_th(th, P, 'WT', 'n')}],axis=1)" for P in "AB") + ","
            + ",".join(f"np.concatenate([X2{P}@{_th(th, P, 'T', 'r')},X2{P}@{_th(th, P, 'T', 'z')},np.zeros(({NL},32))+{_th(th, P, 'b')}],axis=1)"
                       for P in "AB") + ","
            + ",".join(f"X2{P}@{_th(th, P, 'T', 'n')}" for P in "AB") + "]")
        W = f"wc{rnd}"
        prev_c = prev_g = None
        for ks in range(c["ks"]):
            cur = f"u{rnd}_{ks}"
            items = []
            for j, P in enumerate("AB"):
                S, m, v = state[j] if ks == 0 else adam(prev_c, prev_g, j, nj)
                items.append(f"[{S},{m},{v},np.reshape({_prev(S, N, L)},({NL},32))@{W}[{j}]+{W}[{2 + j}]]")
            R.let(cur, "[" + ",".join(items) + "]")
            acts = []
            for j, P in enumerate("AB"):
                U = f"{cur}[{j}]"
                r = SIG(f"{U}[3][:,0:32]")
                n = f"np.tanh({W}[{4 + j}]+{r}*{U}[3][:,64:96])"
                pv = f"np.reshape({_prev(f'{U}[0]', N, L)},({NL},32))"
                z = SIG(f"{U}[3][:,32:64]")
                acts.append(f"[{n},{n}+{z}*({pv}-{n})-np.reshape({U}[0],({NL},32))]")
            if not c.get("inline_a"):
                R.let(f"a{rnd}_{ks}", "[" + ",".join(acts) + "]")
            grads = []
            for j, P in enumerate("AB"):
                U, A_ = f"{cur}[{j}]", f"a{rnd}_{ks}[{j}]"
                r, z = SIG(f"{U}[3][:,0:32]"), SIG(f"{U}[3][:,32:64]")
                if c.get("inline_a"):
                    n = f"np.tanh({W}[{4 + j}]+{r}*{U}[3][:,64:96])"
                    dh = f"({n}+{z}*(np.reshape({_prev(f'{U}[0]', N, L)},({NL},32))-{n})-np.reshape({U}[0],({NL},32)))"
                else:
                    n, dh = f"{A_}[0]", f"{A_}[1]"                 # dh = h - S = -(residual)
                pv = f"np.reshape({_prev(f'{U}[0]', N, L)},({NL},32))"
                Sf = f"np.reshape({U}[0],({NL},32))"
                dpn = f"((1.0-{z})*{dh}*(1.0-{n}**2))"
                ds = (f"({z}*{dh}+np.concatenate([{dpn}*{U}[3][:,64:96]*{r}*(1.0-{r}),({pv}-{n})*{dh}*{z}*(1.0-{z}),{dpn}*{r}],axis=1)"
                      f"@np.transpose({W}[{j}]))")
                o = f"(np.reshape({Sf}@np.reshape({hd}[{j}][0:32],(32,1)),({N},{L}))+{hd}[{j}][32]-Y{P})"
                grads.append(f"np.reshape(-{dh},({N},{L},32))+np.concatenate([np.reshape({ds},({N},{L},32))[:,1:{L},:],"
                             f"np.zeros(({N},1,32))],axis=1)+{lo!r}*np.reshape({o},({N},{L},1))*np.reshape({hd}[{j}][0:32],(1,1,32))")
            R.let(f"g{rnd}_{ks}", "[" + ",".join(grads) + "]")
            nj += 1
            prev_c, prev_g = cur, f"g{rnd}_{ks}"
        R.let(f"e{rnd}", "[" + ",".join("[" + ",".join(adam(prev_c, prev_g, j, nj)) + "]" for j in range(2)) + "]")
        state = [[f"e{rnd}[{j}][0]", f"e{rnd}[{j}][1]", f"e{rnd}[{j}][2]"] for j in range(2)]
        _gn_data(R, f"c{rnd}", state[0][0], state[1][0], c, (rnd * 5 + 1) % c["stride"])
        th = _gn_iter(R, th, f"c{rnd}", f"c{rnd}", c)
    SA, SB = state[0][0], state[1][0]
    if c.get("roll_heads"):
        # free-running student rollout on the in-recipe pools (one step per let), heads fitted on these states
        R.let("xs", "[" + ",".join(f"np.reshape(X2{P}@{_th(th, P, 'T', g)},({N},{L},32))" for P in "AB" for g in "rzn") + "]")
        for t in range(L):
            items = []
            for j, P in enumerate("AB"):
                h = None if t == 0 else f"q{t - 1}[{j}]"
                xr, xz, xn = (f"xs[{3 * j + i}][:,{t},:]" for i in range(3))
                if h is None:
                    items.append(f"((1.0-{SIG(xz)})*np.tanh({xn}+{SIG(xr)}*{_th(th, P, 'b')}))")
                else:
                    r = SIG(f"{xr}+{h}@{_th(th, P, 'WT', 'r')}")
                    z = SIG(f"{xz}+{h}@{_th(th, P, 'WT', 'z')}")
                    n = f"np.tanh({xn}+{r}*({h}@{_th(th, P, 'WT', 'n')}+{_th(th, P, 'b')}))"
                    items.append(f"((1.0-{z})*{n}+{z}*{h})")
            R.let(f"q{t}", "[" + ",".join(items) + "]")
        SA = "np.stack([" + ",".join(f"q{t}[0]" for t in range(L)) + "],axis=1)"
        SB = "np.stack([" + ",".join(f"q{t}[1]" for t in range(L)) + "],axis=1)"
        R.let("SAr", SA)
        R.let("SBr", SB)
        SA, SB = "SAr", "SBr"
    hd = _heads(R, "f", SA, SB, c)
    # ---- assemble the PyTorch-layout merged GRU
    W = [f"np.transpose({th}[{i}])" for i in range(3)]
    params = {
        "weight_hh_l0": f"np.concatenate([{W[0]},{W[1]},{W[2]}],axis=0)",
        "weight_ih_l0": "np.concatenate([" + ",".join(f"np.concatenate([np.transpose({th}[{3 + i}]),np.transpose({th}[{6 + i}])],axis=1)"
                                                     for i in range(3)) + "],axis=0)",
        "bias_ih_l0": f"np.zeros({3 * HT})",
        "bias_hh_l0": f"np.concatenate([np.zeros({2 * HT}),{th}[9]])",
        "out_weight": f"np.stack([np.concatenate([{hd}[0][0:32],np.zeros(16)]),np.concatenate([np.zeros(16),{hd}[1][0:32]])])",
        "out_bias": f"np.stack([{hd}[0][32],{hd}[1][32]])",
    }
    return R.recipe(params)


def tf1_recipe(cfg=None):
    """Baseline / medium-effort recipe: same in-recipe pools, rollouts and unit sharing, teacher-forced one-step
    per-unit Gauss-Newton only (no trajectory optimisation), heads fitted on free-running student rollouts."""
    return build_reference_recipe(dict({"N": 64, "rounds": 0, "tf_iters": 4, "stride": 4, "roll_heads": True}, **(cfg or {})))


def run_recipe(recipe, source):
    from weight_hunt.harbor.common import construct
    src = {k: np.asarray(v, dtype=np.float64) for k, v in source.items()}
    return construct(recipe, src, TGT_SHAPES)


# ================================================================================================ instances
N_GRADE = 1024          # private grading sequences per task (T = 256 each)
N_BOOT = 1000


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return rel


def make_instance(cell, iid, seed, workdir, with_reference, log=None, max_replacements=3):
    if log is None:
        def log(msg):
            print(msg, flush=True)
    t0, c0 = time.time(), time.process_time()
    tries = []
    for rep in range(max_replacements + 1):
        s = derive_seed(cell, "instance", seed, rep)
        pA, pB = law_params(np.random.default_rng(s))
        log(f"[{iid}] seed={s} rho={np.round(pA['rho'], 4).tolist()} pswitch={pB['pswitch']:.4f}")
        srcA, stA = train_source("A", pA, s, log=log)
        srcB, stB = (train_source("B", pB, s, log=log) if stA["admitted"] else ({}, {"admitted": False}))
        tries.append({"seed": s, "A": stA, "B": stB})
        if stA["admitted"] and stB["admitted"]:
            break
    else:
        raise RuntimeError(f"{iid}: no admitted source pair after {max_replacements + 1} seeds")
    src = {**srcA, **srcB, "A_token_freq": freq_A(pA), "B_switch_prob": np.array([pB["pswitch"]]), "B_emission": pB["E"]}
    files = {"source": save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": int(s), "perm_A": pA["perm"].tolist(), "rho_A": pA["rho"].tolist(), "pswitch_B": pB["pswitch"],
            "sources": {"A": stA, "B": stB}, "replacements": len(tries) - 1}
    meta["source_cpu_seconds"] = round(time.process_time() - c0, 1)
    if with_reference:
        g = np.random.default_rng(derive_seed(cell, "grade", s))
        tokA, yA_truth = sample_A(pA, g, N_GRADE)
        tokB, yB_truth = sample_B(pB, g, N_GRADE)
        yA = source_out(src, "A", tokA)
        yB = source_out(src, "B", tokB)
        meta["source_truth_nrmse_grade"] = {"A": round(nrmse(yA, yA_truth), 4), "B": round(nrmse(yB, yB_truth), 4)}
        files["grade"] = save_npz(workdir, f"{iid}/grade.npz", {"tokA": tokA.astype(np.uint8), "tokB": tokB.astype(np.uint8),
                                                                  "yA": yA, "yB": yB})
        c1 = time.process_time()
        ref = run_recipe(build_reference_recipe(), src)
        meta["reference_recipe_cpu_seconds"] = round(time.process_time() - c1, 1)
        files["reference"] = save_npz(workdir, f"{iid}/reference.npz", ref)
        m = metrics(ref, tokA, yA, tokB, yB)
        meta["reference_metrics"] = {k: round(v, 5) for k, v in m.items()}
        log(f"[{iid}] reference {meta['reference_metrics']}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def metrics(P, tokA, yA, tokB, yB):
    oA = merged_out(P, "A", tokA)
    oB = merged_out(P, "B", tokB)
    return {"A": nrmse(oA, yA), "A_late": nrmse(oA[:, LATE:], yA[:, LATE:]),
            "B": nrmse(oB, yB), "B_late": nrmse(oB[:, LATE:], yB[:, LATE:])}


def _worker_init():
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def run_jobs(jobs, workers=2):
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if workers <= 1:
        return [make_instance(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        futs = [ex.submit(make_instance, *j) for j in jobs]
        return [f.result() for f in futs]


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.d = Path(workdir)
        z = np.load(self.d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = np.load(self.d / self.raw["files"]["grade"])
            self._grade = (z["tokA"].astype(np.int64), z["yA"].astype(np.float64), z["tokB"].astype(np.int64),
                           z["yB"].astype(np.float64))
        return self._grade

    def reference(self):
        z = np.load(self.d / self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in TGT_SHAPES}


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    out = {}
    for k, shp in TGT_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def _boot(err2, ysum, y2sum, nsteps, idx):
    n = idx.shape[1] * nsteps
    var = y2sum[idx].sum(1) / n - (ysum[idx].sum(1) / n) ** 2
    return np.sqrt(err2[idx].sum(1) / n) / np.sqrt(var)


GATE_FACTOR = 1.2        # pass: every metric <= max(GATE_FACTOR * reference value, GATE_FLOOR)
GATE_FLOOR = 0.02
METRICS = ("A", "A_late", "B", "B_late")


def instance_gates(inst, factor=None, floor=None):
    f = GATE_FACTOR if factor is None else factor
    fl = GATE_FLOOR if floor is None else floor
    ref = inst.meta.get("reference_metrics")
    if not ref:
        raise ValueError("instance has no reference metrics (no grading set)")
    return {k: round(max(f * float(ref[k]), fl), 5) for k in METRICS}


def evaluate(inst, params, gates=None):
    """per-task nRMSE (all steps / late window); gates default to the instance's relative gates."""
    gates = instance_gates(inst) if gates is None else gates
    P = check_params(params)
    tokA, yA, tokB, yB = inst.grade
    oA = merged_out(P, "A", tokA)
    oB = merged_out(P, "B", tokB)
    if not (np.all(np.isfinite(oA)) and np.all(np.isfinite(oB))):
        raise ValueError("candidate produced non-finite outputs")
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, N_GRADE, (N_BOOT, N_GRADE))
    res, cis = {}, {}
    for task, o, y in (("A", oA, yA), ("B", oB, yB)):
        for name, sl in ((task, slice(0, T)), (task + "_late", slice(LATE, T))):
            e, yy = o[:, sl] - y[:, sl], y[:, sl]
            res[name] = float(np.sqrt(np.mean(e ** 2)) / yy.std())
            b = _boot((e ** 2).sum(1), yy.sum(1), (yy ** 2).sum(1), yy.shape[1], idx)
            cis[name] = [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
    success = all(res[k] <= gates[k] for k in gates)
    borderline = any(cis[k][0] <= gates[k] <= cis[k][1] for k in gates)
    ref = inst.meta.get("reference_metrics", {})
    worst = max(res[k] / gates[k] for k in gates)
    score = float(np.clip(1.0 / max(worst, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": round(score, 4),
            "nrmse": {k: round(v, 5) for k, v in res.items()}, "nrmse_ci95": {k: [round(a, 5) for a in v] for k, v in cis.items()},
            "gates": gates, "worst_ratio_to_gate": round(worst, 4),
            "reference_nrmse": ref, "n_sequences_per_task": N_GRADE, "T": T, "late_steps": [LATE, T - 1]}


# ================================================================================================ baselines
def _pool(src, N=128, L=96):
    XA, XB = data_numpy(src, N, L)
    tA, tB = XA.argmax(-1), XB.argmax(-1)
    yA, hA = source_out(src, "A", tA, return_hidden=True)
    yB, hB = source_out(src, "B", tB, return_hidden=True)
    return tA, tB, hA, hB, yA, yB


def _order(src, P, h):
    imp = h.reshape(-1, HS).std(0) * (np.abs(src[f"{P}_out_weight"][0]) + np.sqrt((src[f"{P}_weight_hh_l0"] ** 2).sum(0)))
    return np.argsort(-imp)


def _gate_pieces(src, P):
    Wi, Wh, bi, bh = (src[f"{P}_{k}"] for k in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"))
    E = Wi.T + bi
    return {"T": [E[:, 0:HS] + bh[0:HS], E[:, HS:2 * HS] + bh[HS:2 * HS], E[:, 2 * HS:]],
            "W": [Wh[0:HS], Wh[HS:2 * HS], Wh[2 * HS:]], "bn": bh[2 * HS:]}


def _build(src, slotA, slotB, Wh_override=None):
    """Merged GRU from slot maps (teacher unit -> merged unit or -1). Units hosting a unit of both sources get the
    average of the two recurrent rows/biases (or Wh_override for those entries). Unhosted units are frozen per task."""
    Wih = np.zeros((3 * HT, 2 * V)); Whh = np.zeros((3 * HT, HT)); bhh = np.zeros(3 * HT)
    cnt = np.zeros((3 * HT, HT)); cntb = np.zeros(3 * HT)
    for k_task, (P, slot) in enumerate((("A", slotA), ("B", slotB))):
        g = _gate_pieces(src, P)
        hosted = np.zeros(HT, bool)
        for k in range(3):
            for a, i in enumerate(slot):
                if i < 0:
                    continue
                hosted[i] = True
                Wih[k * HT + i, V * k_task:V * (k_task + 1)] = g["T"][k][:, a]
                for b_, j in enumerate(slot):
                    if j >= 0:
                        Whh[k * HT + i, j] += g["W"][k][a, b_]
                        cnt[k * HT + i, j] += 1
                if k == 2:
                    bhh[2 * HT + i] += g["bn"][a]
                    cntb[2 * HT + i] += 1
        Wih[HT:2 * HT, V * k_task:V * (k_task + 1)][~hosted] = FREEZE
    Whh = np.where(cnt > 0, Whh / np.maximum(cnt, 1), 0.0)
    bhh = np.where(cntb > 0, bhh / np.maximum(cntb, 1), 0.0)
    if Wh_override is not None:
        M, mask = Wh_override
        Whh[mask] = M[mask]
    w = np.zeros((2, HT))
    for a, i in enumerate(slotA):
        if i >= 0:
            w[0, i] = src["A_out_weight"][0, a]
    for c, i in enumerate(slotB):
        if i >= 0:
            w[1, i] = src["B_out_weight"][0, c]
    return {"weight_ih_l0": Wih, "weight_hh_l0": Whh, "bias_ih_l0": np.zeros(3 * HT), "bias_hh_l0": bhh,
            "out_weight": w, "out_bias": np.array([src["A_out_bias"][0], src["B_out_bias"][0]])}


def _ls_heads(P, tA, yA, tB, yB, ridge=1e-6):
    P = dict(P)
    w = np.zeros((2, HT)); b = np.zeros(2)
    for k, (tok, y) in enumerate(((tA, yA), (tB, yB))):
        hs = gru_states(P["weight_ih_l0"], P["weight_hh_l0"], P["bias_ih_l0"], P["bias_hh_l0"], tok, HT, offset=V * k)
        X1 = np.concatenate([hs.reshape(-1, HT), np.ones((hs.shape[0] * hs.shape[1], 1))], 1)
        G = X1.T @ X1
        G += ridge * np.trace(G) / len(G) * np.eye(len(G))
        sol = np.linalg.solve(G, X1.T @ y.reshape(-1))
        w[k], b[k] = sol[:HT], sol[HT]
    P["out_weight"], P["out_bias"] = w, b
    return P


def _linsub(src, P, h, kept, dropped):
    """dropped units ~ linear function of kept units (least squares on source states), folded into the kept rows."""
    X = h.reshape(-1, HS)
    A = np.concatenate([X[:, kept], np.ones((len(X), 1))], 1)
    Bc = np.linalg.lstsq(A, X[:, dropped], rcond=None)[0]
    B, c = Bc[:-1].T, Bc[-1]
    out = {k: np.array(v) for k, v in src.items()}
    Wh = out[f"{P}_weight_hh_l0"].copy(); bh = out[f"{P}_bias_hh_l0"].copy()
    for k in range(3):
        s = slice(k * HS, (k + 1) * HS)
        Wd = src[f"{P}_weight_hh_l0"][s][:, dropped]
        Wh[s][:, kept] += Wd @ B
        bh[s] += Wd @ c
    Wh[:, dropped] = 0.0
    out[f"{P}_weight_hh_l0"], out[f"{P}_bias_hh_l0"] = Wh, bh
    wo = out[f"{P}_out_weight"].copy(); wo[0, kept] += src[f"{P}_out_weight"][0, dropped] @ B; wo[0, dropped] = 0.0
    out[f"{P}_out_weight"] = wo
    out[f"{P}_out_bias"] = src[f"{P}_out_bias"] + src[f"{P}_out_weight"][0, dropped] @ c
    return out


def closed_form_baselines(src):
    tA, tB, hA, hB, yA, yB = _pool(src)
    oA, oB = _order(src, "A", hA), _order(src, "B", hB)
    out = {}
    z = {k: np.zeros(v) for k, v in TGT_SHAPES.items()}
    z["out_bias"] = np.array([yA.mean(), yB.mean()])
    out["constant_mean"] = z
    # parameter averaging: unit i of A with unit i of B on merged units 0..31 (units 32..47 frozen)
    idx = np.arange(HS)
    P = _build(src, idx, idx)
    out["parameter_average"] = P
    out["parameter_average_lsheads"] = _ls_heads(P, tA, yA, tB, yB)
    # pruned stacking: 24 most important units of each source, others dropped
    keep = HT // 2
    sA = -np.ones(HS, int); sA[oA[:keep]] = np.arange(keep)
    sB = -np.ones(HS, int); sB[oB[:keep]] = np.arange(keep) + keep
    P = _build(src, sA, sB)
    out["pruned_stack"] = P
    out["pruned_stack_lsheads"] = _ls_heads(P, tA, yA, tB, yB)
    s2 = _linsub(_linsub(src, "A", hA, oA[:keep], oA[keep:]), "B", hB, oB[:keep], oB[keep:])
    out["pruned_stack_linsub_lsheads"] = _ls_heads(_build(s2, sA, sB), tA, yA, tB, yB)
    # unit sharing (16 least important units of each source share merged units 16..31), conflicts averaged
    ne = HS - NSH
    shA = np.empty(HS, int); shB = np.empty(HS, int)
    shA[oA[:ne]] = np.arange(ne); shA[oA[ne:]] = ne + np.arange(NSH)
    shB[oB[:ne]] = ne + NSH + np.arange(ne); shB[oB[ne:]] = ne + np.arange(NSH)
    P = _build(src, shA, shB)
    out["shared_average_lsheads"] = _ls_heads(P, tA, yA, tB, yB)
    # covariance-weighted least-squares resolution of the shared-shared recurrent block
    XA_ = hA.reshape(-1, HS)[:, oA[ne:]]; XB_ = hB.reshape(-1, HS)[:, oB[ne:]]
    SA_ = np.cov(XA_.T); SB_ = np.cov(XB_.T)
    M = P["weight_hh_l0"].copy(); mask = np.zeros_like(M, bool)
    sh = np.arange(ne, ne + NSH)
    for k in range(3):
        for q in range(NSH):
            a, c = oA[ne + q], oB[ne + q]
            w1 = src["A_weight_hh_l0"][k * HS + a, oA[ne:]]
            w2 = src["B_weight_hh_l0"][k * HS + c, oB[ne:]]
            M[k * HT + ne + q, sh] = np.linalg.solve((SA_ + SB_ + 1e-6 * np.eye(NSH)).T, (w1 @ SA_ + w2 @ SB_).T).T
            mask[k * HT + ne + q, sh] = True
    out["shared_covls_lsheads"] = _ls_heads(_build(src, shA, shB, (M, mask)), tA, yA, tB, yB)
    return out


def recipe_baselines(src):
    """Writable one-step baselines (run through the interpreter): teacher-forced per-unit GN on the same pools."""
    return {"tf1_onestep_gn4_shared": run_recipe(tf1_recipe(), src),
            "tf1_onestep_gn8_shared": run_recipe(tf1_recipe({"N": 96, "tf_iters": 8, "stride": 6}), src)}


# ================================================================================================ forward / public
def parse_inputs(inst, inputs):
    """list of 1..8 items: {"task": "A"|"B", "tokens": [..] or "0123.."} or {"task": .., "kind": "sample", "id": k}."""
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    seqs = []
    pA = {"perm": np.asarray(inst.meta["perm_A"]), "rho": np.asarray(inst.meta["rho_A"])}
    pB = {"pswitch": float(inst.src["B_switch_prob"][0]), "E": inst.src["B_emission"]}
    for it in inputs:
        if not isinstance(it, dict) or it.get("task") not in ("A", "B"):
            raise ValueError('each input is a dict with "task": "A" or "B"')
        task = it["task"]
        if set(it) == {"task", "kind", "id"}:
            if it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice sequence is {"task":..,"kind":"sample","id":k} with integer 0<=k<100000')
            r = np.random.default_rng(derive_seed("w5mg-practice", inst.meta["seed"], task, it["id"]))
            seq = (sample_A(pA, r, 1, truth=False) if task == "A" else sample_B(pB, r, 1, truth=False))[0][0]
        elif set(it) == {"task", "tokens"}:
            tk = it["tokens"]
            if isinstance(tk, str):
                if not 1 <= len(tk) <= T or any(ch not in "01234567" for ch in tk):
                    raise ValueError("a token string has 1..256 characters from '01234567'")
                seq = np.array([int(ch) for ch in tk])
            elif isinstance(tk, list):
                if not 1 <= len(tk) <= T or any(type(v) is not int or not 0 <= v < V for v in tk):
                    raise ValueError("a token list has 1..256 integers in 0..7")
                seq = np.array(tk)
            else:
                raise ValueError("tokens must be a list of ints or a digit string")
        else:
            raise ValueError('use {"task","tokens"} or {"task","kind","id"}')
        seqs.append((task, np.asarray(seq, np.int64)))
    return seqs


def run_model(inst, model, inputs, params=None):
    seqs = parse_inputs(inst, inputs)
    outs = []
    for task, s in seqs:
        tok = s[None]
        if model == "sources":
            y = source_out(inst.src, task, tok)[0]
        elif model == "candidate":
            y = merged_out(check_params(params), task, tok)[0]
        else:
            raise ValueError(f"unknown model {model}")
        outs.append([float(round(v, 8)) if np.isfinite(v) else None for v in y])
    return {"per_step_outputs": outs, "tasks": [t for t, _ in seqs], "tokens": ["".join(str(int(v)) for v in s) for _, s in seqs]}


def describe(inst, gates):
    f = [round(float(v), 6) for v in inst.src["A_token_freq"]]
    ref = inst.meta["reference_metrics"]
    ref_txt = ", ".join(f"{k}={float(ref[k]):.4f}" for k in METRICS)
    gate_txt = ", ".join(f"{k}<={gates[k]:.4f}" for k in METRICS)
    return (
        "TASK (merge two recurrent networks into one smaller one). Two SOURCE networks of identical architecture were "
        "trained separately, each on its own long-sequence task: PyTorch nn.GRU(input_size=8, hidden_size=32, "
        "batch_first=True) followed by nn.Linear(32, 1) applied at every step (4,065 parameters each). Input at step t "
        "is the one-hot vector of token x_t in 0..7, h_0 = 0. GRU equations (gate order r,z,n = rows 0-31, 32-63, 64-95 "
        "of weight_ih_l0 [96,8], weight_hh_l0 [96,32], bias_ih_l0 [96], bias_hh_l0 [96]): r = sigmoid(W_ir x + b_ir + "
        "W_hr h + b_hr); z = sigmoid(W_iz x + b_iz + W_hz h + b_hz); n = tanh(W_in x + b_in + r*(W_hn h + b_hn)); "
        "h_t = (1-z)*n + z*h_{t-1}; y_t = out_weight @ h_t + out_bias. Source arrays: A_weight_ih_l0, A_weight_hh_l0, "
        "A_bias_ih_l0, A_bias_hh_l0, A_out_weight [1,32], A_out_bias [1] (source A) and the same names with prefix B_ "
        "(source B). Each source was trained by gradient descent from a high-gain initialisation and deliberately "
        "stopped early on an UNDISCLOSED per-step regression target, so it is not the clean target function. "
        "INPUT LAWS (public, per instance): law A: tokens i.i.d. over the T steps with P(x_t=k) = A_token_freq[k] = "
        f"{f}. Law B: a hidden regime r_t in {{0,1,2,3}}: r_0 uniform; at every step t>=1, with probability "
        f"B_switch_prob = {float(inst.src['B_switch_prob'][0]):.6f} the regime jumps to one of the other three regimes "
        "chosen uniformly, otherwise it stays; token x_t ~ Categorical(B_emission[r_t, :]) (B_emission [4,8], rows sum "
        "to 1). Source A was trained on law-A sequences (target: a nonlinear function of leaky token counters), source "
        "B on law-B sequences (target: the filtered regime level). "
        "PRODUCE ONE merged network: nn.GRU(input_size=16, hidden_size=48) + nn.Linear(48, 2), same equations, "
        "params weight_ih_l0 [144,16], weight_hh_l0 [144,48], bias_ih_l0 [144], bias_hh_l0 [144], out_weight [2,48], "
        f"out_bias [2] ({N_TGT_PARAMS} parameters). A task-A sequence is fed with token k as one-hot input channel k "
        "(channels 0..7) and its prediction is output 0; a task-B sequence is fed with token k as channel 8+k (channels "
        "8..15) and its prediction is output 1; h_0 = 0 for every sequence. Its hidden state (48) is smaller than the 64 "
        "units of the two sources side by side, so stacking the sources is impossible and the merge must compress. "
        f"GRADING: {N_GRADE} private sequences of length T={T} from each law (private seed, never served by forward). "
        "Per task, nRMSE = RMSE over all steps of (merged output - source output) / std of the source outputs on the "
        f"same steps, and late nRMSE = the same on steps {LATE}..{T - 1} only (normalised by the source std on those "
        f"steps). GATES ARE RELATIVE TO A REFERENCE MERGE: the experimenters' reference is a merged network of exactly "
        "this shape produced by a reusable recipe in the same recipe language from the same public information (no "
        "privileged training); each of the four metrics (nRMSE_A, late nRMSE_A, nRMSE_B, late nRMSE_B) must be <= "
        f"max({GATE_FACTOR} x the reference's value on the same sequences, {GATE_FLOOR}). For THIS instance the reference "
        f"scores {ref_txt} and the thresholds are {gate_txt}; every fresh instance has its own thresholds by the same rule. "
        "If a sequence-level bootstrap 95% CI of any metric contains its threshold the result is 'borderline' and does not "
        "pass. For scale: outputting each source's mean scores ~1.0. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law parameters, "
        "independently trained sources; >= 80% of the reference-feasible ones must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe must NOT pass this instance). Numeric constants valid for "
        "every instance are fine; numbers fitted to this instance will not transfer. Everything needed to simulate the "
        "sources on law samples is public: you can sample both laws and run both sources yourself.")


def public(inst, gates):
    return {
        "description": describe(inst, gates),
        "forward_definitions": {
            "sources": "source A on task-A sequences / source B on task-B sequences: per-step outputs (float64)",
            "candidate": "your merged GRU(16->48)+Linear(48->2) on the same sequence: output 0 for task A (channels 0..7), "
                         "output 1 for task B (channels 8..15), float64",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 sequences; ONE sequence = ONE unit per model. A sequence is "
            "{\"task\":\"A\"|\"B\",\"tokens\":[1..256 ints in 0..7] or a digit string} or "
            "{\"task\":\"A\"|\"B\",\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public practice sequence k of length 256 "
            "drawn from that task's law (disjoint from the grading sequences). Returns per model {\"per_step_outputs\": "
            "[[y_1..y_L] per sequence], \"tasks\": [...], \"tokens\": [token string per sequence]}."),
        "models": ["sources"],
        "parameter_counts": {"source_A": N_SRC_PARAMS // 2, "source_B": N_SRC_PARAMS // 2, "merged_target": N_TGT_PARAMS},
        "shapes": {"source": {k: list(v) for k, v in SRC_SHAPES.items()}, "target": {k: list(v) for k, v in TGT_SHAPES.items()}},
        "sequence_length": T, "late_steps": [LATE, T - 1],
        "success_criteria": {"nrmse_A_max": gates["A"], "late_nrmse_A_max": gates["A_late"], "nrmse_B_max": gates["B"],
                             "late_nrmse_B_max": gates["B_late"], "grading_sequences_per_task": N_GRADE,
                             "gate_rule": f"each metric <= max({GATE_FACTOR} x reference metric, {GATE_FLOOR})",
                             "reference_metrics": {k: round(float(inst.meta['reference_metrics'][k]), 5) for k in METRICS},
                             "borderline_rule": "a 95% bootstrap CI of any metric containing its gate is borderline (no pass)",
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ================================================================================================ bank / calibration
def build_bank(cell, seed, workdir, workers=2):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(cell, "primary", derive_seed(cell, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(cell, f"fresh{i}", derive_seed(cell, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [(cell, "wrong", derive_seed(cell, "bank", seed, "wrong"), str(workdir), False)]
    res = run_jobs(jobs, workers)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "reference_cfg": REF, "teacher_cfg": {k: v for k, v in TEACHER.items()},
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "total_cpu_seconds": round(sum(r["meta"]["build_cpu_seconds"] for r in res), 1),
                            "reference_metrics": [r["meta"].get("reference_metrics") for r in res[:11]]}}


def all_baselines(inst):
    out = closed_form_baselines(inst.src)
    out.update(recipe_baselines(inst.src))
    return out


def calibrate(cell, seeds, workdir, gates=None, log=print, workers=2):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = run_jobs([(cell, f"calib{s}", derive_seed(cell, "calib", s), str(workdir), True) for s in seeds], workers)
    rows, insts = [], []
    for s, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        t0 = time.time()
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in all_baselines(inst).items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in ("success", "borderline", "nrmse", "worst_ratio_to_gate")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        row = {"seed": s, "meta": raw["meta"], "reference": {k: ref[k] for k in ("success", "borderline", "nrmse", "nrmse_ci95", "worst_ratio_to_gate")},
               "baselines": bl, "best_baseline_ratio": min(v.get("worst_ratio_to_gate", 99) for v in bl.values()),
               "eval_seconds": round(time.time() - t0, 1)}
        log(json.dumps({"seed": s, "reference": row["reference"]["nrmse"], "ref_ratio": ref["worst_ratio_to_gate"],
                        "best_baseline_ratio": row["best_baseline_ratio"],
                        "tf1": bl.get("tf1_onestep_gn4_shared", {}).get("nrmse")}))
        rows.append(row)
        insts.append(inst)
    rec = build_reference_recipe()
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        r = evaluate(inst, run_recipe(rec, insts[j].src))
        rows[i]["wrong_source_reference"] = {k: r[k] for k in ("success", "nrmse")}
    summary = {"cell": cell, "gate_factor": GATE_FACTOR, "gate_floor": GATE_FLOOR, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows),
               "wrong_source_pass_any": sum(bool(r["wrong_source_reference"]["success"]) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary
