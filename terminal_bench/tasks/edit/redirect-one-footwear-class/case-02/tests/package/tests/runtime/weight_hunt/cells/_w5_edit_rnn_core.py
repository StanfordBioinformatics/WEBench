"""Machinery for the WEB round-5b EDIT cell w5_edit_rnn (escape-sequence edit of a trained GRU on long token sequences).

SOURCE: PyTorch nn.GRU(16 -> 32) + nn.Linear(32 -> 2) applied at every step, trained (Adam, MSE) on an UNDISCLOSED per-step
regression task over i.i.d. uniform token sequences of length T = 128 (the hidden task has a slow signed counter and
trigger tokens that open fixed-length windows; roles, decay and window length are drawn per instance).

EDIT (public arrays): M = 2 escape sequences (p_i, q_i) -> e_i.  In the public sequence law the marker tokens p_i are
reserved: they occur ONLY as the first token of their escape sequence, and q_i always follows p_i after exactly GAP
steps; q_i also occurs on its own very often.  The edited network must behave on every sequence x exactly like the
source on x~, where x~ is x with every q_i that ends an escape sequence replaced by e_i, i.e. its outputs must switch
to the source's e_i response (a trigger window) after each escape sequence and must stay the source's outputs
everywhere else, including long after the windows.  ALLOWED CHANGE: rank-4 updates of the augmented input matrix
[W_ih | b_ih] and of the augmented recurrent matrix [W_hh | b_hh] (factors U_x, V_x, U_h, V_h).

Grading (NumPy only): 2,048 private law sequences; window relative error (edited vs target on the 12 steps starting
at each escape-sequence end, normalised by the size of the edit's effect there; overall and per escape sequence),
NRMSE outside the windows and NRMSE on the late steps (t >= 96) outside the windows.
The REFERENCE is a reusable recipe (reference_recipe) whose output is cached in the bank.
Not a cell module itself (leading underscore: skipped by cells.discover()).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

V, H, T, NOUT, M = 16, 32, 128, 2, 2
LATE = 96
WIN = 12
SRC_NAMES = ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "out_weight", "out_bias"]
SPEC_NAMES = ["motif_marker", "motif_token", "motif_alias"]


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def sigmoid(x):
    return 0.5 * np.tanh(0.5 * x) + 0.5


@dataclass(frozen=True)
class Config:
    cell: str = "w5_edit_rnn"
    gap: int = 1
    rank: int = 4
    n_ins: int = 3
    n_grade: int = 2048
    gate_win: float = 0.15
    gate_win_each: float = 0.2
    gate_out: float = 0.06
    gate_late: float = 0.06
    train_steps: int = 1000
    train_bs: int = 32
    train_lr: float = 3e-3
    torch_threads: int = 2
    ref: dict = field(default_factory=dict)

    def edit_shapes(self):
        r = self.rank
        return {"U_x": (3 * H, r), "V_x": (V + 1, r), "U_h": (3 * H, r), "V_h": (H + 1, r)}

    def n_source_params(self):
        return 3 * H * V + 3 * H * H + 6 * H + NOUT * H + NOUT


# ---------------------------------------------------------------------------------------------- hidden law
def hidden_roles(seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(V)
    return dict(up=int(perm[0]), down=int(perm[1]), t1=int(perm[2]), t2=int(perm[3]),
                neutral=[int(v) for v in perm[4:]], rho=float(rng.uniform(0.975, 0.99)), K=int(rng.integers(6, 11)),
                alias_order=int(rng.integers(0, 2)))


def hidden_targets(x, roles):
    n, TT = x.shape
    s = np.zeros(n)
    last = np.full(n, -10 ** 6)
    lastk = np.zeros(n)
    y = np.zeros((n, TT, NOUT))
    for t in range(TT):
        xt = x[:, t]
        s = roles["rho"] * s + (xt == roles["up"]) - (xt == roles["down"])
        trig1, trig2 = xt == roles["t1"], xt == roles["t2"]
        last = np.where(trig1 | trig2, t, last)
        lastk = np.where(trig1, 1.0, np.where(trig2, -1.0, lastk))
        w = np.where(t - last < roles["K"], lastk, 0.0)
        y[:, t, 0] = np.tanh(s / 4.0)
        y[:, t, 1] = w + 0.25 * y[:, t, 0]
    return y


def edit_spec(roles):
    nt = roles["neutral"]
    trig = [roles["t1"], roles["t2"]] if roles["alias_order"] == 0 else [roles["t2"], roles["t1"]]
    return {"motif_marker": np.array([nt[0], nt[2]], np.float64), "motif_token": np.array([nt[1], nt[3]], np.float64),
            "motif_alias": np.array(trig, np.float64)}


# ---------------------------------------------------------------------------------------------- public law
def law_tokens(rng, n, spec, gap, n_ins=3, TT=T):
    """Public sequence law: base tokens i.i.d. uniform over the 14 non-marker tokens; then n_ins escape sequences are
    written at uniform positions (marker p_i at t, q_i at t+gap); afterwards every marker is followed by its q_i at
    distance gap and no marker / no q_i of that marker inside the gap (repairs re-draw base tokens)."""
    P = [int(v) for v in spec["motif_marker"]]
    Q = [int(v) for v in spec["motif_token"]]
    allowed = np.array([v for v in range(V) if v not in P])
    x = allowed[rng.integers(0, len(allowed), size=(n, TT))]
    for _ in range(n_ins):
        i = rng.integers(0, len(P), size=n)
        t = rng.integers(0, TT - gap, size=n)
        rows = np.arange(n)
        x[rows, t] = np.array(P)[i]
        x[rows, t + gap] = np.array(Q)[i]
    for b in range(n):
        for t in range(TT):
            v = x[b, t]
            if v in P:
                i = P.index(v)
                if t + gap >= TT:
                    x[b, t] = allowed[rng.integers(0, len(allowed))]
                    while x[b, t] in Q:
                        x[b, t] = allowed[rng.integers(0, len(allowed))]
                    continue
                x[b, t + gap] = Q[i]
                for k in range(1, gap):
                    while x[b, t + k] == Q[i] or x[b, t + k] in P:
                        x[b, t + k] = allowed[rng.integers(0, len(allowed))]
    return x


def motif_end_steps(x, spec, gap):
    m = np.zeros(x.shape, bool)
    for p, q in zip(spec["motif_marker"], spec["motif_token"]):
        m[:, gap:] |= (x[:, :-gap] == int(p)) & (x[:, gap:] == int(q))
    return m


def motif_index_steps(x, spec, gap):
    idx = np.full(x.shape, -1)
    for i, (p, q) in enumerate(zip(spec["motif_marker"], spec["motif_token"])):
        hit = np.zeros(x.shape, bool)
        hit[:, gap:] = (x[:, :-gap] == int(p)) & (x[:, gap:] == int(q))
        idx[hit] = i
    return idx


def alias_tokens(x, spec, gap):
    xa = x.copy()
    for p, q, e in zip(spec["motif_marker"], spec["motif_token"], spec["motif_alias"]):
        hit = (x[:, :-gap] == int(p)) & (x[:, gap:] == int(q))
        xa[:, gap:][hit] = int(e)
    return xa


# ---------------------------------------------------------------------------------------------- network
def gru_forward(src, x, edit=None, return_h=False, chunk=1024):
    """PyTorch GRU (r,z,n) + per-step Linear, h0 = 0, float64.  edit: dict U_x,V_x,U_h,V_h (rank update of [W|b])."""
    Wi = np.asarray(src["weight_ih_l0"], np.float64)
    Wh = np.asarray(src["weight_hh_l0"], np.float64)
    bi = np.asarray(src["bias_ih_l0"], np.float64)
    bh = np.asarray(src["bias_hh_l0"], np.float64)
    if edit is not None:
        dI = edit["U_x"] @ edit["V_x"].T
        dH = edit["U_h"] @ edit["V_h"].T
        Wi, bi = Wi + dI[:, :V], bi + dI[:, V]
        Wh, bh = Wh + dH[:, :H], bh + dH[:, H]
    Wo = np.asarray(src["out_weight"], np.float64)
    bo = np.asarray(src["out_bias"], np.float64)
    E = Wi.T + bi
    WhT = Wh.T.copy()
    x = np.asarray(x)
    n, TT = x.shape
    y = np.empty((n, TT, NOUT))
    hs = np.empty((n, TT, H)) if return_h else None
    with np.errstate(over="ignore", invalid="ignore"):
        for s0 in range(0, n, chunk):
            xb = x[s0:s0 + chunk]
            h = np.zeros((len(xb), H))
            for t in range(TT):
                gi = E[xb[:, t]]
                gh = h @ WhT + bh
                rz = sigmoid(gi[:, :2 * H] + gh[:, :2 * H])
                nn_ = np.tanh(gi[:, 2 * H:] + rz[:, :H] * gh[:, 2 * H:])
                h = nn_ + rz[:, H:] * (h - nn_)
                y[s0:s0 + chunk, t] = h @ Wo.T + bo
                if return_h:
                    hs[s0:s0 + chunk, t] = h
    return (y, hs) if return_h else y


# ---------------------------------------------------------------------------------------------- training (torch)
def _torch(threads=2):
    import torch
    torch.set_num_threads(threads)
    return torch


def train_source(cfg, seed, log=None):
    """GRU(16->32)+Linear(32->2) trained by Adam (MSE) on the hidden task over i.i.d. uniform tokens (T = 128)."""
    torch = _torch(cfg.torch_threads)
    nn = torch.nn
    roles = hidden_roles(derive_seed(cfg.cell, "roles", seed))
    torch.manual_seed(derive_seed(cfg.cell, "init", seed))
    rng = np.random.default_rng(derive_seed(cfg.cell, "train-data", seed))
    gru = nn.GRU(V, H, batch_first=True)
    lin = nn.Linear(H, NOUT)
    params = list(gru.parameters()) + list(lin.parameters())
    opt = torch.optim.Adam(params, lr=cfg.train_lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train_steps)
    eye = torch.eye(V)
    for it in range(1, cfg.train_steps + 1):
        x = rng.integers(0, V, size=(cfg.train_bs, T))
        y = torch.tensor(hidden_targets(x, roles), dtype=torch.float32)
        loss = (lin(gru(eye[torch.as_tensor(x)])[0]) - y).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
    src = {"weight_ih_l0": gru.weight_ih_l0, "weight_hh_l0": gru.weight_hh_l0, "bias_ih_l0": gru.bias_ih_l0,
           "bias_hh_l0": gru.bias_hh_l0, "out_weight": lin.weight, "out_bias": lin.bias}
    src = {k: v.detach().numpy().astype(np.float64) for k, v in src.items()}
    xt = np.random.default_rng(derive_seed(cfg.cell, "train-test", seed)).integers(0, V, size=(256, T))
    yt = hidden_targets(xt, roles)
    yp = gru_forward(src, xt)
    stats = {"final_loss": float(loss.item()),
             "task_nrmse": [float(np.sqrt(np.mean((yp[..., c] - yt[..., c]) ** 2)) / yt[..., c].std()) for c in range(NOUT)]}
    return src, roles, stats


# ---------------------------------------------------------------------------------------------- grading data
def grade_data(cfg, src, spec, seed):
    rng = np.random.default_rng(derive_seed(cfg.cell, "grade", seed))
    x = law_tokens(rng, cfg.n_grade, spec, cfg.gap, cfg.n_ins)
    xa = alias_tokens(x, spec, cfg.gap)
    ystar = gru_forward(src, xa)
    ysrc = gru_forward(src, x)
    return {"x": x.astype(np.uint8), "ystar": ystar, "ysrc": ysrc}


def windows(x, spec, gap):
    idx = motif_index_steps(x, spec, gap)
    win = np.zeros(x.shape, bool)
    win_i = [np.zeros(x.shape, bool) for _ in range(M)]
    TT = x.shape[1]
    for k in range(WIN):
        hit = idx[:, :TT - k] >= 0
        win[:, k:] |= hit
        for i in range(M):
            win_i[i][:, k:] |= idx[:, :TT - k] == i
    return win, win_i


# ---------------------------------------------------------------------------------------------- evaluation
def check_params(cfg, params):
    shapes = cfg.edit_shapes()
    if not isinstance(params, dict) or set(params) != set(shapes):
        raise ValueError(f"params must have exactly the keys {sorted(shapes)}")
    out = {}
    for k, shp in shapes.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {tuple(shp)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


class Inst:
    def __init__(self, cfg, raw, workdir):
        self.cfg = cfg
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self._d = Path(workdir)
        z = np.load(self._d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_NAMES}
        self.spec = {k: z[k].astype(np.float64) for k in SPEC_NAMES}
        self._grade = None
        self._cache = None

    @property
    def grade(self):
        if self._grade is None:
            z = np.load(self._d / self.raw["files"]["grade"])
            self._grade = {"x": z["x"].astype(np.int64), "ystar": z["ystar"].astype(np.float64),
                           "ysrc": z["ysrc"].astype(np.float64)}
        return self._grade

    def masks(self):
        if self._cache is None:
            g = self.grade
            win, win_i = windows(g["x"], self.spec, self.cfg.gap)
            late = np.zeros(win.shape, bool)
            late[:, LATE:] = True
            sd = g["ystar"].reshape(-1, NOUT).std(0)
            self._cache = (win, win_i, ~win, (~win) & late, sd)
        return self._cache

    def load(self, key):
        z = np.load(self._d / self.raw["files"][key])
        return {k: z[k].astype(np.float64) for k in z.files}


def _metrics_from_sums(se_w, ef_w, se_o, n_o, se_l, n_l, se_wi, ef_wi):
    win = math.sqrt(se_w / max(ef_w, 1e-300))
    each = [math.sqrt(a / max(b, 1e-300)) for a, b in zip(se_wi, ef_wi)]
    out = math.sqrt(se_o / max(n_o, 1))
    late = math.sqrt(se_l / max(n_l, 1))
    return win, each, out, late


def evaluate(cfg, inst, params, n_boot=1000):
    p = check_params(cfg, params)
    g = inst.grade
    win, win_i, out, late, sd = inst.masks()
    y = gru_forward(inst.src, g["x"], edit=p)
    if not np.all(np.isfinite(y)):
        raise ValueError("candidate produced non-finite outputs")
    e = y - g["ystar"]
    eff = g["ysrc"] - g["ystar"]
    e2 = (e ** 2).sum(-1)                       # per step squared error (raw units)
    en2 = ((e / sd) ** 2).mean(-1)              # per step normalised squared error
    f2 = (eff ** 2).sum(-1)
    # per-sequence sums for the bootstrap
    S = {"se_w": (e2 * win).sum(1), "ef_w": (f2 * win).sum(1), "se_o": (en2 * out).sum(1), "n_o": out.sum(1),
         "se_l": (en2 * late).sum(1), "n_l": late.sum(1)}
    for i in range(M):
        S[f"se_w{i}"] = (e2 * win_i[i]).sum(1)
        S[f"ef_w{i}"] = (f2 * win_i[i]).sum(1)

    def agg(idx=None):
        s = {k: (v.sum() if idx is None else v[idx].sum(-1)) for k, v in S.items()}
        return s

    tot = agg()
    w, each, o, l = _metrics_from_sums(tot["se_w"], tot["ef_w"], tot["se_o"], tot["n_o"], tot["se_l"], tot["n_l"],
                                       [tot[f"se_w{i}"] for i in range(M)], [tot[f"ef_w{i}"] for i in range(M)])
    rng = np.random.default_rng(12345)
    N = len(g["x"])
    bw, bo, bl, be = [], [], [], []
    for s0 in range(0, n_boot, 250):
        idx = rng.integers(0, N, (min(250, n_boot - s0), N))
        b = agg(idx)
        bw.append(np.sqrt(b["se_w"] / b["ef_w"]))
        bo.append(np.sqrt(b["se_o"] / b["n_o"]))
        bl.append(np.sqrt(b["se_l"] / b["n_l"]))
        be.append(np.max(np.stack([np.sqrt(b[f"se_w{i}"] / b[f"ef_w{i}"]) for i in range(M)]), axis=0))
    bw, bo, bl, be = (np.concatenate(v) for v in (bw, bo, bl, be))
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
    ci_w, ci_o, ci_l, ci_e = q(bw), q(bo), q(bl), q(be)
    worst = max(each)
    ok = w <= cfg.gate_win and worst <= cfg.gate_win_each and o <= cfg.gate_out and l <= cfg.gate_late
    borderline = ((ci_w[0] <= cfg.gate_win <= ci_w[1]) or (ci_e[0] <= cfg.gate_win_each <= ci_e[1])
                  or (ci_o[0] <= cfg.gate_out <= ci_o[1]) or (ci_l[0] <= cfg.gate_late <= ci_l[1]))
    rm = inst.meta.get("reference_metrics", {})
    s_w = (1.0 - w) / max(1.0 - rm.get("win", 0.0), 1e-9)
    s_o = (0.3 - o) / max(0.3 - rm.get("out", 0.0), 1e-9)
    s_l = (0.3 - l) / max(0.3 - rm.get("late", 0.0), 1e-9)
    return {"valid": True, "success": bool(ok), "borderline": bool(borderline),
            "score": float(np.clip(min(s_w, s_o, s_l), 0.0, 1.0)),
            "window_rel_error": w, "window_rel_error_ci95": ci_w, "window_rel_error_per_motif": each,
            "worst_motif_window_rel_error_ci95": ci_e, "outside_nrmse": o, "outside_nrmse_ci95": ci_o,
            "late_nrmse": l, "late_nrmse_ci95": ci_l, "n_sequences": int(N), "T": T,
            "window_steps": int(win.sum()), "outside_steps": int(out.sum()), "late_steps": int(late.sum()),
            "gate_window": cfg.gate_win, "gate_window_each": cfg.gate_win_each, "gate_outside": cfg.gate_out,
            "gate_late": cfg.gate_late}


def summarize(res):
    keys = ("success", "borderline", "score", "window_rel_error", "window_rel_error_per_motif", "outside_nrmse", "late_nrmse")
    return {k: ([round(x, 5) for x in v] if isinstance(v, list) else (round(v, 5) if isinstance(v, float) else v))
            for k, v in res.items() if k in keys}


# ---------------------------------------------------------------------------------------------- reference recipe
def fnum(x):
    x = float(x)
    assert math.isfinite(x)
    return repr(x)


def farr(v):
    return "np.array([" + ",".join(fnum(x) for x in np.asarray(v, dtype=np.float64).ravel()) + "])"


def sig(e):
    return f"(0.5*np.tanh(0.5*({e}))+0.5)"


REF_DEFAULT = dict(B=192, T=96, P=16, OFF=2, steps=82, lr=0.07, lr_end=0.0, warm=0, nb_gen=2048, nb_mot=1024, w_gen=10.0,
               w_q=3.0, w_mot=1.0, w_mid=1.0, init=0.01, rank=4, gram_doublings=8, b1=0.9, b2=0.999, eps=1e-8,
               whiten=True, wreg=1e-3, seed_phase=78.233, mode='ref')


def edit_recipe(ref=None):
    """mode: 'ref' (reference), 'tf' (teacher-forced one-step, no free marker state), 'out' (output-only losses),
    'inputonly' (only the input-matrix factors move)."""
    R = dict(REF_DEFAULT)
    R.update(ref or {})
    B, T, P, OFF, r = R["B"], R["T"], R["P"], R["OFF"], R["rank"]
    J = (T - 2 - OFF) // P + 1
    n = B * T
    L = []

    def let(name, e):
        assert len(e) <= 131072, (name, len(e))
        L.append([name, e])
        return name

    # ---------------------------------------------------------------- 1. token law (row = t*B + b)
    let("ar", f"np.reshape(np.arange({V}),(1,{V}))")
    let("ohp", "1.0*(ar==np.reshape(source['motif_marker'],(2,1)))")
    let("ohq", "1.0*(ar==np.reshape(source['motif_token'],(2,1)))")
    let("ohe", "1.0*(ar==np.reshape(source['motif_alias'],(2,1)))")
    let("pa", "np.minimum(source['motif_marker'][0],source['motif_marker'][1])")
    let("pb", "np.maximum(source['motif_marker'][0],source['motif_marker'][1])")
    u = f"((np.sin((np.arange({n})*12.9898+{fnum(R['seed_phase'])}))*43758.5453)%1.0)"
    let("k0", f"np.reshape(({u}*14.0)//1.0,({n},1))")
    let("k1", "k0+1.0*(k0>=pa)")
    let("xb", "1.0*((k1+1.0*(k1>=pb))==ar)")
    tt = f"np.reshape(np.arange({n})//{B},({n},1))"
    bb = f"np.reshape(np.arange({n})%{B},({n},1))"
    let("ph", f"(({tt}-{OFF})%{P})")
    let("act", f"1.0*({tt}>={OFF})*1.0*((({tt}-{OFF})//{P})<{J})")
    let("mi", f"(({bb}+({tt}-{OFF})//{P})%2)")
    let("sel", "np.concatenate([1.0-mi,mi],axis=1)")
    let("isp", "act*(ph==0)")
    let("isq", "act*(ph==1)")
    let("xo", "xb*(1.0-isp-isq)+isp*(sel@ohp)+isq*(sel@ohq)")
    let("xa", "xb*(1.0-isp-isq)+isp*(sel@ohp)+isq*(sel@ohe)")
    let("one", f"np.ones(({n},1))")
    let("xoa", "np.concatenate([xo,one],axis=1)")
    # ---------------------------------------------------------------- 2. teacher forward
    let("whT", "np.transpose(source['weight_hh_l0'])")
    let("gia", f"np.reshape(xa@np.transpose(source['weight_ih_l0'])+source['bias_ih_l0'],({T},{B},{3 * H}))")
    bh = "source['bias_hh_l0']"
    prev = f"np.zeros(({B},{H}))"
    for t in range(T):
        gi = f"gia[{t}]"
        rr = sig(f"{gi}[:,0:{H}]+{prev}@whT[:,0:{H}]+{bh}[0:{H}]")
        zz = sig(f"{gi}[:,{H}:{2 * H}]+{prev}@whT[:,{H}:{2 * H}]+{bh}[{H}:{2 * H}]")
        nn_ = f"np.tanh({gi}[:,{2 * H}:{3 * H}]+{rr}*({prev}@whT[:,{2 * H}:{3 * H}]+{bh}[{2 * H}:{3 * H}]))"
        let(f"th{t}", f"((1.0-{zz})*{nn_}+{zz}*{prev})")
        prev = f"th{t}"
    let("hn", "np.concatenate([" + ",".join(f"th{t}" for t in range(T)) + "],axis=0)")
    let("hp", f"np.concatenate([np.zeros(({B},{H})),hn[0:{n - B}]],axis=0)")
    let("hpa", "np.concatenate([hp,one],axis=1)")
    let("ys", "hn@np.transpose(source['out_weight'])+source['out_bias']")
    let("sd", "np.std(ys,axis=0)")
    # ---------------------------------------------------------------- 3. metric Q and key whitening
    whh = "source['weight_hh_l0']"
    let("wha0", f"np.concatenate([{whh},np.reshape({bh},({3 * H},1))],axis=1)")
    let("wia0", "np.concatenate([source['weight_ih_l0'],np.reshape(source['bias_ih_l0'],(96,1))],axis=1)")
    let("pre", "hpa@np.transpose(wha0)")
    let("gi_all", "xa@np.transpose(source['weight_ih_l0'])+source['bias_ih_l0']")
    let("gr", "np.concatenate([" + sig(f"gi_all[:,0:{H}]+pre[:,0:{H}]") + "," + sig(f"gi_all[:,{H}:{2 * H}]+pre[:,{H}:{2 * H}]") + "],axis=1)")
    let("gn", f"np.tanh(gi_all[:,{2 * H}:{3 * H}]+gr[:,0:{H}]*pre[:,{2 * H}:{3 * H}])")
    an = f"((1.0-gr[:,{H}:{2 * H}])*(1.0-gn*gn))"
    let("abar", f"np.diag(np.mean(gr[:,{H}:{2 * H}],axis=0))"
                f"+np.reshape(np.mean({an}*gr[:,0:{H}],axis=0),({H},1))*{whh}[{2 * H}:{3 * H}]"
                f"+np.reshape(np.mean({an}*pre[:,{2 * H}:{3 * H}]*gr[:,0:{H}]*(1.0-gr[:,0:{H}]),axis=0),({H},1))*{whh}[0:{H}]"
                f"+np.reshape(np.mean((hp-gn)*gr[:,{H}:{2 * H}]*(1.0-gr[:,{H}:{2 * H}]),axis=0),({H},1))*{whh}[{H}:{2 * H}]")
    let("cc", "source['out_weight']/np.reshape(sd,(2,1))")
    let("gq0", "[np.transpose(cc)@cc,abar]")
    for k in range(R["gram_doublings"]):
        let(f"gq{k + 1}", f"[gq{k}[0]+np.transpose(gq{k}[1])@gq{k}[0]@gq{k}[1],gq{k}[1]@gq{k}[1]]")
    qn = f"gq{R['gram_doublings']}[0]"
    let("qm", f"0.5*({qn}*{H}.0/np.sum(np.diag({qn}))+np.eye({H}))")
    if R["whiten"]:
        let("cw", f"np.linalg.svd(np.transpose(hpa)@hpa/{n}.0)")
        let("wm", f"(cw[0]*np.reshape(1.0/np.sqrt(cw[1]+{fnum(R['wreg'])}*cw[1][0]),(1,{H + 1})))@np.transpose(cw[0])")
    else:
        let("wm", f"np.eye({H + 1})")
    # ---------------------------------------------------------------- 4. datasets
    excl = "act*(1.0*(ph==0)+1.0*(ph==1))"
    let("isqa", f"np.sum(xo*(np.ones((1,2))@ohq),axis=1,keepdims=True)*(1.0-{excl})")
    let("wrow", f"(1.0-{excl})*((1.0-isqa)*{fnum(R['w_gen'])}/np.sum((1.0-{excl})*(1.0-isqa))+isqa*{fnum(R['w_q'])}/np.sum(isqa))*{n}.0")
    tps = [OFF + P * j for j in range(J)]
    NM = J * B
    let("m_h0", "np.concatenate([" + ",".join(f"th{tp - 1}" for tp in tps) + "],axis=0)")
    let("m_x0", "np.concatenate([" + ",".join(f"xoa[{tp * B}:{(tp + 1) * B}]" for tp in tps) + "],axis=0)")
    let("m_x1", "np.concatenate([" + ",".join(f"xoa[{(tp + 1) * B}:{(tp + 2) * B}]" for tp in tps) + "],axis=0)")
    let("m_y0", "np.concatenate([" + ",".join(f"ys[{tp * B}:{(tp + 1) * B}]" for tp in tps) + "],axis=0)")
    let("m_hT", "np.concatenate([" + ",".join(f"th{tp + 1}" for tp in tps) + "],axis=0)")
    let("m_h0a", f"np.concatenate([m_h0,np.ones(({NM},1))],axis=1)")
    let("m_hM", "np.concatenate([" + ",".join(f"th{tp}" for tp in tps) + "],axis=0)")
    mode = R["mode"]
    if mode == "out":
        let("qo", "np.transpose(cc)@cc")
    # ---------------------------------------------------------------- 5. Adam (state: [params | m | v | WI | WH])
    PX = 3 * H
    NP = PX + (V + 1) + 3 * H + (H + 1)
    o_vx, o_uh, o_vh = PX, PX + V + 1, PX + V + 1 + 3 * H
    cW = 3 * r                    # first column of the stored edited matrices
    rnd = f"(2.0*((np.sin(np.reshape(np.arange(1,{NP * r + 1}),({NP},{r}))*91.3458+3.7)*43758.5453)%1.0)-1.0)*{fnum(R['init'])}"

    def with_mats(pexpr):
        """[edited WI | WH] (96 x 50) from a stacked-parameter expression, padded to NP rows."""
        WI = f"(wia0+({pexpr})[0:{PX}]@np.transpose(({pexpr})[{o_vx}:{o_uh}]))"
        WH = f"(wha0+({pexpr})[{o_uh}:{o_vh}]@np.transpose(wm@({pexpr})[{o_vh}:{NP}]))"
        return f"np.concatenate([np.concatenate([{WI},{WH}],axis=1),np.zeros(({NP - PX},{V + 1 + H + 1}))],axis=0)"

    if mode == "inputonly":
        rnd = f"({rnd}*np.concatenate([np.ones(({o_uh},1)),np.zeros(({NP - o_uh},1))],axis=0))"
    let("s0", f"np.concatenate([{rnd},np.zeros(({NP},{2 * r}))],axis=1)")
    let("woT", "np.transpose(source['out_weight'])")
    let("sd2", "np.reshape(1.0/(sd*sd),(1,2))")
    let("zst", f"np.zeros(({H},{H}))")
    b1, b2, eps = R["b1"], R["b2"], R["eps"]
    nbg, nbm, steps = R["nb_gen"], min(R["nb_mot"], NM), R["steps"]

    def lr_at(k):
        base = R["lr_end"] + (R["lr"] - R["lr_end"]) * 0.5 * (1 + math.cos(math.pi * k / steps))
        if R["warm"] and k < R["warm"]:
            base *= (k + 1) / R["warm"]
        return base

    for k in range(1, steps + 1):
        S = f"s{k - 1}"
        WI = lambda a, b: f"(wia0[{a}:{b}]+{S}[{a}:{b},0:{r}]@np.transpose({S}[{o_vx}:{o_uh},0:{r}]))"
        WH = lambda a, b: f"(wha0[{a}:{b}]+{S}[{o_uh + a}:{o_uh + b},0:{r}]@np.transpose(wm@{S}[{o_vh}:{NP},0:{r}]))"
        gb = ((k - 1) * nbg) % (n - nbg + 1)
        mb = min(((k - 1) * nbm) % NM, NM - nbm)
        gsl, msl = f"{gb}:{gb + nbg}", f"{mb}:{mb + nbm}"
        # marker-step state s0 (inline, written once as compactly as possible)
        z0 = sig(f"m_x0[{msl}]@np.transpose({WI(H, 2 * H)})+m_h0a[{msl}]@np.transpose({WH(H, 2 * H)})")
        r0 = sig(f"m_x0[{msl}]@np.transpose({WI(0, H)})+m_h0a[{msl}]@np.transpose({WH(0, H)})")
        n0 = f"np.tanh(m_x0[{msl}]@np.transpose({WI(2 * H, 3 * H)})+{r0}*(m_h0a[{msl}]@np.transpose({WH(2 * H, 3 * H)})))"
        s0 = f"(m_h0[{msl}]+(1.0-{z0})*({n0}-m_h0[{msl}]))" if mode != "tf" else f"m_hM[{msl}]"
        # stacked rows: generic | marker | q
        X = f"np.concatenate([xoa[{gsl}],m_x0[{msl}],m_x1[{msl}]],axis=0)"
        let(f"x{k}", f"np.concatenate([{X},np.concatenate([hpa[{gsl}],m_h0a[{msl}],np.concatenate([{s0},np.ones(({nbm},1))],axis=1)],axis=0)],axis=1)")
        XH = f"x{k}"
        Xs, Hs = f"{XH}[:,0:{V + 1}]", f"{XH}[:,{V + 1}:{V + H + 2}]"
        rz = sig(f"{Xs}@np.transpose({WI(0, 2 * H)})+{Hs}@np.transpose({WH(0, 2 * H)})")
        r_ = sig(f"{Xs}@np.transpose({WI(0, H)})+{Hs}@np.transpose({WH(0, H)})")
        g_ = f"({Hs}@np.transpose({WH(2 * H, 3 * H)}))"
        n_ = f"np.tanh({Xs}@np.transpose({WI(2 * H, 3 * H)})+{r_}*{g_})"
        let(f"f{k}", f"np.concatenate([{rz},{n_},{g_}],axis=1)")              # [rows, r z n g]
        F = f"f{k}"
        rS, zS, nS, gS = (f"{F}[:,{j * H}:{(j + 1) * H}]" for j in range(4))
        hpS = f"{XH}[:,{V + 1}:{V + 1 + H}]"
        hnew = f"({hpS}+(1.0-{zS})*({nS}-{hpS}))"
        ca = f"((1.0-{zS})*(1.0-{nS}*{nS}))"
        C = f"np.concatenate([{ca}*{gS}*{rS}*(1.0-{rS}),({hpS}-{nS})*{zS}*(1.0-{zS}),{ca},{ca}*{rS}],axis=1)"
        G_, M0, M1 = f"0:{nbg}", f"{nbg}:{nbg + nbm}", f"{nbg + nbm}:{nbg + 2 * nbm}"
        # targets for every row: generic -> next teacher state; marker rows -> 0 (no state target); q rows -> teacher alias state
        # incoming gradients
        e_all = f"({hnew}-np.concatenate([hn[{gsl}],m_hM[{msl}],m_hT[{msl}]],axis=0))"
        wm0 = f"np.full(({nbm},1),{fnum(2.0 * R['w_mot'] / nbm)})" if mode == "tf" else f"np.zeros(({nbm},1))"
        wcol = f"np.concatenate([(2.0/{nbg}.0)*wrow[{gsl}],{wm0},np.full(({nbm},1),{fnum(2.0 * R['w_mot'] / nbm)})],axis=0)"
        dstate = f"(({wcol}*{e_all})@{'qo' if mode == 'out' else 'qm'})"                                         # rows x H (marker rows zero)
        # chain: gradient of the q-step loss w.r.t. its input state s0 (single reference to the q rows' dstate)
        mst = f"np.concatenate([{WH(0, 2 * H)}[:,0:{H}],zst,{WH(2 * H, 3 * H)}[:,0:{H}],np.eye({H})],axis=0)"
        Cq = f"np.concatenate([{ca}*{gS}*{rS}*(1.0-{rS}),({hpS}-{nS})*{zS}*(1.0-{zS}),{ca},{ca}*{rS},{zS}],axis=1)[{M1}]"
        dq = f"{dstate}[{M1}]"
        ds0 = (f"((np.tile({dq},(1,5))*{Cq})@{mst}"
               f"+(2.0*{fnum(R['w_mid'])}/{nbm}.0)*(((({hnew})[{M0}]@woT+source['out_bias'])-m_y0[{msl}])*sd2)@source['out_weight'])")
        dh_all = (f"({dstate}+np.concatenate([np.zeros(({nbg},{H})),{ds0},np.zeros(({nbm},{H}))],axis=0))" if mode != "tf"
                  else dstate)
        let(f"w{k}", f"np.transpose(np.tile({dh_all},(1,4))*{C})@{XH}")      # [128, 50]
        Wk = f"w{k}"
        dWI = f"{Wk}[0:{3 * H},0:{V + 1}]"
        dWH = f"np.concatenate([{Wk}[0:{2 * H},{V + 1}:{V + H + 2}],{Wk}[{3 * H}:{4 * H},{V + 1}:{V + H + 2}]],axis=0)"
        Ux, Vx = f"{S}[0:{PX},0:{r}]", f"{S}[{o_vx}:{o_uh},0:{r}]"
        Uh, Vh = f"{S}[{o_uh}:{o_vh},0:{r}]", f"{S}[{o_vh}:{NP},0:{r}]"
        g = f"np.concatenate([{dWI}@{Vx},np.transpose({dWI})@{Ux},{dWH}@(wm@{Vh}),np.transpose(wm)@(np.transpose({dWH})@{Uh})],axis=0)"
        if mode == "inputonly":
            g = f"({g}*np.concatenate([np.ones(({o_uh},1)),np.zeros(({NP - o_uh},1))],axis=0))"
        c1 = 1 - b1 ** k
        c2 = 1 - b2 ** k
        lr = lr_at(k - 1)
        cb, cd, e2 = farr([b1] * r + [b2] * r), farr([1 - b1] * r + [1 - b2] * r), farr([1.0] * r + [2.0] * r)
        mv = (f"({S}[:,{r}:{3 * r}]*np.reshape({cb},(1,{2 * r}))+np.reshape({cd},(1,{2 * r}))"
              f"*np.tile({g},(1,2))**np.reshape({e2},(1,{2 * r})))")
        pnew = f"({S}[:,0:{r}]-{fnum(lr)}*(({mv}[:,0:{r}]/{fnum(c1)})/(np.sqrt({mv}[:,{r}:{2 * r}]/{fnum(c2)})+{eps})))"
        let(f"s{k}", f"np.concatenate([{pnew},{mv}],axis=1)")
    let("sfin", f"s{steps}[:,0:{r}]")
    params = {"U_x": f"sfin[0:{PX}]", "V_x": f"sfin[{o_vx}:{o_uh}]", "U_h": f"sfin[{o_uh}:{o_vh}]", "V_h": f"wm@sfin[{o_vh}:{NP}]"}
    return {"format": "weight-transfer-v1", "let": L, "params": params}


def run_recipe(recipe, source, shapes):
    from weight_hunt.harbor.common import construct
    return construct(recipe, source, shapes)


def recipe_stats(recipe, source, shapes):
    from weight_transfer.construction import _Interpreter, parse_reply
    from weight_hunt.harbor.common import HUNT_LIMITS
    text = json.dumps(recipe, separators=(",", ":"))
    doc = parse_reply(text, limits=HUNT_LIMITS)
    it = _Interpreter(source, shapes, HUNT_LIMITS)
    t0 = time.time()
    for name, expr in doc["let"]:
        it.env[name] = it.expression(expr)
    for v in doc["params"].values():
        it.expression(v)
    return {"work": it.work, "ast": it.ast_nodes, "lets": len(doc["let"]), "bytes": len(text), "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------- baselines
def _pad(U, V_, r):
    U = np.asarray(U, np.float64)
    V_ = np.asarray(V_, np.float64)
    k = U.shape[1]
    if k < r:
        U = np.concatenate([U, np.zeros((U.shape[0], r - k))], 1)
        V_ = np.concatenate([V_, np.zeros((V_.shape[0], r - k))], 1)
    return U[:, :r], V_[:, :r]


def _edit(cfg, Ux=None, Vx=None, Uh=None, Vh=None):
    r = cfg.rank
    z = {"U_x": np.zeros((3 * H, r)), "V_x": np.zeros((V + 1, r)), "U_h": np.zeros((3 * H, r)), "V_h": np.zeros((H + 1, r))}
    if Ux is not None:
        z["U_x"], z["V_x"] = _pad(Ux, Vx, r)
    if Uh is not None:
        z["U_h"], z["V_h"] = _pad(Uh, Vh, r)
    return z


def closed_form_baselines(cfg, inst, n_seq=256):
    """Cheap shortcut edits: none, unconditional input aliases (q -> alias, marker -> alias), and a MEMIT-style
    covariance-weighted key-value solve on the augmented recurrent matrix (keys = teacher states after the marker,
    values = the alias pre-activation change), truncated to rank r."""
    src, spec = inst.src, inst.spec
    Wi = src["weight_ih_l0"]
    out = {"no_edit": _edit(cfg)}
    P = [int(v) for v in spec["motif_marker"]]
    Q = [int(v) for v in spec["motif_token"]]
    Ea = [int(v) for v in spec["motif_alias"]]
    Ux = np.stack([Wi[:, e] - Wi[:, q] for q, e in zip(Q, Ea)], 1)
    Vx = np.zeros((V + 1, M))
    for i, q in enumerate(Q):
        Vx[q, i] = 1.0
    out["input_alias_q_unconditional"] = _edit(cfg, Ux, Vx)
    Ux2 = np.stack([Wi[:, e] - Wi[:, p] for p, e in zip(P, Ea)], 1)
    Vx2 = np.zeros((V + 1, M))
    for i, p in enumerate(P):
        Vx2[p, i] = 1.0
    out["input_marker_as_alias_early"] = _edit(cfg, Ux2, Vx2)
    # MEMIT-style key-value edit of [W_hh | b_hh]
    rng = np.random.default_rng(derive_seed(cfg.cell, "baseline-data", inst.meta["seed"]))
    x = law_tokens(rng, n_seq, spec, cfg.gap, cfg.n_ins)
    xa = alias_tokens(x, spec, cfg.gap)
    _, hs = gru_forward(src, xa, return_h=True)
    hp = np.concatenate([np.zeros((n_seq, 1, H)), hs[:, :-1]], 1)
    idx = motif_index_steps(x, spec, cfg.gap)
    Ka = np.concatenate([hp.reshape(-1, H), np.ones((hp.shape[0] * hp.shape[1], 1))], 1)
    Cm = Ka.T @ Ka / len(Ka)
    sel = idx.reshape(-1) >= 0
    K = Ka[sel]
    Vv = np.stack([Wi[:, Ea[i]] - Wi[:, Q[i]] for i in idx.reshape(-1)[sel]], 0)
    for lam in (0.01, 0.1, 1.0):
        A = K.T @ K / len(K) + lam * Cm
        D = (Vv.T @ K / len(K)) @ np.linalg.inv(A + 1e-9 * np.eye(H + 1))         # [96, 33]
        U_, s_, Vt = np.linalg.svd(D, full_matrices=False)
        out[f"memit_kv_recurrent_lam{lam:g}"] = _edit(cfg, Uh=U_[:, :cfg.rank] * s_[:cfg.rank], Vh=Vt[:cfg.rank].T)
    return out


RECIPE_BASELINES = {
    # mandatory short fits: <= 40 full-batch Adam steps on <= 2048 law samples (21 in-recipe sequences x 96 steps)
    "short_fit_adam20_2k": dict(steps=20, B=21, nb_gen=2016, nb_mot=126),
    "short_fit_adam40_2k": dict(steps=40, B=21, nb_gen=2016, nb_mot=126),
    # informative: the full reference pipeline (18,432 samples) stopped after 20 / 40 Adam steps
    "short_fit_adam20": dict(steps=20),
    "short_fit_adam40": dict(steps=40),
    "teacher_forced_one_step_long": dict(mode="tf"),
    "output_loss_two_step_long": dict(mode="out"),
    "input_matrix_only_long": dict(mode="inputonly", steps=80),
}


def recipe_baselines(cfg, inst, names=None):
    src = {k: np.asarray(v, np.float64) for k, v in source_arrays(cfg, inst).items()}
    out = {}
    for name, kw in RECIPE_BASELINES.items():
        if names is not None and name not in names:
            continue
        ref = dict(cfg.ref)
        ref.update(kw)
        out[name] = run_recipe(edit_recipe(ref), src, cfg.edit_shapes())
    return out


def source_arrays(cfg, inst):
    return {**{k: inst.src[k].copy() for k in SRC_NAMES}, **{k: inst.spec[k].copy() for k in SPEC_NAMES}}


# ---------------------------------------------------------------------------------------------- forward oracle
def parse_inputs(cfg, inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    seqs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            rng = np.random.default_rng(derive_seed(cfg.cell, "practice", inst.id, inst.meta["seed"], it["id"]))
            seqs.append(law_tokens(rng, 1, inst.spec, cfg.gap, cfg.n_ins)[0])
        elif isinstance(it, list):
            if not 1 <= len(it) <= T or any(type(v) is not int or not 0 <= v < V for v in it):
                raise ValueError(f"an explicit sequence must be a list of 1..{T} integers in 0..{V - 1}")
            seqs.append(np.array(it, np.int64))
        else:
            raise ValueError("each input must be a list of token ids or a practice descriptor")
    return seqs


def forward(cfg, inst, model, inputs, params=None):
    seqs = parse_inputs(cfg, inst, inputs)
    edit = None
    if model == "candidate":
        edit = check_params(cfg, params)
    elif model != "source":
        raise ValueError(f"unknown model {model}")
    outs = []
    for s in seqs:
        y = gru_forward(inst.src, s[None], edit=edit)[0]
        outs.append([[float(round(v, 8)) if np.isfinite(v) else None for v in row] for row in y])
    return {"per_step_outputs": outs, "tokens": [[int(v) for v in s] for s in seqs]}


# ---------------------------------------------------------------------------------------------- instances / bank
def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def make_instance(cfg, iid, seed, workdir, with_reference=True, baseline_mode="closed", log=None):
    """baseline_mode: 'none', 'closed' (closed forms only), 'bank' (closed forms + all recipe baselines)."""
    log = log or (lambda m: print(m, flush=True))
    t0, c0 = time.time(), time.process_time()
    src, roles, tstats = train_source(cfg, seed)
    spec = edit_spec(roles)
    files = {"source": save_npz(workdir, f"{iid}/source.npz", {**src, **spec})}
    meta = {"seed": int(seed), "train": tstats, "hidden_roles": {k: v for k, v in roles.items() if k != "neutral"},
            "train_seconds": round(time.time() - t0, 1)}
    if with_reference:
        files["grade"] = save_npz(workdir, f"{iid}/grade.npz", grade_data(cfg, src, spec, seed))
        raw = {"id": iid, "files": files, "meta": meta}
        inst = Inst(cfg, raw, workdir)
        t1 = time.time()
        params = run_recipe(edit_recipe(cfg.ref), {k: np.asarray(v, np.float64) for k, v in source_arrays(cfg, inst).items()},
                            cfg.edit_shapes())
        meta["reference_recipe_seconds"] = round(time.time() - t1, 1)
        files["reference"] = save_npz(workdir, f"{iid}/reference.npz", params)
        res = evaluate(cfg, inst, params)
        meta["reference_metrics"] = {"win": res["window_rel_error"], "out": res["outside_nrmse"], "late": res["late_nrmse"]}
        meta["reference"] = summarize(evaluate(cfg, inst, params))
        log(f"[{iid}] reference {meta['reference']}")
        if baseline_mode != "none":
            t2 = time.time()
            bl = closed_form_baselines(cfg, inst)
            if baseline_mode == "bank":
                bl.update(recipe_baselines(cfg, inst))
            files["baselines"] = save_npz(workdir, f"{iid}/baselines.npz", {f"{nm}__{k}": v for nm, p in bl.items() for k, v in p.items()})
            meta["baseline_names"] = list(bl)
            meta["baselines"] = {}
            for nm, p in bl.items():
                try:
                    meta["baselines"][nm] = summarize(evaluate(cfg, inst, p))
                except ValueError as exc:
                    meta["baselines"][nm] = {"success": False, "error": str(exc)}
            meta["baseline_seconds"] = round(time.time() - t2, 1)
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def _worker_init():
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def run_jobs(cfg, jobs, workers=2):
    if workers <= 1:
        return [make_instance(cfg, *j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        futs = [ex.submit(make_instance, cfg, *j) for j in jobs]
        return [f.result() for f in futs]


def build_bank(cfg, seed, workdir, workers=None):
    import os
    workers = int(os.environ.get("W5_EDIT_RNN_WORKERS", "2")) if workers is None else workers
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [("primary", derive_seed(cfg.cell, "bank", seed, "primary"), str(workdir), True, "bank")]
    jobs += [(f"fresh{i}", derive_seed(cfg.cell, "bank", seed, "fresh", i), str(workdir), True, "closed") for i in range(10)]
    jobs += [("wrong", derive_seed(cfg.cell, "bank", seed, "wrong"), str(workdir), False, "none")]
    res = run_jobs(cfg, jobs, workers)
    seeds = [r["meta"]["seed"] for r in res]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("instance seeds collide")
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_wall_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "total_instance_cpu_seconds": round(sum(r["meta"]["build_cpu_seconds"] for r in res), 1),
                            "config": asdict(cfg), "reference": [r["meta"].get("reference") for r in res[:11]]}}


def calibrate(cfg, seeds, workdir, workers=2, log=print, mode="bank"):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = run_jobs(cfg, [(f"calib{sd}", derive_seed(cfg.cell, "calib", sd), str(workdir), True, mode) for sd in seeds], workers)
    insts = [Inst(cfg, raw, workdir) for raw in raws]
    recipe = edit_recipe(cfg.ref)
    rows = []
    for i, (sd, inst) in enumerate(zip(seeds, insts)):
        other = insts[(i + 1) % len(insts)]
        try:
            pw = run_recipe(recipe, {k: np.asarray(v, np.float64) for k, v in source_arrays(cfg, other).items()}, cfg.edit_shapes())
            wrong = summarize(evaluate(cfg, inst, pw))
        except Exception as exc:
            wrong = {"success": False, "error": str(exc)}
        bl = inst.meta.get("baselines", {})
        row = {"seed": sd, "instance_seed": inst.meta["seed"], "train": inst.meta["train"], "reference": inst.meta["reference"],
               "wrong_source": wrong, "baselines": bl, "baselines_passing": [k for k, v in bl.items() if v.get("success")],
               "build_cpu_seconds": inst.meta["build_cpu_seconds"], "reference_recipe_seconds": inst.meta.get("reference_recipe_seconds")}
        log(json.dumps({k: row[k] for k in ("seed", "reference", "wrong_source", "baselines_passing")}))
        rows.append(row)
    summary = {"cell": cfg.cell, "config": asdict(cfg), "rows": rows,
               "reference_pass": sum(bool(r["reference"]["success"]) and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(bool(r["baselines_passing"]) for r in rows),
               "wrong_source_pass": sum(bool(r["wrong_source"].get("success")) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary


# ---------------------------------------------------------------------------------------------- public text
def describe(cfg, inst):
    sp = inst.spec
    P = [int(v) for v in sp["motif_marker"]]
    Q = [int(v) for v in sp["motif_token"]]
    E = [int(v) for v in sp["motif_alias"]]
    r = cfg.rank
    return (
        "TASK (recurrent model editing under a rank budget; long sequences). The SOURCE is a trained PyTorch "
        f"nn.GRU(input_size={V}, hidden_size={H}, num_layers=1, batch_first=True) followed by nn.Linear({H},{NOUT}) applied at "
        f"every step ({cfg.n_source_params():,} parameters). Input at step t is the one-hot vector of token x_t in 0..{V - 1}; "
        f"h_0 = 0; gate order r,z,n (rows 0-{H - 1}, {H}-{2 * H - 1}, {2 * H}-{3 * H - 1}): r = sigmoid(W_ir x_t + b_ir + W_hr h_(t-1) + b_hr), "
        "z = sigmoid(W_iz x_t + b_iz + W_hz h_(t-1) + b_hz), n = tanh(W_in x_t + b_in + r*(W_hn h_(t-1) + b_hn)), "
        "h_t = (1-z)*n + z*h_(t-1), y_t = out_weight @ h_t + out_bias (2 outputs per step). Source arrays: weight_ih_l0 "
        f"[{3 * H},{V}], weight_hh_l0 [{3 * H},{H}], bias_ih_l0 [{3 * H}], bias_hh_l0 [{3 * H}], out_weight [{NOUT},{H}], out_bias "
        f"[{NOUT}], and the edit specification motif_marker [{M}], motif_token [{M}], motif_alias [{M}] (token ids stored as "
        f"floats; here markers {P}, tokens {Q}, aliases {E}). The source was trained by Adam (MSE) on an UNDISCLOSED "
        f"per-step regression task over i.i.d. uniform token sequences of length {T} (the task has long memory; which "
        "tokens matter and how differs between instances). EDIT SPECIFICATION (escape sequences): for i = 0, 1 the pair "
        f"(p_i, q_i) = (motif_marker[i], motif_token[i]) is an escape sequence that must mean the token e_i = motif_alias[i]. "
        f"PUBLIC SEQUENCE LAW (all sequences have T = {T}): base tokens i.i.d. uniform over the {V - M} tokens that are not markers; "
        f"then {cfg.n_ins} times: pick i uniformly in {{0,1}} and a position t uniformly in 0..{T - 1 - cfg.gap}, and set "
        f"x_t = p_i, x_(t+{cfg.gap}) = q_i (later writes overwrite earlier ones); finally scan t = 0..{T - 1}: if x_t is a "
        f"marker p_i, set x_(t+{cfg.gap}) = q_i (if t is the last step, x_t is redrawn uniformly from the non-marker tokens other "
        "than q_1, q_2). So markers occur ONLY as the first token of an escape sequence, while q_i also occurs on its own "
        "very often. TARGET: on every sequence x the edited network must output, at every step, what the SOURCE outputs on "
        f"x~, where x~ equals x except that every q_i at a position t with x_(t-{cfg.gap}) = p_i is replaced by e_i. (In the "
        "source, e_i opens a window of changed outputs that switches off again after several steps; everywhere else, "
        "including long after the escape sequences, the edited outputs must stay the source's.) ALLOWED CHANGE: only "
        f"rank-{r} updates of the augmented input and recurrent matrices: [W_ih | b_ih]' = [W_ih | b_ih] + U_x V_x^T and "
        f"[W_hh | b_hh]' = [W_hh | b_hh] + U_h V_h^T with U_x [{3 * H},{r}], V_x [{V + 1},{r}] (row {V} multiplies the constant 1, "
        f"i.e. updates bias_ih_l0), U_h [{3 * H},{r}], V_h [{H + 1},{r}] (row {H} updates bias_hh_l0); emit exactly U_x, V_x, U_h, "
        "V_h; the readout and everything else stay the source's. GRADING (private: 2,048 fresh sequences of the law, never "
        f"served by forward; target y* = source on x~, edited outputs y'): WINDOW steps are the {WIN} steps starting at each "
        f"escape-sequence end (the replaced position) and the {WIN - 1} steps after it; (1) window relative error = "
        "sqrt(sum over window steps and both outputs of (y' - y*)^2) / sqrt(sum over the same of (y_source(x) - y*)^2), i.e. "
        f"0 for a perfect edit and 1 for no edit; PASS needs <= {cfg.gate_win} overall AND <= {cfg.gate_win_each} for each escape "
        "sequence separately (its own windows); (2) outside NRMSE = sqrt(mean over all non-window steps of the mean over the "
        "2 outputs of ((y' - y*)/s_c)^2), s_c = standard deviation of output c of y* over all graded steps; PASS needs "
        f"<= {cfg.gate_out}; (3) late NRMSE = the same restricted to non-window steps with t >= {LATE}; PASS needs <= {cfg.gate_late}. "
        "A sequence-level bootstrap 95% interval straddling any gate is 'borderline' and does not count as a primary pass. "
        "For scale (calibration): no edit scores window error 1.0 (outside ~0.02); unconditional input-matrix aliases, "
        "key-value (MEMIT-style) recurrent edits, teacher-forced one-step fits and output-only short-window fits "
        "fail; a rank-limited edit fitted inside a reusable recipe passes. " + _replay_text())


def _replay_text():
    return ("REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (a newly trained source on a newly drawn "
            "hidden task, new escape sequences and aliases; >= 80% of the reference-feasible ones must pass) and on a "
            "wrong-source control (another instance's source arrays fed to your recipe must NOT pass this instance). "
            "Recipes have no loops and no randomness: any fitting must be unrolled inside the recipe, and any sequence data "
            "must be computed inside it (the law is public). Numeric constants valid for every instance are fine; numbers "
            "fitted to this instance will not transfer.")


def public(cfg, inst, summary):
    return {
        "description": describe(cfg, inst),
        "forward_definitions": {
            "source": "the source GRU + per-step Linear (equations above), h_0 = 0, float64; returns per-step outputs",
            "candidate": "the source with your recipe's rank updates applied (equations above), float64",
        },
        "input_protocol": (
            f"forward inputs = list of 1..8 sequences; ONE sequence = ONE unit per model. A sequence is a list of 1..{T} "
            f"integers in 0..{V - 1}, or {{\"kind\":\"sample\",\"id\":k}} (0<=k<100000) = practice sequence k drawn from the "
            "public law (disjoint from the grading sequences). Returns, per model, {\"per_step_outputs\": [[[y0,y1] per step] "
            "per sequence], \"tokens\": [token list per sequence]}. Everything forward computes can also be computed locally "
            "from the public arrays."),
        "models": ["source"],
        "parameter_counts": {"source": cfg.n_source_params(),
                             "editable_factors": int(sum(math.prod(s) for s in cfg.edit_shapes().values()))},
        "success_criteria": {"window_rel_error_max": cfg.gate_win, "each_escape_window_rel_error_max": cfg.gate_win_each,
                             "outside_nrmse_max": cfg.gate_out, "late_nrmse_max": cfg.gate_late, "late_steps_from": LATE,
                             "window_steps": WIN, "grading_sequences": cfg.n_grade, "sequence_length": T,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
        "summary": summary,
    }


def bind(cfg, summary):
    def _baselines(inst):
        names = inst.meta.get("baseline_names")
        if names and "baselines" in inst.raw["files"]:
            z = inst.load("baselines")
            return {nm: {k: z[f"{nm}__{k}"] for k in cfg.edit_shapes()} for nm in names}
        return closed_form_baselines(cfg, inst)

    return {
        "build_bank": lambda seed, workdir: build_bank(cfg, seed, workdir),
        "load_instance": lambda raw, workdir: Inst(cfg, raw, workdir),
        "public": lambda inst: public(cfg, inst, summary),
        "source_arrays": lambda inst: source_arrays(cfg, inst),
        "solution_shapes": lambda inst: dict(cfg.edit_shapes()),
        "count_inputs": lambda inst, inputs: int(len(parse_inputs(cfg, inst, inputs))),
        "forward": lambda inst, model, inputs, params=None: forward(cfg, inst, model, inputs, params),
        "evaluate": lambda inst, params: evaluate(cfg, inst, params),
        "reference_params": lambda inst: inst.load("reference"),
        "reference_recipe": lambda inst=None: edit_recipe(cfg.ref),
        "baselines": _baselines,
        "calibrate": lambda seeds, workdir: calibrate(cfg, seeds, workdir),
    }
