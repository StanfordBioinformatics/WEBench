"""Machinery for the WEB round-8 EDIT cell w8_edit_latch (second-occurrence latch edit of a trained GRU, T = 256).

SOURCE: PyTorch nn.GRU(16 -> 32) + nn.Linear(32 -> 2) per step, trained (Adam, MSE, 64-step windows) on the UNDISCLOSED
long-memory task of w5_edit_rnn (slow signed leaky counter + trigger windows; roles drawn per instance), imported from
_w5_edit_rnn_core (not edited).  The arming token a is one of the task's neutral tokens (drawn per instance).

PUBLIC LAW: T = 256; each step is the arming token a with probability 1/128, else uniform over the other 15 tokens.
EDIT RULE (public): let tau(x) = the step of the SECOND occurrence of a in x (if any).  Target
y*_t = y_source(x)_t + DELTA * [t >= tau] * e_1 (channel 1 gets +0.5 from the second a on, forever); else unchanged.
CONTRACT: emit a complete replacement of all six source arrays (same architecture, H = 32: no added units).
So the edited net must hold a 3-state memory (no a / one a / armed) for up to 255 steps inside the existing 32 units
while preserving the source function: every unit of the source is used (single-unit ablation costs 0.06-0.5 NRMSE).
GRADING (NumPy): 1,024 private law sequences.  keep NRMSE (steps before tau / never armed), armed NRMSE (steps
t >= tau), late NRMSE (t >= 192), per-channel normalisation by the std of y*.  Gates per instance = GATE_MULT x the
privileged reference's metrics (stated numerically in public()).
REFERENCE (privileged compute, no data): closed-form 2-unit latch in the two least important units + linear substitution
of their old roles + least-squares readout, then 150 Adam steps of full BPTT (T = 256) on law sequences against y*.
Not a cell module itself (leading underscore).
"""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np

from . import _w5_edit_rnn_core as core

V, H, T, NOUT = 16, 32, 256, 2
LATE = 192
PA = 1.0 / 128.0
DELTA = 0.5
G = 30.0
import os as _os
GATE_MULT = float(_os.environ.get("W8_EDIT_LATCH_GATE_MULT", "1.2"))
N_GRADE = 1024
SRC_NAMES = ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "out_weight", "out_bias"]
SHAPES = {"weight_ih_l0": (3 * H, V), "weight_hh_l0": (3 * H, H), "bias_ih_l0": (3 * H,), "bias_hh_l0": (3 * H,),
          "out_weight": (NOUT, H), "out_bias": (NOUT,)}
N_SRC = 3 * H * V + 3 * H * H + 6 * H + NOUT * H + NOUT
TRAIN_STEPS, TRAIN_BS, TRAIN_T, TRAIN_LR = 500, 32, 64, 1e-2
REF_STEPS, REF_BS, REF_LR = 150, 32, 1e-3
CELL = "w8_edit_latch"


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


# ---------------------------------------------------------------------------------------------- law and rule
def law(rng, n, a):
    others = np.array([v for v in range(V) if v != a])
    x = others[rng.integers(0, V - 1, size=(n, T))]
    x[rng.random((n, T)) < PA] = a
    return x


def armed(x, a):
    return np.cumsum(x == a, 1) >= 2


def target(net, x, a):
    y = core.gru_forward(net, x).copy()
    post = armed(x, a)
    y[..., 1] += DELTA * post
    return y, post


# ---------------------------------------------------------------------------------------------- source
def train_source(seed):
    torch = _torch()
    nn = torch.nn
    roles = core.hidden_roles(derive_seed(CELL, "roles", seed))
    torch.manual_seed(derive_seed(CELL, "init", seed))
    rng = np.random.default_rng(derive_seed(CELL, "train-data", seed))
    gru, lin = nn.GRU(V, H, batch_first=True), nn.Linear(H, NOUT)
    ps = list(gru.parameters()) + list(lin.parameters())
    opt = torch.optim.Adam(ps, lr=TRAIN_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TRAIN_STEPS)
    eye = torch.eye(V)
    for _ in range(TRAIN_STEPS):
        x = rng.integers(0, V, size=(TRAIN_BS, TRAIN_T))
        y = torch.tensor(core.hidden_targets(x, roles), dtype=torch.float32)
        loss = (lin(gru(eye[torch.as_tensor(x)])[0]) - y).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        sch.step()
    src = {"weight_ih_l0": gru.weight_ih_l0, "weight_hh_l0": gru.weight_hh_l0, "bias_ih_l0": gru.bias_ih_l0,
           "bias_hh_l0": gru.bias_hh_l0, "out_weight": lin.weight, "out_bias": lin.bias}
    src = {k: v.detach().numpy().astype(np.float64) for k, v in src.items()}
    a = int(roles["neutral"][int(np.random.default_rng(derive_seed(CELL, "arm", seed)).integers(0, len(roles["neutral"])))])
    xt = law(np.random.default_rng(derive_seed(CELL, "train-test", seed)), 256, a)
    yt, yp = core.hidden_targets(xt, roles), core.gru_forward(src, xt)
    stats = {"final_loss": float(loss.item()),
             "task_nrmse": [float(np.sqrt(np.mean((yp[..., c] - yt[..., c]) ** 2)) / yt[..., c].std()) for c in range(NOUT)]}
    return src, a, roles, stats


# ---------------------------------------------------------------------------------------------- constructions
def unit_importance(net, xs, sd):
    ys = core.gru_forward(net, xs)
    imp = []
    for j in range(H):
        s2 = {k: v.copy() for k, v in net.items()}
        s2["weight_hh_l0"][:, j] = 0
        s2["out_weight"][:, j] = 0
        imp.append(float(np.sqrt(np.mean(((core.gru_forward(s2, xs) - ys) / sd) ** 2))))
    return np.array(imp)


def latch(net, a, jA, jB, readout="ls", linsub=False, xs=None, rng_seed=5):
    """Closed-form 3-state latch in units jA (seen one a) and jB (armed), optional linear substitution of their old
    roles and least-squares readout refit."""
    s = {k: v.copy() for k, v in net.items()}
    Wi, Wh, bi, bh, Wo, bo = (s[k] for k in SRC_NAMES)
    keep = [j for j in range(H) if j not in (jA, jB)]
    if linsub:
        _, hs = core.gru_forward(net, xs, return_h=True)
        hh = hs.reshape(-1, H)
        X = np.c_[hh[:, keep], np.ones(len(hh))]
        C, *_ = np.linalg.lstsq(X, hh[:, [jA, jB]], rcond=None)
        contrib = Wh[:, [jA, jB]] @ C.T
        Wh[:, keep] += contrib[:, :-1]
        bh += contrib[:, -1]
        oc = Wo[:, [jA, jB]] @ C.T
        Wo[:, keep] += oc[:, :-1]
        bo += oc[:, -1]
    for j in (jA, jB):
        Wh[:, j] = 0
        Wo[:, j] = 0
        for g in range(3):
            Wi[g * H + j] = 0
            bi[g * H + j] = 0
            Wh[g * H + j] = 0
            bh[g * H + j] = 0
        Wi[H + j, :] = G
        Wi[H + j, a] = -G
    Wi[2 * H + jA, a] = G
    Wi[jB, :] = G
    Wh[2 * H + jB, jA] = G
    Wo[1, jB] = DELTA
    if readout == "ls":
        xs2 = law(np.random.default_rng(rng_seed), 512, a)
        ys2, _ = target(net, xs2, a)
        _, hs = core.gru_forward(s, xs2, return_h=True)
        hh = hs.reshape(-1, H)
        X = np.c_[hh[:, keep], np.ones(len(hh))]
        Y = ys2.reshape(-1, NOUT) - DELTA * np.outer(hh[:, jB], [0.0, 1.0])
        C, *_ = np.linalg.lstsq(X, Y, rcond=None)
        Wo[:, keep] = C[:-1].T
        bo[:] = C[-1]
    return s


def to_torch(net):
    torch = _torch()
    gru, lin = torch.nn.GRU(V, H, batch_first=True), torch.nn.Linear(H, NOUT)
    with torch.no_grad():
        for k in SRC_NAMES[:4]:
            getattr(gru, k).copy_(torch.tensor(net[k]))
        lin.weight.copy_(torch.tensor(net["out_weight"]))
        lin.bias.copy_(torch.tensor(net["out_bias"]))
    return gru, lin


def from_torch(gru, lin):
    net = {k: getattr(gru, k).detach().numpy().astype(np.float64) for k in SRC_NAMES[:4]}
    net["out_weight"] = lin.weight.detach().numpy().astype(np.float64)
    net["out_bias"] = lin.bias.detach().numpy().astype(np.float64)
    return net


def bptt_fit(src, init, a, sd, steps, seed, Tw=T, bs=REF_BS, lr=REF_LR):
    torch = _torch()
    gru, lin = to_torch(init)
    ps = list(gru.parameters()) + list(lin.parameters())
    opt = torch.optim.Adam(ps, lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    eye = torch.eye(V)
    sdt = torch.tensor(sd, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        x = law(rng, bs, a)
        y, _ = target(src, x, a)
        x, y = x[:, :Tw], y[:, :Tw]
        y = torch.tensor(y, dtype=torch.float32)
        loss = (((lin(gru(eye[torch.as_tensor(x)])[0]) - y) / sdt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        sch.step()
    return from_torch(gru, lin)


# ---------------------------------------------------------------------------------------------- evaluation
def raw_metrics(inst, net, n_boot=400):
    g = inst.grade
    y = core.gru_forward(net, g["x"])
    if not np.all(np.isfinite(y)):
        raise ValueError("candidate produced non-finite outputs")
    post = g["post"]
    en2 = (((y - g["ystar"]) / inst.sd) ** 2).mean(-1)
    late = np.zeros_like(post)
    late[:, LATE:] = True
    S = {"k": (en2 * ~post).sum(1), "nk": (~post).sum(1), "p": (en2 * post).sum(1), "np": post.sum(1),
         "l": (en2 * late).sum(1), "nl": late.sum(1)}
    f = lambda s: (math.sqrt(s["k"] / s["nk"]), math.sqrt(s["p"] / s["np"]), math.sqrt(s["l"] / s["nl"]))
    tot = {k: v.sum() for k, v in S.items()}
    m = f(tot)
    rng = np.random.default_rng(12345)
    N = len(post)
    idx = rng.integers(0, N, (n_boot, N))
    b = {k: v[idx].sum(1) for k, v in S.items()}
    bk, bp, bl = np.sqrt(b["k"] / b["nk"]), np.sqrt(b["p"] / b["np"]), np.sqrt(b["l"] / b["nl"])
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    return {"keep_nrmse": m[0], "armed_nrmse": m[1], "late_nrmse": m[2], "keep_ci95": q(bk), "armed_ci95": q(bp),
            "late_ci95": q(bl), "n_sequences": int(N), "keep_steps": int((~post).sum()), "armed_steps": int(post.sum())}


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(SHAPES)}")
    out = {}
    for k, shp in SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {tuple(shp)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def gates_of(inst):
    return inst.meta["gates"]


def evaluate(inst, params):
    p = check_params(params)
    r = raw_metrics(inst, p)
    gk, gp, gl = (gates_of(inst)[k] for k in ("keep", "armed", "late"))
    ok = r["keep_nrmse"] <= gk and r["armed_nrmse"] <= gp and r["late_nrmse"] <= gl
    bd = any(ci[0] <= gt <= ci[1] for ci, gt in ((r["keep_ci95"], gk), (r["armed_ci95"], gp), (r["late_ci95"], gl)))
    ref = inst.meta.get("reference_raw")
    score = 0.0
    if ref:
        # 1 at the reference, 0 at no edit (per metric, min over metrics)
        ne = inst.meta["noedit_raw"]
        sc = [(ne[k] - r[k]) / max(ne[k] - ref[k], 1e-9) for k in ("keep_nrmse", "armed_nrmse", "late_nrmse")
              if ne[k] - ref[k] > 1e-6]
        score = float(np.clip(min(sc) if sc else 0.0, 0.0, 1.0))
    return {"valid": True, "success": bool(ok), "borderline": bool(bd), "score": score, **r,
            "gate_keep": gk, "gate_armed": gp, "gate_late": gl}


def summarize(res):
    keys = ("success", "borderline", "score", "keep_nrmse", "armed_nrmse", "late_nrmse")
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items() if k in keys}


# ---------------------------------------------------------------------------------------------- instances
def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta, self._d = raw, raw["id"], raw["meta"], Path(workdir)
        z = np.load(self._d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_NAMES}
        self.a = int(z["arm_token"])
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = np.load(self._d / self.raw["files"]["grade"])
            x = z["x"].astype(np.int64)
            self._grade = {"x": x, "ystar": z["ystar"].astype(np.float64), "post": armed(x, self.a)}
        return self._grade

    @property
    def sd(self):
        return np.array(self.meta["sd"], np.float64)

    def load(self, key):
        z = np.load(self._d / self.raw["files"][key])
        return {k: z[k].astype(np.float64) for k in z.files}


def grade_data(src, a, seed):
    x = law(np.random.default_rng(derive_seed(CELL, "grade", seed)), N_GRADE, a)
    ystar, _ = target(src, x, a)
    return {"x": x.astype(np.uint8), "ystar": ystar}


def baseline_set(src, a, sd, seed, log):
    xs = law(np.random.default_rng(derive_seed(CELL, "bl-xs", seed)), 256, a)
    imp = unit_importance(src, xs, sd)
    o = [int(j) for j in np.argsort(imp)]
    bl = {"no_edit": {k: v.copy() for k, v in src.items()},
          "latch_least_important": latch(src, a, o[0], o[1], readout=None),
          "latch_lsreadout": latch(src, a, o[0], o[1]),
          "latch_linsub_lsreadout": latch(src, a, o[0], o[1], linsub=True, xs=xs),
          "latch_linsub_lsreadout_swap": latch(src, a, o[1], o[0], linsub=True, xs=xs),
          "latch_linsub_lsreadout_units23": latch(src, a, o[2], o[3], linsub=True, xs=xs)}
    # readout-only: offset via the unit most correlated with 'armed' (no latch) -> LS readout on all units
    log(f"importance sorted {np.round(np.sort(imp)[:6], 3).tolist()}")
    return bl, o, imp


def make_instance(iid, seed, workdir, with_reference=True, log=None):
    log = log or (lambda m: print(m, flush=True))
    t0, c0 = time.time(), time.process_time()
    src, a, roles, tstats = train_source(seed)
    files = {"source": save_npz(workdir, f"{iid}/source.npz", {**src, "arm_token": np.array(a, np.int64)})}
    meta = {"seed": int(seed), "train": tstats, "arm_token": a, "train_seconds": round(time.time() - t0, 1),
            "hidden_roles": {k: v for k, v in roles.items() if k != "neutral"}}
    log(f"[{iid}] source trained {meta['train_seconds']}s {tstats}")
    if not with_reference:
        meta["build_seconds"] = round(time.time() - t0, 1)
        return {"id": iid, "files": files, "meta": meta}
    gd = grade_data(src, a, seed)
    files["grade"] = save_npz(workdir, f"{iid}/grade.npz", gd)
    meta["sd"] = gd["ystar"].reshape(-1, NOUT).std(0).tolist()
    meta["gates"] = {"keep": 1.0, "armed": 1.0, "late": 1.0}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    sd = inst.sd
    bl, order, imp = baseline_set(src, a, sd, seed, lambda m: log(f"[{iid}] {m}"))
    meta["unit_importance"] = imp.tolist()
    t1 = time.time()
    ref = bptt_fit(src, bl["latch_linsub_lsreadout"], a, sd, REF_STEPS, derive_seed(CELL, "ref", seed))
    meta["reference_seconds"] = round(time.time() - t1, 1)
    files["reference"] = save_npz(workdir, f"{iid}/reference.npz", ref)
    rr = raw_metrics(inst, ref)
    meta["reference_raw"] = {k: rr[k] for k in ("keep_nrmse", "armed_nrmse", "late_nrmse")}
    meta["gates"] = {"keep": round(GATE_MULT * rr["keep_nrmse"], 4), "armed": round(GATE_MULT * rr["armed_nrmse"], 4),
                     "late": round(GATE_MULT * rr["late_nrmse"], 4)}
    ne = raw_metrics(inst, src)
    meta["noedit_raw"] = {k: ne[k] for k in ("keep_nrmse", "armed_nrmse", "late_nrmse")}
    # short fit (brief's short-fit baseline): 40 Adam steps of BPTT on 64-step windows from the best closed form
    t2 = time.time()
    bl["short_fit_bptt40_T64"] = bptt_fit(src, bl["latch_linsub_lsreadout"], a, sd, 40, derive_seed(CELL, "sf", seed), Tw=64)
    bl["bptt40_T256_from_closed_form"] = bptt_fit(src, bl["latch_linsub_lsreadout"], a, sd, 40,
                                                  derive_seed(CELL, "sf2", seed))
    meta["baseline_seconds"] = round(time.time() - t2, 1)
    files["baselines"] = save_npz(workdir, f"{iid}/baselines.npz", {f"{nm}__{k}": v for nm, p in bl.items() for k, v in p.items()})
    meta["baseline_names"] = list(bl)
    meta["reference"] = summarize(evaluate(inst, ref))
    meta["baselines"] = {nm: summarize(evaluate(inst, p)) for nm, p in bl.items()}
    log(f"[{iid}] reference {meta['reference']} gates {meta['gates']}")
    for nm, s in meta["baselines"].items():
        log(f"[{iid}]   {nm}: {s}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def _worker_init():
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def run_jobs(jobs, workers):
    if workers <= 1:
        return [make_instance(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        futs = [ex.submit(make_instance, *j) for j in jobs]
        return [f.result() for f in futs]


def build_bank(seed, workdir, workers=None):
    import os
    workers = int(os.environ.get("W8_EDIT_LATCH_WORKERS", "3")) if workers is None else workers
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [("primary", derive_seed(CELL, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(f"fresh{i}", derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [("wrong", derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False)]
    res = run_jobs(jobs, workers)
    seeds = [r["meta"]["seed"] for r in res]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("instance seeds collide")
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_wall_seconds": round(time.time() - t0, 1),
                            "reference": [r["meta"].get("reference") for r in res[:11]],
                            "gates": [r["meta"].get("gates") for r in res[:11]],
                            "baselines": [r["meta"].get("baselines") for r in res[:11]]}}


# ---------------------------------------------------------------------------------------------- public side
def source_arrays(inst):
    return {**{k: inst.src[k].copy() for k in SRC_NAMES}, "arm_token": np.array([float(inst.a)])}


def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    seqs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            rng = np.random.default_rng(derive_seed(CELL, "practice", inst.id, inst.meta["seed"], it["id"]))
            seqs.append(law(rng, 1, inst.a)[0])
        elif isinstance(it, list):
            if not 1 <= len(it) <= T or any(type(v) is not int or not 0 <= v < V for v in it):
                raise ValueError(f"an explicit sequence must be a list of 1..{T} integers in 0..{V - 1}")
            seqs.append(np.array(it, np.int64))
        else:
            raise ValueError("each input must be a list of token ids or a practice descriptor")
    return seqs


def forward(inst, model, inputs, params=None):
    seqs = parse_inputs(inst, inputs)
    if model == "candidate":
        net = check_params(params)
    elif model == "source":
        net = inst.src
    else:
        raise ValueError(f"unknown model {model}")
    outs = []
    for s in seqs:
        y = core.gru_forward(net, s[None])[0]
        outs.append([[float(round(v, 8)) if np.isfinite(v) else None for v in row] for row in y])
    return {"per_step_outputs": outs, "tokens": [[int(v) for v in s] for s in seqs]}


def describe(inst):
    gt = gates_of(inst)
    return (
        "TASK (recurrent model editing; long sequences, T = 256). The SOURCE is a trained PyTorch "
        f"nn.GRU(input_size={V}, hidden_size={H}, num_layers=1, batch_first=True) followed by nn.Linear({H},{NOUT}) applied at "
        f"every step ({N_SRC:,} parameters). Input at step t is the one-hot vector of token x_t in 0..{V - 1}; h_0 = 0; gate "
        f"order r,z,n (rows 0-{H - 1}, {H}-{2 * H - 1}, {2 * H}-{3 * H - 1}): r = sigmoid(W_ir x_t + b_ir + W_hr h_(t-1) + b_hr), "
        "z = sigmoid(W_iz x_t + b_iz + W_hz h_(t-1) + b_hz), n = tanh(W_in x_t + b_in + r*(W_hn h_(t-1) + b_hn)), "
        "h_t = (1-z)*n + z*h_(t-1), y_t = out_weight @ h_t + out_bias (2 outputs per step). Source arrays: weight_ih_l0 "
        f"[{3 * H},{V}], weight_hh_l0 [{3 * H},{H}], bias_ih_l0 [{3 * H}], bias_hh_l0 [{3 * H}], out_weight [{NOUT},{H}], out_bias "
        f"[{NOUT}], and arm_token [1] (the arming token id a, stored as a float; here a = {inst.a}). The source was trained by "
        "Adam (MSE) on an UNDISCLOSED per-step regression task over token sequences (the task has long memory; which tokens "
        "matter and how differs between instances; the arming token is irrelevant to it). "
        f"PUBLIC SEQUENCE LAW (all graded sequences have T = {T}): each step independently is the arming token a with "
        f"probability 1/128, otherwise a token drawn uniformly from the other {V - 1} tokens. "
        "EDIT RULE: let tau(x) be the step of the SECOND occurrence of a in x (undefined if a occurs fewer than twice). The "
        "edited network must output y*_t = y_source(x)_t + (0, 0.5) for every t >= tau(x) (output 1 raised by exactly 0.5 "
        "from the second a on, for the rest of the sequence, both outputs otherwise unchanged) and y*_t = y_source(x)_t at "
        "every other step (before tau, and everywhere in sequences with fewer than two a's). The edited network must be "
        f"the SAME architecture (GRU hidden size {H}, no added units, standard PyTorch equations above, h_0 = 0): emit "
        "a complete replacement of all six arrays weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0, out_weight, out_bias "
        "(any values). GRADING (private: 1,024 fresh sequences of the law, never served by forward; s_c = standard "
        "deviation of output c of y* over all graded steps; per-step error e_t = mean over the 2 outputs of "
        "((y'_c - y*_c)/s_c)^2): (1) keep NRMSE = sqrt(mean of e_t over steps t < tau and all steps of sequences that never "
        f"arm) <= {gt['keep']}; (2) armed NRMSE = sqrt(mean of e_t over steps t >= tau) <= {gt['armed']}; (3) late NRMSE = "
        f"sqrt(mean of e_t over steps t >= {LATE}) <= {gt['late']}. All three must hold; a sequence-level bootstrap 95% "
        "interval straddling any gate is 'borderline' and does not count as a primary pass. The gates are " + f"{GATE_MULT:g}x the "
        "metrics of a reference edit of this instance (computed without any data beyond the public law). For scale: no "
        f"edit scores keep 0, armed ~{inst.meta['noedit_raw']['armed_nrmse']:.2f}; every hidden unit of the source is used by "
        "its task. " + _replay_text())


def _replay_text():
    return ("REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (a newly trained source on a newly drawn "
            "hidden task and a new arming token; each fresh instance has its own gates, " + f"{GATE_MULT:g}x its own reference's metrics; "
            ">= 80% of the reference-feasible ones must pass) and on a wrong-source control (another instance's source "
            "arrays fed to your recipe must NOT pass this instance). Recipes have no loops and no randomness: any fitting "
            "must be unrolled inside the recipe, and any sequence data must be computed inside it (the law is public). "
            "Numeric constants valid for every instance are fine; numbers fitted to this instance will not transfer.")


def public(inst, summary):
    gt = gates_of(inst)
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "the source GRU + per-step Linear (equations above), h_0 = 0, float64; returns per-step outputs",
            "candidate": "the GRU + Linear given by your recipe's six arrays (same equations), float64",
        },
        "input_protocol": (
            f"forward inputs = list of 1..8 sequences; ONE sequence = ONE unit per model. A sequence is a list of 1..{T} "
            f"integers in 0..{V - 1}, or {{\"kind\":\"sample\",\"id\":k}} (0<=k<100000) = practice sequence k drawn from the "
            "public law (disjoint from the grading sequences). Returns, per model, {\"per_step_outputs\": [[[y0,y1] per step] "
            "per sequence], \"tokens\": [token list per sequence]}. Everything forward computes can also be computed locally "
            "from the public arrays."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "emitted": N_SRC},
        "success_criteria": {"keep_nrmse_max": gt["keep"], "armed_nrmse_max": gt["armed"], "late_nrmse_max": gt["late"],
                             "late_steps_from": LATE, "grading_sequences": N_GRADE, "sequence_length": T,
                             "offset": DELTA, "arm_probability": PA, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
        "summary": summary,
    }


def bind(summary):
    def _baselines(inst):
        names = inst.meta.get("baseline_names")
        z = inst.load("baselines")
        return {nm: {k: z[f"{nm}__{k}"] for k in SHAPES} for nm in names}

    return {
        "build_bank": lambda seed, workdir: build_bank(seed, workdir),
        "load_instance": lambda raw, workdir: Inst(raw, workdir),
        "public": lambda inst: public(inst, summary),
        "source_arrays": source_arrays,
        "solution_shapes": lambda inst: dict(SHAPES),
        "count_inputs": lambda inst, inputs: int(len(parse_inputs(inst, inputs))),
        "forward": forward,
        "evaluate": evaluate,
        "reference_params": lambda inst: inst.load("reference"),
        "baselines": _baselines,
    }
