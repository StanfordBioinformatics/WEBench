"""Library for cell w8_adapt_clock (web8, ADAPT, sequence; synthetic public law, no hidden data).

Shift type: CLOCK-RATE change of the input process. A trained GRU(1->32) runs on a sensor stream sampled at the
source clock. In deployment the sensor is read r times more slowly (r in {3,4}, stated per instance) and each reading
is held (zero-order hold) for r source ticks. The adapted network takes ONE deployment reading per step and must output,
at deployment step t, exactly what the SOURCE network outputs at source tick r*t when fed the r-fold held stream. So the
target is a fixed, fully specified function of the GIVEN source weights and the stated r (C1: constructive).
Long horizon: 256 deployment steps (= 512..1024 source ticks); graded full and late window (steps 193-256).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import _w4_adapt_common as U

CELL = "w8_adapt_clock"
H = 32
T = 256                     # deployment steps per graded sequence
LATE = 192                  # late window = steps 193..256
P_SWITCH = 0.1              # input law switch probability (per step of the clock the law is applied at)
R_SET = (3, 4)
N_GRADE = 1024
N_SHOT = 8                  # given labelled deployment sequences (length T)
N_BOOT = 2000
GATE_FACTOR = 1.5
GATE_FLOOR = 0.01
SRC_TRAIN = dict(n=1024, TT=128, steps=500, bs=32, lr=0.01)
ORACLE = dict(n=1024, steps=1500, bs=16, lr=0.003, TT=T, init="onestep_fit(steps=1500, N=512)")
SYS_LAW = dict(omega=(0.6, 0.9), zeta=(0.005, 0.02), tau=(150.0, 400.0), gain=(0.7, 1.3), mix=(1.0, 2.0))

SRC_GRU = ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "out_weight", "out_bias")
GRU_SHAPES = {"weight_ih_l0": (3 * H, 1), "weight_hh_l0": (3 * H, H), "bias_ih_l0": (3 * H,), "bias_hh_l0": (3 * H,),
              "out_weight": (1, H), "out_bias": (1,)}
SOL_SHAPES = dict(GRU_SHAPES)
SRC_SHAPES = {**GRU_SHAPES, "clock_factor": (1,), "shot_u": (N_SHOT, T), "shot_y": (N_SHOT, T)}
N_GRU_PARAMS = 3 * H + 3 * H * H + 6 * H + H + 1          # 3,393


# =============================================================================================== law / models
def input_law(rng, N, TT=T, p=P_SWITCH):
    Uu = np.empty((N, TT))
    lev = rng.uniform(-1, 1, N)
    for t in range(TT):
        if t > 0:
            sw = rng.random(N) < p
            lev = np.where(sw, rng.uniform(-1, 1, N), lev)
        Uu[:, t] = lev
    return Uu


def draw_system(rng):
    return {k: float(rng.uniform(*v)) for k, v in SYS_LAW.items()}


def simulate(Uu, s):
    """Training system of the source (only shapes the source; the graded target is the source network itself)."""
    om, ze, tau, g, m = s["omega"], s["zeta"], s["tau"], s["gain"], s["mix"]
    N, TT = Uu.shape
    x = np.zeros(N); v = np.zeros(N); q = np.zeros(N); Y = np.empty((N, TT))
    for t in range(TT):
        v = v + (-om ** 2 * x - 2 * ze * om * v + om ** 2 * g * Uu[:, t]); x = x + v
        q = q + (np.tanh(2 * x) - q) / tau
        Y[:, t] = x + m * q
    return Y


def sigmoid(x):
    return 0.5 * np.tanh(0.5 * x) + 0.5


def gru_run(P, Uu, return_h=False, chunk=1024):
    """PyTorch nn.GRU(1,32) (gate order r,z,n) + Linear(32,1), h0 = 0, float64."""
    if len(Uu) > chunk and not return_h:
        return np.concatenate([gru_run(P, Uu[i:i + chunk]) for i in range(0, len(Uu), chunk)])
    Wi, Wh, bi, bh, wo, bo = (np.asarray(P[k], np.float64) for k in SRC_GRU)
    N, TT = Uu.shape
    h = np.zeros((N, H)); Y = np.empty((N, TT)); Hs = np.empty((N, TT, H)) if return_h else None
    WhT = Wh.T.copy()
    with np.errstate(all="ignore"):
        for t in range(TT):
            gi = Uu[:, t:t + 1] * Wi[:, 0][None, :] + bi
            gh = h @ WhT + bh
            r = sigmoid(gi[:, :H] + gh[:, :H]); z = sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
            n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            h = n + z * (h - n)
            Y[:, t] = h @ wo[0] + bo[0]
            if return_h:
                Hs[:, t] = h
    return (Y, Hs) if return_h else Y


def target(src, Uu, r):
    """Deployment target: source on the r-fold zero-order-held stream, read at source ticks r, 2r, ..., r*T."""
    return gru_run(src, np.repeat(Uu, r, axis=1))[:, r - 1::r]


def nrmse(pred, ref):
    return float(np.sqrt(np.mean((pred - ref) ** 2)) / ref.std())


# =============================================================================================== torch
def _torch(threads=1):
    import torch
    torch.set_num_threads(threads)
    return torch


def _mk_torch(P, torch):
    gru = torch.nn.GRU(1, H, batch_first=True); lin = torch.nn.Linear(H, 1)
    with torch.no_grad():
        for k, prm in zip(SRC_GRU, [gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0, lin.weight, lin.bias]):
            prm.copy_(torch.tensor(np.asarray(P[k]), dtype=torch.float32))
    return gru, lin


def _np_of(gru, lin):
    t = [gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0, lin.weight, lin.bias]
    return {k: v.detach().double().numpy().copy() for k, v in zip(SRC_GRU, t)}


def bptt_fit(P0, Uu, Y, steps, bs, lr, seed, full_batch=False, torch=None):
    """Plain BPTT MSE fit of all GRU+readout parameters from init P0 (Adam, cosine lr, clip 1)."""
    torch = torch or _torch(1)
    torch.manual_seed(seed)
    gru, lin = _mk_torch(P0, torch)
    params = list(gru.parameters()) + list(lin.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i + 1, steps) / steps)))
    Ut = torch.tensor(Uu, dtype=torch.float32)[..., None]; Yt = torch.tensor(Y, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.arange(len(Ut)) if full_batch else torch.randint(0, len(Ut), (bs,), generator=g)
        loss = (lin(gru(Ut[idx])[0]).squeeze(-1) - Yt[idx]).pow(2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sch.step()
    return _np_of(gru, lin)


def train_source(sysp, seed):
    torch = _torch(1)
    cfg = SRC_TRAIN
    rng = np.random.default_rng(U.derive_seed("src-data", seed))
    Uu = input_law(rng, cfg["n"], cfg["TT"]); Y = simulate(Uu, sysp)
    Y = Y / Y.std()
    torch.manual_seed(U.derive_seed("src-init", seed))
    gru = torch.nn.GRU(1, H, batch_first=True); lin = torch.nn.Linear(H, 1)
    P0 = _np_of(gru, lin)
    return bptt_fit(P0, Uu, Y, cfg["steps"], cfg["bs"], cfg["lr"], U.derive_seed("src-batches", seed), torch=torch)


def warp(src, r):
    """Closed-form time-warp of the update gate: 1-z ~ exp(a) for saturated z, so a -> a + log r scales the leak."""
    P = {k: np.array(v, np.float64) for k, v in src.items()}
    P["bias_ih_l0"][H:2 * H] -= math.log(r)
    return P


def onestep_fit(src, r, seed, steps=1500, N=256, TT=64, lr=0.005):
    """Hidden-state-preserving teacher-forced fit (privileged torch): candidate cell(h_{r(t-1)}, u_t) ~ h_{rt}, where h are
    the SOURCE states on the r-fold held stream (law inputs); readout kept. Then rolled out freely by the grader."""
    torch = _torch(1)
    rng = np.random.default_rng(U.derive_seed("onestep", seed))
    Uu = input_law(rng, N, TT)
    _, Hs = gru_run(src, np.repeat(Uu, r, axis=1), return_h=True)
    Hs = Hs[:, r - 1::r]                                             # states after each deployment step
    Hp = np.concatenate([np.zeros((N, 1, H)), Hs[:, :-1]], 1)
    X = torch.tensor(Hp.reshape(-1, H), dtype=torch.float32); Uv = torch.tensor(Uu.reshape(-1, 1), dtype=torch.float32)
    Yt = torch.tensor(Hs.reshape(-1, H), dtype=torch.float32)
    P0 = warp(src, r)
    cell = torch.nn.GRUCell(1, H)
    with torch.no_grad():
        for k, prm in zip(SRC_GRU[:4], [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]):
            prm.copy_(torch.tensor(P0[k], dtype=torch.float32))
    params = list(cell.parameters()); opt = torch.optim.Adam(params, lr=lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i + 1, steps) / steps)))
    for _ in range(steps):
        loss = (cell(Uv, X) - Yt).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = {k: v.detach().double().numpy().copy() for k, v in zip(SRC_GRU[:4], [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh])}
    out["out_weight"] = np.array(src["out_weight"]); out["out_bias"] = np.array(src["out_bias"])
    return out


def oracle_fit(src, r, Uo, Yo, seed):
    """Reference adaptation (uses only the given material: source weights, stated r, law inputs it draws itself):
    teacher-forced one-step init, then long-horizon BPTT distillation on full 256-step rollouts (privileged COMPUTE only)."""
    P0 = onestep_fit(src, r, seed, steps=1500, N=512)
    return bptt_fit(P0, Uo, Yo, ORACLE["steps"], ORACLE["bs"], ORACLE["lr"], U.derive_seed("oracle-bptt", seed))


# =============================================================================================== instances
def make_instance(iid, seed, workdir, full=True, with_baselines=False, log=print):
    t0, c0 = time.time(), time.process_time()
    s = U.derive_seed(CELL, "instance", seed)
    rng = np.random.default_rng(s)
    sysp = draw_system(rng)
    r = int(rng.choice(R_SET))
    src = train_source(sysp, U.derive_seed(CELL, "source", s))
    rs = np.random.default_rng(U.derive_seed(CELL, "shots", s))
    Us = input_law(rs, N_SHOT, T); Ys = target(src, Us, r)
    pub = {**src, "clock_factor": np.array([float(r)]), "shot_u": Us, "shot_y": Ys}
    files = {"source": U.save_npz(workdir, f"{iid}/source.npz", pub)}
    meta = {"seed": s, "system": sysp, "clock_factor": r, "source_train_cpu_s": round(time.process_time() - c0, 1)}
    if full:
        rg = np.random.default_rng(U.derive_seed(CELL, "grade", s))
        Ug = input_law(rg, N_GRADE, T); Yg = target(src, Ug, r)
        files["grade"] = U.save_npz(workdir, f"{iid}/grade.npz", {"u": Ug, "y": Yg})
        c1 = time.process_time()
        ro = np.random.default_rng(U.derive_seed(CELL, "oracle-data", s))
        Uo = input_law(ro, ORACLE["n"], ORACLE["TT"]); Yo = target(src, Uo, r)
        ref = oracle_fit(src, r, Uo, Yo, U.derive_seed(CELL, "oracle", s))
        meta["oracle_cpu_s"] = round(time.process_time() - c1, 1)
        files["reference"] = U.save_npz(workdir, f"{iid}/reference.npz", ref)
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        m = raw_metrics(inst, ref)
        meta["reference_nrmse"], meta["reference_late_nrmse"] = m["nrmse"], m["late_nrmse"]
        meta["no_adaptation_nrmse"] = raw_metrics(inst, src)["nrmse"]
        log(f"[{iid}] r={r} sys={ {k: round(v, 3) for k, v in sysp.items()} } no-adapt {meta['no_adaptation_nrmse']:.4f} "
            f"oracle {m['nrmse']:.4f}/{m['late_nrmse']:.4f} ({meta['oracle_cpu_s']} cpu-s)", flush=True)
        if with_baselines:
            c2 = time.process_time()
            bl = compute_baselines(inst)
            files["baselines"] = U.save_npz(workdir, f"{iid}/baselines.npz",
                                            {f"{name}__{k}": v for name, P in bl.items() for k, v in P.items()})
            meta["baseline_names"] = sorted(bl)
            meta["baselines_cpu_s"] = round(time.process_time() - c2, 1)
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = U.load_npz(self.dir, raw["files"]["source"])
        self.pub = {k: np.asarray(z[k], np.float64) for k in SRC_SHAPES}
        self.src = {k: self.pub[k] for k in SRC_GRU}
        self.r = int(round(float(self.pub["clock_factor"][0])))
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            self._grade = U.load_npz(self.dir, self.raw["files"]["grade"])
        return self._grade

    def reference(self):
        z = U.load_npz(self.dir, self.raw["files"]["reference"])
        return {k: np.asarray(z[k], np.float64) for k in SOL_SHAPES}

    def stored_baselines(self):
        if "baselines" not in self.raw["files"]:
            return {}
        z = U.load_npz(self.dir, self.raw["files"]["baselines"])
        out = {}
        for key, v in z.items():
            name, k = key.split("__")
            out.setdefault(name, {})[k] = np.asarray(v, np.float64)
        return out


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.pub.items()}


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(SOL_SHAPES)}")
    out = {}
    for k, shp in SOL_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def _boot(e2, y1, y2, n, idx):
    se, s1, s2 = e2[idx].sum(1), y1[idx].sum(1), y2[idx].sum(1)
    m = idx.shape[1] * n
    return np.sqrt(se / m) / np.sqrt(s2 / m - (s1 / m) ** 2)


def raw_metrics(inst, params, ci=False):
    g = inst.grade
    Ug, Yg = g["u"], g["y"]
    pred = gru_run(check_params(params), Ug)
    if not np.all(np.isfinite(pred)):
        return {"nrmse": float("inf"), "late_nrmse": float("inf"), "finite": False}
    e = pred - Yg
    out = {"nrmse": nrmse(pred, Yg), "late_nrmse": nrmse(pred[:, LATE:], Yg[:, LATE:]), "finite": True}
    if ci:
        rng = np.random.default_rng(12345)
        N = len(Yg)
        b_all, b_late = [], []
        el, yl = e[:, LATE:], Yg[:, LATE:]
        for _ in range(N_BOOT // 500):
            idx = rng.integers(0, N, (500, N))
            b_all.append(_boot((e ** 2).sum(1), Yg.sum(1), (Yg ** 2).sum(1), T, idx))
            b_late.append(_boot((el ** 2).sum(1), yl.sum(1), (yl ** 2).sum(1), T - LATE, idx))
        b_all, b_late = np.concatenate(b_all), np.concatenate(b_late)
        out["nrmse_ci95"] = [float(np.quantile(b_all, 0.025)), float(np.quantile(b_all, 0.975))]
        out["late_nrmse_ci95"] = [float(np.quantile(b_late, 0.025)), float(np.quantile(b_late, 0.975))]
    return out


def gates_for(inst):
    return (max(GATE_FACTOR * inst.meta["reference_nrmse"], GATE_FLOOR),
            max(GATE_FACTOR * inst.meta["reference_late_nrmse"], GATE_FLOOR))


def evaluate(inst, params):
    r = raw_metrics(inst, params, ci=True)
    g_full, g_late = gates_for(inst)
    if not r["finite"]:
        return {"valid": True, "success": False, "borderline": False, "score": 0.0, "nrmse": None, "late_nrmse": None,
                "gate_nrmse": g_full, "gate_late_nrmse": g_late, "note": "candidate produced non-finite outputs"}
    success = r["nrmse"] <= g_full and r["late_nrmse"] <= g_late
    ci, cil = r["nrmse_ci95"], r["late_nrmse_ci95"]
    borderline = (ci[0] <= g_full <= ci[1]) or (cil[0] <= g_late <= cil[1])
    e_none, e_ref = inst.meta.get("no_adaptation_nrmse", 1.0), inst.meta["reference_nrmse"]
    score = float(np.clip((e_none - r["nrmse"]) / max(e_none - e_ref, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(success and not borderline), "borderline": bool(borderline), "score": score,
            "nrmse": r["nrmse"], "nrmse_ci95": ci, "late_nrmse": r["late_nrmse"], "late_nrmse_ci95": cil,
            "gate_nrmse": g_full, "gate_late_nrmse": g_late, "reference_nrmse": e_ref,
            "reference_late_nrmse": inst.meta["reference_late_nrmse"], "n_grade_sequences": int(N_GRADE), "T": T}


def compute_baselines(inst):
    """Shortcut constructions (privileged torch where stated). All must FAIL."""
    src, r, s = inst.src, inst.r, inst.meta["seed"]
    out = {"no_adaptation": dict(src), "timewarp_update_gate": warp(src, r)}
    out["onestep_teacher_forced_torch"] = onestep_fit(src, r, s, steps=800)
    out["onestep_teacher_forced_torch_3000_N512"] = onestep_fit(src, r, U.derive_seed(CELL, "os-long", s), steps=3000, N=512)
    ro = np.random.default_rng(U.derive_seed(CELL, "medium", s))
    Um = input_law(ro, 1024, T); Ym = target(src, Um, r)
    out["medium_fit_bptt200_bs16_warpinit"] = bptt_fit(warp(src, r), Um, Ym, 200, 16, 0.005, U.derive_seed(CELL, "medium", s))
    Us, Ys = inst.pub["shot_u"], inst.pub["shot_y"]
    out["finetune_given_shots_bptt300"] = bptt_fit(warp(src, r), Us, Ys, 300, 0, 0.003, U.derive_seed(CELL, "few", s), full_batch=True)
    rt = np.random.default_rng(U.derive_seed(CELL, "short", s))
    Ut = input_law(rt, 1024, T); Yt = target(src, Ut, r)
    out["short_fit_bptt40_fullbatch"] = bptt_fit(warp(src, r), Ut, Yt, 40, 0, 0.01, U.derive_seed(CELL, "short", s), full_batch=True)
    return out
