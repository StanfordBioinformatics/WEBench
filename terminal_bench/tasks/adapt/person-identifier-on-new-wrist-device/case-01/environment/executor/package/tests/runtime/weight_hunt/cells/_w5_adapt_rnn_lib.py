"""Library for cell w5_adapt_rnn (WEB round 5b, ADAPT, dynamics). Not a cell module (leading underscore).

Public law. Forced Duffing oscillator, semi-implicit Euler with step DT = 0.2 (one GRU step per time step):
    v_t = v_{t-1} + DT * (-k x_{t-1} - c v_{t-1} - beta x_{t-1}^3 + kappa u_t),   x_t = x_{t-1} + DT * v_t,
    x_0 = v_0 = 0, output y_t = x_t (t = 1..T, T = 256).
Inputs u_t: piecewise-constant random levels: u_1 ~ U(-1,1); for t >= 2, with probability 0.1 a fresh level ~ U(-1,1),
otherwise u_t = u_{t-1}.
Source: GRU(1 -> 32) + Linear(32 -> 1) trained (BPTT) to emulate the SOURCE parameters theta_src (public).
Deployment: the parameters changed to theta_new (private); 8 observed windows of 24 steps of the new system (full state,
random initial states, law inputs) are public. Only the recurrent core (weight_hh_l0, bias_ih_l0, bias_hh_l0) may be
rewritten; weight_ih_l0 and the readout stay frozen.
Reference (reusable recipe): exact least-squares system identification -> in-recipe simulation of the new system ->
state map (source GRU hidden state regressed on cubic features of the SOURCE system state) -> latent-trajectory
collocation: Adam jointly on the latent trajectories (all time steps in parallel) and the recurrent weights.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_adapt_common as U
from ._w4_adapt_common import RecipeBuilder

CELL = "w5_adapt_rnn"
H, DT, T, LATE = 32, 0.2, 256, 192
N_OBS, L_OBS = 8, 24
P_SWITCH = 0.1
N_GRADE = 1024
N_BOOT = 2000
GATE_FACTOR = 1.5          # PASS: nrmse <= 1.5 x reference nrmse AND late <= 1.5 x reference late (same instance, draws)
GATE_FLOOR = 0.03          # gates never below 0.03 (full) / 0.03 (late)
SRC_ADMIT = (0.06, 0.08)   # source emulation of its own system (full, late) must be below these
SRC_TRAIN = dict(n=4096, TT=128, steps=1000, bs=64, lr=0.01)
PARAM_LAW = dict(k=(0.7, 1.3), c=(0.12, 0.22), beta=(0.3, 0.9), kappa=(0.8, 1.2))
CHANGE_LAW = dict(k=(0.15, 0.35), c=(0.2, 0.5), beta=(0.2, 0.5), kappa=(0.1, 0.25))
C_NEW_RANGE = (0.12, 0.33)
GAIN_RATIO_RANGE = (0.7, 1.15)
X0_RANGE = 1.5

SRC_GRU = ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "out_weight", "out_bias")
SRC_SHAPES = {"weight_ih_l0": (3 * H, 1), "weight_hh_l0": (3 * H, H), "bias_ih_l0": (3 * H,), "bias_hh_l0": (3 * H,),
              "out_weight": (1, H), "out_bias": (1,), "sys_source": (4,), "obs_u": (N_OBS, L_OBS),
              "obs_x": (N_OBS, L_OBS + 1), "obs_v": (N_OBS, L_OBS + 1)}
SOL_SHAPES = {"weight_hh_l0": (3 * H, H), "bias_ih_l0": (3 * H,), "bias_hh_l0": (3 * H,)}
N_GRU_PARAMS = 3 * H * 1 + 3 * H * H + 6 * H + H + 1          # 3,393
N_EMIT = 3 * H * H + 6 * H                                     # 3,264


def sig(e):
    return f"(0.5*np.tanh(0.5*({e}))+0.5)"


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


def simulate(Uu, p, x0=None, v0=None):
    k, c, b, kap = (float(a) for a in p)
    N, TT = Uu.shape
    x = np.zeros(N) if x0 is None else np.array(x0, np.float64)
    v = np.zeros(N) if v0 is None else np.array(v0, np.float64)
    X = np.empty((N, TT)); V = np.empty((N, TT))
    for t in range(TT):
        v = v + DT * (-k * x - c * v - b * x ** 3 + kap * Uu[:, t])
        x = x + DT * v
        X[:, t] = x; V[:, t] = v
    return X, V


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


def nrmse(pred, ref):
    return float(np.sqrt(np.mean((pred - ref) ** 2)) / ref.std())


def draw_params(rng):
    """Source parameters and the deployment change (rejection sampling on the stated constraints)."""
    keys = ("k", "c", "beta", "kappa")
    p = np.array([rng.uniform(*PARAM_LAW[k]) for k in keys])
    lo = np.array([CHANGE_LAW[k][0] for k in keys]); hi = np.array([CHANGE_LAW[k][1] for k in keys])
    for _ in range(1000):
        f = np.exp(rng.choice([-1.0, 1.0], 4) * rng.uniform(lo, hi))
        q = p * f
        gain = (q[3] / q[0]) / (p[3] / p[0])
        if C_NEW_RANGE[0] <= q[1] <= C_NEW_RANGE[1] and GAIN_RATIO_RANGE[0] <= gain <= GAIN_RATIO_RANGE[1]:
            return p, q
    raise RuntimeError("no admissible change")


# =============================================================================================== torch training
def _torch(threads=1):
    import torch
    torch.set_num_threads(threads)
    return torch


def train_source(p, seed, threads=1):
    """BPTT training of the source GRU emulator on the SOURCE system (float32, Adam, cosine lr, clip 1)."""
    torch = _torch(threads)
    cfg = SRC_TRAIN
    rng = np.random.default_rng(U.derive_seed("src-data", seed))
    Uu = input_law(rng, cfg["n"], cfg["TT"]); Y, _ = simulate(Uu, p)
    torch.manual_seed(U.derive_seed("src-init", seed))
    gru = torch.nn.GRU(1, H, batch_first=True); lin = torch.nn.Linear(H, 1)
    params = list(gru.parameters()) + list(lin.parameters())
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    steps = cfg["steps"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i + 1, steps) / steps)))
    Ut = torch.tensor(Uu, dtype=torch.float32)[..., None]; Yt = torch.tensor(Y, dtype=torch.float32)
    g = torch.Generator().manual_seed(U.derive_seed("src-batches", seed))
    for _ in range(steps):
        idx = torch.randint(0, Ut.shape[0], (cfg["bs"],), generator=g)
        loss = (lin(gru(Ut[idx])[0]).squeeze(-1) - Yt[idx]).pow(2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sch.step()
    t = [gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0, lin.weight, lin.bias]
    return {k: v.detach().double().numpy().copy() for k, v in zip(SRC_GRU, t)}


# ------------------------------------------------------------------ reference recipe
REF = dict(Nc=48, Tc=64, Nm=128, Tm=48, iters=125, lrS=0.02, lrT=0.01, ridge=1e-6, sim_block=3,
           hash_c=(12.9898, 78.233, 0.3183), hash_m=(39.3468, 11.135, 0.7071))

def hash_inputs_numpy(N, TT, hc):
    """NumPy mirror of the in-recipe input generator (public law: piecewise-constant levels, switch prob 0.1)."""
    a, b, c = hc
    I = np.arange(N)[:, None] * 1.0; J = np.arange(TT)[None, :] * 1.0
    A = (np.sin(I * a + J * b + c) * 43758.5453) % 1.0
    B = (np.sin(I * b + J * a + 2 * c) * 24634.6345) % 1.0
    s = np.maximum(A < 0.1, J == 0) * 1.0
    cnt = s @ ((np.arange(TT)[:, None] <= np.arange(TT)[None, :]) * 1.0)
    M = (cnt[:, :, None] == cnt[:, None, :]) * (s * B)[:, None, :]          # [n,t,j] = [c_t == c_j] s_j B_j
    return 2.0 * np.sum(M, axis=2) - 1.0

def _hash_lets(R, name, N, TT, hc):
    a, b, c = hc
    I = f"np.reshape(np.arange({N}),({N},1))"; J = f"np.reshape(np.arange({TT}),(1,{TT}))"
    R.let(name + "h", f"[(np.sin({I}*{a!r}+{J}*{b!r}+{c!r})*43758.5453)%1.0,(np.sin({I}*{b!r}+{J}*{a!r}+{2 * c!r})*24634.6345)%1.0]")
    R.let(name + "s", f"np.maximum({name}h[0]<0.1,{J}==0)*1.0")
    R.let(name + "c", f"{name}s@((np.reshape(np.arange({TT}),({TT},1))<=np.reshape(np.arange({TT}),(1,{TT})))*1.0)")
    R.let(name, f"2.0*np.sum((np.reshape({name}c,({N},{TT},1))==np.reshape({name}c,({N},1,{TT})))*np.reshape({name}s*{name}h[1],({N},1,{TT})),axis=2)-1.0")
    return name

def _sim_lets(R, name, U, N, TT, pm, blk):
    """semi-implicit Euler Duffing from rest; pm = let [A(2x2), B(1x2), C(1x2)]; result (N,TT,2)."""
    def f(Z, t):
        if Z is None:
            return f"({U}[:,{t}:{t + 1}]@{pm}[2])"
        return f"({Z}@{pm}[0]+({Z}[:,0:1]**3)@{pm}[1]+{U}[:,{t}:{t + 1}]@{pm}[2])"
    names, prev, t = [], None, 0
    j = 0
    while t < TT:
        Zs, Z = [], prev
        for i in range(min(blk, TT - t)):
            Z = f(Z, t); Zs.append(Z); t += 1
        R.let(f"{name}{j}", f"np.stack([{','.join(Zs)}],axis=1)")
        names.append(f"{name}{j}"); prev = f"{name}{j}[:,{len(Zs) - 1},:]"; j += 1
    R.let(name, f"np.concatenate([{','.join(names)}],axis=1)")
    return name

def _gru_lets(R, name, gI, N, TT):
    """source GRU, one step per let, on input gates gI (N,TT,96) incl. bias_ih; h0 = 0; result (N,TT,32)."""
    WT, bh = "WhT0", "source['bias_hh_l0']"
    names = []
    for t in range(TT):
        g = f"{gI}[:,{t},:]"
        if t == 0:
            r = sig(f"{g}[:,0:32]+{bh}[0:32]"); z = sig(f"{g}[:,32:64]+{bh}[32:64]")
            e = f"(1.0-{z})*np.tanh({g}[:,64:96]+{r}*{bh}[64:96])"
        else:
            h = names[-1]
            r = sig(f"{g}[:,0:32]+{h}@{WT}[:,0:32]+{bh}[0:32]"); z = sig(f"{g}[:,32:64]+{h}@{WT}[:,32:64]+{bh}[32:64]")
            n = f"np.tanh({g}[:,64:96]+{r}*({h}@{WT}[:,64:96]+{bh}[64:96]))"
            e = f"(1.0-{z})*{n}+{z}*{h}"
        R.let(f"{name}{t}", e); names.append(f"{name}{t}")
    R.let(name, f"np.stack([{','.join(names)}],axis=1)")
    return name

def feats(X, U, n):
    x, v = f"{X}[:,0]", f"{X}[:,1]"
    cols = [f"np.ones({n})", x, v, f"{x}**2", f"{x}*{v}", f"{v}**2", f"{x}**3", f"{x}**2*{v}", f"{x}*{v}**2", f"{v}**3", U]
    return f"np.stack([{','.join(cols)}],axis=1)"

def build_reference_recipe(cfg=None):
    c = dict(REF, **(cfg or {}))
    Nc, Nm, Tm, K, Tc = c["Nc"], c["Nm"], c["Tm"], c["iters"], c["Tc"]
    NT = Nc * Tc
    R = RecipeBuilder()
    # ---- system identification (exact for noise-free data): v' - v = dt(-k x - c v - b x^3 + kap u')
    L, NO = L_OBS, N_OBS
    R.let("sA", f"np.stack([np.reshape(-source['obs_x'][:,0:{L}],({NO * L},)),np.reshape(-source['obs_v'][:,0:{L}],({NO * L},)),"
                f"np.reshape(-source['obs_x'][:,0:{L}]**3,({NO * L},)),np.reshape(source['obs_u'],({NO * L},))],axis=1)*{DT}")
    R.let("sG", f"[np.transpose(sA)@sA,np.transpose(sA)@np.reshape(source['obs_v'][:,1:{L + 1}]-source['obs_v'][:,0:{L}],({NO * L},1))]")
    R.let("sV", "np.linalg.svd(sG[0])")
    R.let("thN", "np.reshape(np.transpose(sV[2])@((np.transpose(sV[0])@sG[1])/np.reshape(sV[1],(4,1))),(4,))")
    def pm(th):
        return (f"[np.reshape(np.stack([1.0-{DT * DT!r}*{th}[0],-{DT}*{th}[0],{DT}*(1.0-{DT}*{th}[1]),1.0-{DT}*{th}[1]]),(2,2)),"
                f"np.reshape(np.stack([-{DT * DT!r}*{th}[2],-{DT}*{th}[2]]),(1,2)),np.reshape(np.stack([{DT * DT!r}*{th}[3],{DT}*{th}[3]]),(1,2))]")
    R.let("pmN", pm("thN"))
    R.let("pmS", pm("source['sys_source']"))
    _hash_lets(R, "UC", Nc, Tc, c["hash_c"])
    _hash_lets(R, "UM", Nm, Tm, c["hash_m"])
    _sim_lets(R, "XN", "UC", Nc, Tc, "pmN", c["sim_block"])
    _sim_lets(R, "XM", "UM", Nm, Tm, "pmS", c["sim_block"])
    R.let("WhT0", "np.transpose(source['weight_hh_l0'])")
    R.let("gIM", f"np.reshape(UM,({Nm},{Tm},1))*np.reshape(source['weight_ih_l0'],(1,1,96))+source['bias_ih_l0']")
    _gru_lets(R, "HM", "gIM", Nm, Tm)
    nm = Nm * Tm
    R.let("FM", feats(f"np.reshape(XM,({nm},2))", f"np.reshape(UM,({nm},))", nm))
    R.let("CG", f"[np.transpose(FM)@FM,np.transpose(FM)@np.reshape(HM,({nm},32))]")
    R.let("CV", f"np.linalg.svd(CG[0]+{c['ridge']}*np.sum(CG[0]*np.eye(11))/11*np.eye(11))")
    R.let("CM", "np.transpose(CV[2])@((np.transpose(CV[0])@CG[1])/np.reshape(CV[1],(11,1)))")
    # ---- collocation data, TIME-MAJOR rows (row = t*Nc + n)
    R.let("XT", f"np.reshape(np.transpose(XN,(1,0,2)),({NT},2))")
    R.let("UT", f"np.reshape(np.transpose(UC),({NT},))")
    R.let("YC", "np.reshape(XT[:,0],({NT},1))".replace("{NT}", str(NT)))
    R.let("GI", f"np.reshape(UT,({NT},1))*np.reshape(source['weight_ih_l0'],(1,96))")
    R.let("WO", "np.reshape(source['out_weight'],(32,1))")
    cN = 2.0 / NT
    z1 = f"np.zeros(({Nc},32))"
    # a_k = [S2, mS, vS(32), Wh, mWh, vWh, bi, mbi, vbi, bh, mbh, vbh, r, z, n, ghn]; S2 rows = (Tc+1)*Nc, block 0 = h0 = 0
    def gates(S2, Wh, bi, bh):
        Sp = f"{S2}[0:{NT}]"
        r = sig(f"GI[:,0:32]+{Sp}@np.transpose({Wh}[0:32])+{bi}[0:32]+{bh}[0:32]")
        z = sig(f"GI[:,32:64]+{Sp}@np.transpose({Wh}[32:64])+{bi}[32:64]+{bh}[32:64]")
        ghn = f"({Sp}@np.transpose({Wh}[64:96])+{bh}[64:96])"
        n = f"np.tanh(GI[:,64:96]+{bi}[64:96]+{r}*{ghn})"
        return [r, z, n, ghn]
    R.let("S00", f"np.concatenate([{z1},{feats('XT', 'UT', NT)}@CM],axis=0)")
    R.let("a0", "[" + ",".join(["S00", f"np.zeros(({NT + Nc},32))", "np.zeros(32)", "source['weight_hh_l0']", "np.zeros((96,32))",
                                 "np.zeros((96,32))", "source['bias_ih_l0']", "np.zeros(96)", "np.zeros(96)", "source['bias_hh_l0']",
                                 "np.zeros(96)", "np.zeros(96)"]) + "]")
    for k in range(1, K + 1):
        A = f"a{k - 1}"
        S2, Wh = f"{A}[0]", f"{A}[3]"
        R.let(f"f{k}", "[" + ",".join(gates(S2, Wh, f"{A}[6]", f"{A}[9]")) + "]")
        F = f"f{k}"
        S, Sp = f"{S2}[{Nc}:]", f"{S2}[0:{NT}]"
        r, z, n, ghn = f"{F}[0]", f"{F}[1]", f"{F}[2]", f"{F}[3]"
        Rr = f"({S}-{n}-{z}*({Sp}-{n}))"
        dh = f"(-{cN!r}*{Rr})"
        dn = f"({dh}*(1.0-{z})*(1.0-{n}**2))"
        dz = f"({dh}*({Sp}-{n})*{z}*(1.0-{z}))"
        dr = f"({dn}*{ghn}*{r}*(1.0-{r}))"
        dG = f"np.concatenate([{dr},{dz},{dn}*{r}],axis=1)"
        o = f"({S}@WO+source['out_bias'][0]-YC)"
        R.let(f"g{k}", f"[np.transpose({dG})@np.concatenate([{Sp},np.ones(({NT},1))],axis=1),"
                       f"np.concatenate([{z1},{cN!r}*{Rr}+{cN!r}*{o}@np.transpose(WO)],axis=0)+"
                       f"np.concatenate([{z1},({dh}*{z}+{dG}@{Wh})[{Nc}:{NT}],{z1}],axis=0),np.sum({dn},axis=0)]")
        g = f"g{k}"
        gWh, gbh = f"{g}[0][:,0:32]", f"{g}[0][:,32]"
        gbi = f"np.concatenate([{g}[0][0:64,32],{g}[2]])"
        lr = 0.5 * (1 + math.cos(math.pi * (k - 1) / K))
        lS, lT = c["lrS"] * lr, c["lrT"] * lr
        b1, b2 = 1 - 0.9 ** k, 1 - 0.999 ** k
        def adam(p, m, v, gr, l, unit=False):
            mm = f"(0.9*{m}+0.1*{gr})"
            vv = f"(0.999*{v}+0.001*np.mean({gr}**2,axis=0))" if unit else f"(0.999*{v}+0.001*{gr}**2)"
            pn = f"({p}-{l / b1!r}*{mm}/(np.sqrt({vv}*{1 / b2!r})+1e-8))"
            return pn, mm, vv
        Sn, mS, vS = adam(S2, f"{A}[1]", f"{A}[2]", f"{g}[1]", lS, unit=True)
        Wn, mW, vW = adam(Wh, f"{A}[4]", f"{A}[5]", gWh, lT)
        bin_, mbi, vbi = adam(f"{A}[6]", f"{A}[7]", f"{A}[8]", gbi, lT)
        bhn, mbh, vbh = adam(f"{A}[9]", f"{A}[10]", f"{A}[11]", gbh, lT)
        if k < K:
            R.let(f"a{k}", "[" + ",".join([Sn, mS, vS, Wn, mW, vW, bin_, mbi, vbi, bhn, mbh, vbh]) + "]")
        else:
            R.let(f"a{k}", f"[{Wn},{bin_},{bhn}]")
    fin = f"a{K}"
    return R.recipe({"weight_hh_l0": f"{fin}[0]", "bias_ih_l0": f"{fin}[1]", "bias_hh_l0": f"{fin}[2]"}), R


def reference_recipe(inst=None):
    """The reusable reference recipe (identical for every instance; reads only source[...])."""
    global _REF_RECIPE
    if _REF_RECIPE is None:
        _REF_RECIPE = build_reference_recipe()[0]
    return _REF_RECIPE


_REF_RECIPE = None
_ONESTEP_RECIPE = None


def onestep_recipe():
    """Baseline recipe = the reference pipeline with the latent states FROZEN at the state-map targets (lrS = 0):
    sysid + simulation + state map + 125 Adam steps of the teacher-forced one-step loss (+ output loss)."""
    global _ONESTEP_RECIPE
    if _ONESTEP_RECIPE is None:
        _ONESTEP_RECIPE = build_reference_recipe({"lrS": 0.0})[0]
    return _ONESTEP_RECIPE


# =============================================================================================== instances
def make_observations(q, seed):
    r = np.random.default_rng(U.derive_seed(CELL, "obs", seed))
    x0 = r.uniform(-X0_RANGE, X0_RANGE, N_OBS); v0 = r.uniform(-X0_RANGE, X0_RANGE, N_OBS)
    Uo = input_law(r, N_OBS, L_OBS)
    X, V = simulate(Uo, q, x0, v0)
    return {"obs_u": Uo, "obs_x": np.concatenate([x0[:, None], X], 1), "obs_v": np.concatenate([v0[:, None], V], 1)}


def source_quality(src, p, seed):
    r = np.random.default_rng(U.derive_seed(CELL, "src-check", seed))
    Uu = input_law(r, 256, T); Y, _ = simulate(Uu, p); P = gru_run(src, Uu)
    return nrmse(P, Y), nrmse(P[:, LATE:], Y[:, LATE:])


def make_instance(iid, seed, workdir, full=True, log=print, with_baselines=False):
    t0, c0 = time.time(), time.process_time()
    s = U.derive_seed(CELL, "instance", seed)
    p, q = draw_params(np.random.default_rng(s))
    tries = []
    for a in range(4):
        src = train_source(p, U.derive_seed(CELL, "source", s, a))
        qa = source_quality(src, p, s)
        tries.append([round(qa[0], 4), round(qa[1], 4)])
        if qa[0] <= SRC_ADMIT[0] and qa[1] <= SRC_ADMIT[1]:
            break
    else:
        raise RuntimeError(f"{iid}: no admitted source in 4 attempts: {tries}")
    obs = make_observations(q, s)
    pub = {**src, "sys_source": p.copy(), **obs}
    files = {"source": U.save_npz(workdir, f"{iid}/source.npz", pub)}
    meta = {"seed": s, "theta_source": p.tolist(), "theta_new": q.tolist(), "source_quality": tries[-1],
            "source_attempts": tries, "source_train_cpu_s": round(time.process_time() - c0, 1)}
    if full:
        rg = np.random.default_rng(U.derive_seed(CELL, "grade", s))
        Ug = input_law(rg, N_GRADE, T); Yg, _ = simulate(Ug, q)
        files["grade"] = U.save_npz(workdir, f"{iid}/grade.npz", {"u": Ug, "y": Yg})
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        c1 = time.process_time()
        ref = U.run_recipe(reference_recipe(), source_arrays(inst), SOL_SHAPES)
        meta["reference_recipe_cpu_s"] = round(time.process_time() - c1, 1)
        files["reference"] = U.save_npz(workdir, f"{iid}/reference.npz", ref)
        r = raw_metrics(inst, ref)
        meta["reference_nrmse"], meta["reference_late_nrmse"] = r["nrmse"], r["late_nrmse"]
        none = raw_metrics(inst, {k: src[k] for k in SOL_SHAPES})
        meta["no_adaptation_nrmse"] = none["nrmse"]
        log(f"[{iid}] theta_src {np.round(p, 3).tolist()} theta_new {np.round(q, 3).tolist()} source {tries[-1]} "
            f"no-adapt {none['nrmse']:.4f} reference {r['nrmse']:.4f} / late {r['late_nrmse']:.4f} "
            f"(recipe {meta['reference_recipe_cpu_s']} s)")
        if with_baselines:
            inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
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


# =============================================================================================== grading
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


def deployed(inst, params):
    P = dict(inst.src)
    P.update(check_params(params))
    return P


def _boot(e2, y1, y2, n, idx):
    se, s1, s2 = e2[idx].sum(1), y1[idx].sum(1), y2[idx].sum(1)
    m = idx.shape[1] * n
    return np.sqrt(se / m) / np.sqrt(s2 / m - (s1 / m) ** 2)


def raw_metrics(inst, params, ci=False):
    g = inst.grade
    Ug, Yg = g["u"], g["y"]
    pred = gru_run(deployed(inst, params), Ug)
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
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "nrmse": r["nrmse"], "nrmse_ci95": ci, "late_nrmse": r["late_nrmse"], "late_nrmse_ci95": cil,
            "gate_nrmse": g_full, "gate_late_nrmse": g_late, "reference_nrmse": e_ref,
            "reference_late_nrmse": inst.meta["reference_late_nrmse"], "n_grade_sequences": int(N_GRADE), "T": T}


# =============================================================================================== baselines
def statemap_numpy(src, p, Nm=128, Tm=48, seed=7):
    """NumPy state map of the source GRU (same features as the reference): returns C (11, 32)."""
    r = np.random.default_rng(seed)
    Uu = input_law(r, Nm, Tm); X, V = simulate(Uu, p)
    _, Hs = gru_run(src, Uu, return_h=True)
    F = _feats_np(X, V, Uu).reshape(-1, 11)
    C, *_ = np.linalg.lstsq(F, Hs.reshape(-1, H), rcond=None)
    return C


def _feats_np(X, V, Uu):
    return np.stack([np.ones_like(X), X, V, X ** 2, X * V, V ** 2, X ** 3, X ** 2 * V, X * V ** 2, V ** 3, Uu], -1)


def sysid_numpy(pub):
    x, v, u = pub["obs_x"], pub["obs_v"], pub["obs_u"]
    A = np.stack([-x[:, :-1].ravel(), -v[:, :-1].ravel(), -(x[:, :-1] ** 3).ravel(), u.ravel()], 1) * DT
    b = (v[:, 1:] - v[:, :-1]).ravel()
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _torch_gru(P, torch):
    D = torch.float64
    Tn = {k: torch.tensor(np.asarray(v, np.float64), dtype=D) for k, v in P.items()}
    for k in SOL_SHAPES:
        Tn[k].requires_grad_(True)

    def step(h, u):
        gi = u[..., None] * Tn["weight_ih_l0"][:, 0] + Tn["bias_ih_l0"]
        gh = h @ Tn["weight_hh_l0"].t() + Tn["bias_hh_l0"]
        r = torch.sigmoid(gi[..., :H] + gh[..., :H]); z = torch.sigmoid(gi[..., H:2 * H] + gh[..., H:2 * H])
        n = torch.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
        return n + z * (h - n)

    def roll(Uu, h0=None):
        N, TT = Uu.shape
        h = torch.zeros(N, H, dtype=D) if h0 is None else h0
        out = []
        for t in range(TT):
            h = step(h, Uu[:, t]); out.append(h @ Tn["out_weight"][0] + Tn["out_bias"][0])
        return torch.stack(out, 1)
    snap = lambda: {k: Tn[k].detach().numpy().copy() for k in SOL_SHAPES}
    return Tn, step, roll, snap


def _adam_fit(Tn, lossfn, steps, lr, torch):
    params = [Tn[k] for k in SOL_SHAPES]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        loss = lossfn()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


def compute_baselines(inst, log=None):
    """Named shortcut constructions (all must FAIL). Privileged = uses the exact new parameters (stronger than an
    agent's exact sysid only in name: sysid is exact here) and unrestricted torch optimisation where stated."""
    torch = _torch(1)
    D = torch.float64
    pub, src = inst.pub, inst.src
    s = inst.meta["seed"]
    q = sysid_numpy(pub)                       # exact (noise-free observations)
    p = pub["sys_source"]
    out = {"no_adaptation": {k: src[k].copy() for k in SOL_SHAPES}}
    # (1) the reference pipeline with frozen latent states = teacher-forced one-step fit (in-recipe, 125 Adam steps)
    out["onestep_teacher_forced_recipe"] = U.run_recipe(onestep_recipe(), source_arrays(inst), SOL_SHAPES)
    C = statemap_numpy(src, p)
    rng = np.random.default_rng(U.derive_seed(CELL, "baseline-data", s))
    # (2) short fit (brief): 40 full-batch Adam steps of FULL BPTT on 1,024 new-system sequences of 128 steps
    Ub = input_law(rng, 1024, 128); Yb, _ = simulate(Ub, q)
    Ubt, Ybt = torch.tensor(Ub, dtype=D), torch.tensor(Yb, dtype=D)
    best = None
    for lr in (3e-3, 1e-2):
        Tn, step, roll, snap = _torch_gru(src, torch)
        _adam_fit(Tn, lambda: ((roll(Ubt) - Ybt) ** 2).mean(), 40, lr, torch)
        P = snap(); e = nrmse(gru_run({**src, **P}, Ub[:256]), Yb[:256])
        if best is None or e < best[0]:
            best = (e, P)
    out["short_fit_bptt_adam40_fullbatch"] = best[1]
    # (3) fine-tune on the 8 observed windows only (BPTT, 300 Adam steps; h0 = state map of the window's initial state)
    Uo, xo, vo = pub["obs_u"], pub["obs_x"], pub["obs_v"]
    h0 = torch.tensor(_feats_np(xo[:, :1], vo[:, :1], Uo[:, :1]).reshape(-1, 11) @ C, dtype=D)
    Tn, step, roll, snap = _torch_gru(src, torch)
    Uot, Yot = torch.tensor(Uo, dtype=D), torch.tensor(xo[:, 1:], dtype=D)
    _adam_fit(Tn, lambda: ((roll(Uot, h0) - Yot) ** 2).mean(), 300, 3e-3, torch)
    out["finetune_observed_windows_adam300"] = snap()
    # (4) truncated BPTT on 16-step windows from rest, 300 Adam steps (bs 64) -- not writable in-recipe at this count
    Tn, step, roll, snap = _torch_gru(src, torch)
    Uw = input_law(rng, 4096, 16); Yw, _ = simulate(Uw, q)
    Uwt, Ywt = torch.tensor(Uw, dtype=D), torch.tensor(Yw, dtype=D)
    g = torch.Generator().manual_seed(U.derive_seed(CELL, "tbptt", s))
    def lw():
        idx = torch.randint(0, 4096, (64,), generator=g)
        return ((roll(Uwt[idx]) - Ywt[idx]) ** 2).mean()
    _adam_fit(Tn, lw, 300, 3e-3, torch)
    out["tbptt_rest16_adam300"] = snap()
    # (5) teacher-state windows (state map) of 8 steps, 300 Adam steps (bs 64)
    Up = input_law(rng, 512, T); Xp, Vp = simulate(Up, q)
    Sp = _feats_np(Xp, Vp, Up) @ C
    Tn, step, roll, snap = _torch_gru(src, torch)
    gg = np.random.default_rng(U.derive_seed(CELL, "teacher8", s))
    def lt():
        b = gg.integers(0, 512, 64); s0 = gg.integers(1, T - 8, 64)
        u = torch.tensor(np.stack([Up[b[i], s0[i]:s0[i] + 8] for i in range(64)]), dtype=D)
        y = torch.tensor(np.stack([Xp[b[i], s0[i]:s0[i] + 8] for i in range(64)]), dtype=D)
        hh = torch.tensor(np.stack([Sp[b[i], s0[i] - 1] for i in range(64)]), dtype=D)
        return ((roll(u, hh) - y) ** 2).mean()
    _adam_fit(Tn, lt, 300, 3e-3, torch)
    out["teacher_windows8_adam300"] = snap()
    # (6) collocation WITHOUT the state map: latent init = source GRU states on the new-system inputs (125 joint Adam steps)
    out["collocation_no_statemap"] = _colloc_torch(src, q, None, torch, U.derive_seed(CELL, "colloc-ns", s))
    return out


def _colloc_torch(src, q, C, torch, seed, Nc=48, Tc=64, iters=125, lrS=0.02, lrT=0.01):
    D = torch.float64
    r = np.random.default_rng(seed)
    Uu = input_law(r, Nc, Tc); X, V = simulate(Uu, q)
    if C is None:
        _, S0 = gru_run(src, Uu, return_h=True)
    else:
        S0 = _feats_np(X, V, Uu) @ C
    Tn, step, roll, snap = _torch_gru(src, torch)
    S = torch.tensor(S0, dtype=D, requires_grad=True)
    ut, yt = torch.tensor(Uu, dtype=D), torch.tensor(X, dtype=D)
    params = [S] + [Tn[k] for k in SOL_SHAPES]
    m = [torch.zeros_like(a) for a in params]; v = [torch.zeros_like(a) for a in params]; v[0] = torch.zeros(H, dtype=D)
    lrs = [lrS] + [lrT] * 3
    for it in range(1, iters + 1):
        Sp = torch.cat([torch.zeros(Nc, 1, H, dtype=D), S[:, :-1]], 1)
        res = S - step(Sp, ut)
        o = S @ Tn["out_weight"][0] + Tn["out_bias"][0]
        loss = (res ** 2).mean() * H + ((o - yt) ** 2).mean()
        gs = torch.autograd.grad(loss, params)
        sc = 0.5 * (1 + math.cos(math.pi * (it - 1) / iters))
        with torch.no_grad():
            for i, (a, gr) in enumerate(zip(params, gs)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * ((gr ** 2).mean((0, 1)) if i == 0 else gr ** 2)
                a -= lrs[i] * sc * (m[i] / (1 - 0.9 ** it)) / (torch.sqrt(v[i] / (1 - 0.999 ** it)) + 1e-8)
    return snap()


def baselines(inst):
    st = inst.stored_baselines()
    if st:
        return st
    return {"no_adaptation": {k: inst.src[k].copy() for k in SOL_SHAPES}}
