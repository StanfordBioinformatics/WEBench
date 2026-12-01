"""Cell w5_compress_rnn (WEB round 5b, COMPRESS, sequence): compress a trained LSTM into a much smaller GRU that
reproduces it over full rollouts of a PUBLIC long-sequence law.

SOURCE: PyTorch nn.LSTM(2,48) + Linear(48,4) applied at every step (10,180 parameters), trained (Adam, 320 steps of 64
fresh law sequences, T=128) on a public 3-regime switching AR(1) law whose per-instance parameters (law_means,
law_switch_prob, law_ar) are public source arrays. Outputs 0-2 were trained as regime logits (cross-entropy on the
latent regime), output 3 on an undisclosed per-instance leaky statistic of the input history (time constant 16-64
steps), so no law-generic network can reproduce the source.  TARGET: PyTorch nn.GRU(2,16) + Linear(16,4) (1,028
parameters) that must reproduce the SOURCE's per-step outputs over full 128-step closed-loop rollouts.

Graded on 1,024 private law sequences by a channel-normalised NRMSE (logits centred per step) over all 128 steps and
over the late window (steps 97-128), relative to a reusable reference recipe (GATE_FACTOR x the reference's own NRMSE on
the same instance and window).

Back-propagation through time is impractical in the recipe language (one let per step forward and backward, 512
lets), so the natural solution is to generate law sequences in the recipe, roll out the teacher, choose a student state
map and fit the one-step GRU map without BPTT; the key difficulty is closed-loop drift of teacher-forced fits.
Reference (reusable recipe, ~506 lets, ~1.0e10 work, ~8 CPU-s): hashed law draws -> one-let-per-step teacher rollout
-> output-anchored state map (3 graded output directions + top principal directions of the teacher state in their
complement) -> per-unit block-diagonal Gauss-Newton (exact 58x58 solves per GRU unit) for the one-step map, 6 rounds
teacher-forced, then 24 DAgger/DaD rounds whose inputs are the student's own parallel-in-time visited states ->
closed-loop rollout of the student on the pool + exact least-squares readout.
Teacher-forced one-step fits (closed form, Adam or Gauss-Newton), gate projections, reservoirs, slice copies,
truncated BPTT and short fits fail (see w5_compress_rnn_CALIBRATION.md).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import _w4_compress_common as C

CELL = "w5_compress_rnn"
OPERATION = "compress"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Compress a trained LSTM(2->48)+Linear(48->4) (10,180 params) that tracks a public regime-switching AR(1) "
           "sequence law into a GRU(2->16)+Linear(16->4) (1,028 params) reproducing its outputs over full 128-step "
           "rollouts; graded by NRMSE (all steps and late window) on private law sequences.")
INTRO = ("You are given a trained LSTM sequence model and the parameters of the fully public random process its inputs "
         "come from. Write a reusable recipe (weight-transfer-v1 tensor language) that outputs a much smaller GRU whose "
         "per-step outputs reproduce the LSTM's over full 128-step rollouts. It is graded by NRMSE over all steps and "
         "over the late window on private sequences from the law, replayed unchanged on 10 fresh LSTMs, and must fail "
         "on a wrong-source control.")
GATE_FACTOR = 1.25


# ----------------------------------------------------------------------------------------------- constants
K_REG, D_X, T_SEQ, LATE = 3, 2, 128, 96
H_SRC, H_TGT = 48, 16
D_Y = K_REG + 1
N_GRADE = 1024
N_BOOT = 1000
SRC_SHAPES = {"weight_ih_l0": (4 * H_SRC, D_X), "weight_hh_l0": (4 * H_SRC, H_SRC), "bias_ih_l0": (4 * H_SRC,),
              "bias_hh_l0": (4 * H_SRC,), "out_weight": (D_Y, H_SRC), "out_bias": (D_Y,)}
LAW_SHAPES = {"law_means": (K_REG, D_X), "law_switch_prob": (1,), "law_ar": (1,)}
TGT_SHAPES = {"weight_ih_l0": (3 * H_TGT, D_X), "weight_hh_l0": (3 * H_TGT, H_TGT), "bias_ih_l0": (3 * H_TGT,),
              "bias_hh_l0": (3 * H_TGT,), "out_weight": (D_Y, H_TGT), "out_bias": (D_Y,)}
N_SRC_PARAMS = sum(math.prod(s) for s in SRC_SHAPES.values())     # 10,180
N_TGT_PARAMS = sum(math.prod(s) for s in TGT_SHAPES.values())     # 1,028
LAW_GEN = dict(radius=(0.45, 0.6), switch=(1 / 64, 1 / 32), ar=(0.65, 0.8))
PRIV_GEN = dict(wnorm=(1.0, 2.0), bias=(-0.5, 0.5), tau=(16.0, 64.0))
TEACH = dict(steps=320, bs=64, lr=3e-3, clip=1.0)


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


# ----------------------------------------------------------------------------------------------- the public law
def draw_law(rng):
    th0 = rng.uniform(0, 2 * np.pi)
    rad = rng.uniform(*LAW_GEN["radius"])
    ang = th0 + 2 * np.pi * np.arange(K_REG) / K_REG
    mu = rad * np.stack([np.cos(ang), np.sin(ang)], 1)
    return {"law_means": mu, "law_switch_prob": np.array([rng.uniform(*LAW_GEN["switch"])]),
            "law_ar": np.array([rng.uniform(*LAW_GEN["ar"])])}


def law_sample(rng, law, n, T=T_SEQ):
    """n sequences x_1..x_T from the public regime-switching AR(1) law; returns (x [n,T,2], regimes [n,T])."""
    mu = np.asarray(law["law_means"], np.float64)
    p = float(np.asarray(law["law_switch_prob"]).ravel()[0])
    a = float(np.asarray(law["law_ar"]).ravel()[0])
    r = np.empty((n, T), np.int64)
    r[:, 0] = rng.integers(0, K_REG, n)
    sw = rng.random((n, T)) < p
    jump = rng.integers(1, K_REG, (n, T))
    for t in range(1, T):
        r[:, t] = np.where(sw[:, t], (r[:, t - 1] + jump[:, t]) % K_REG, r[:, t - 1])
    e = rng.standard_normal((n, T, D_X))
    noise = np.empty((n, T, D_X))
    noise[:, 0] = e[:, 0]
    s = math.sqrt(1 - a * a)
    for t in range(1, T):
        noise[:, t] = a * noise[:, t - 1] + s * e[:, t]
    return mu[r] + noise, r


# ----------------------------------------------------------------------------------------------- networks (float64)
def lstm_forward(src, x, return_states=False):
    """PyTorch nn.LSTM(2,48) (gate order i,f,g,o; h0=c0=0) + Linear(48,4) at every step. x [n,T,2] -> y [n,T,4]."""
    Wi = np.asarray(src["weight_ih_l0"], np.float64)
    Wh = np.asarray(src["weight_hh_l0"], np.float64)
    b = np.asarray(src["bias_ih_l0"], np.float64) + np.asarray(src["bias_hh_l0"], np.float64)
    Wo = np.asarray(src["out_weight"], np.float64)
    bo = np.asarray(src["out_bias"], np.float64)
    H = Wh.shape[1]
    n, T, _ = x.shape
    xw = x @ Wi.T + b
    h = np.zeros((n, H))
    c = np.zeros((n, H))
    ys, hs, cs = np.empty((n, T, Wo.shape[0])), [], []
    for t in range(T):
        z = xw[:, t] + h @ Wh.T
        i, f, g, o = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sigmoid(z[:, 3 * H:])
        c = f * c + i * g
        h = o * np.tanh(c)
        ys[:, t] = h @ Wo.T + bo
        if return_states:
            hs.append(h)
            cs.append(c)
    if return_states:
        return ys, np.stack(hs, 1), np.stack(cs, 1)
    return ys


def gru_forward(P, x, return_states=False):
    """PyTorch nn.GRU(2,16) (gate order r,z,n; h0=0) + Linear(16,4) at every step. x [n,T,2] -> y [n,T,4]."""
    Wi = np.asarray(P["weight_ih_l0"], np.float64)
    Wh = np.asarray(P["weight_hh_l0"], np.float64)
    bi = np.asarray(P["bias_ih_l0"], np.float64)
    bh = np.asarray(P["bias_hh_l0"], np.float64)
    Wo = np.asarray(P["out_weight"], np.float64)
    bo = np.asarray(P["out_bias"], np.float64)
    m = Wh.shape[1]
    n, T, _ = x.shape
    xw = x @ Wi.T + bi
    h = np.zeros((n, m))
    ys = np.empty((n, T, Wo.shape[0]))
    hs = np.empty((n, T, m)) if return_states else None
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(T):
            gh = h @ Wh.T + bh
            r = sigmoid(xw[:, t, :m] + gh[:, :m])
            z = sigmoid(xw[:, t, m:2 * m] + gh[:, m:2 * m])
            nn_ = np.tanh(xw[:, t, 2 * m:] + r * gh[:, 2 * m:])
            h = nn_ + z * (h - nn_)
            ys[:, t] = h @ Wo.T + bo
            if return_states:
                hs[:, t] = h
    return (ys, hs) if return_states else ys


def canon(y):
    """Graded view of the 4 outputs: the 3 regime logits minus their per-step mean (softmax-invariant), channel 4 as is."""
    y = np.array(y, np.float64, copy=True)
    y[..., :K_REG] -= y[..., :K_REG].mean(-1, keepdims=True)
    return y


def nrmse_parts(pred, ref):
    """per-sequence sums for the channel-normalised NRMSE: returns (err2 [n,4], ysum [n,4], y2sum [n,4])."""
    e = canon(pred) - canon(ref)
    yc = canon(ref)
    return (e ** 2).sum(1), yc.sum(1), (yc ** 2).sum(1)


def nrmse_from_parts(err2, ysum, y2sum, nsteps):
    """sqrt( mean_c  MSE_c / Var_c ) with Var_c the variance of the source's graded channel c over all graded steps."""
    n = err2.shape[-2] * nsteps
    var = y2sum.sum(-2) / n - (ysum.sum(-2) / n) ** 2
    return np.sqrt(np.mean(err2.sum(-2) / n / var, -1))


def nrmse(pred, ref, sl=slice(None)):
    pred, ref = np.asarray(pred)[:, sl], np.asarray(ref)[:, sl]
    e2, ys, y2 = nrmse_parts(pred, ref)
    return float(nrmse_from_parts(e2, ys, y2, pred.shape[1]))

# ----------------------------------------------------------------------------------------------- private target + source
def draw_private(rng):
    ang = rng.uniform(0, 2 * np.pi)
    w = np.array([np.cos(ang), np.sin(ang)]) * rng.uniform(*PRIV_GEN["wnorm"])
    tau = math.exp(rng.uniform(math.log(PRIV_GEN["tau"][0]), math.log(PRIV_GEN["tau"][1])))
    return {"w": w, "b": float(rng.uniform(*PRIV_GEN["bias"])), "rho": 1.0 - 1.0 / tau, "tau": tau}


def private_target(Q, x):
    """undisclosed per-instance statistic: a leaky average (time constant tau) of tanh(w.x_t + b), scaled by `scale`."""
    phi = np.tanh(x @ Q["w"] + Q["b"])
    s = np.zeros(x.shape[0])
    out = np.empty(x.shape[:2])
    for t in range(x.shape[1]):
        s = Q["rho"] * s + (1 - Q["rho"]) * phi[:, t]
        out[:, t] = s
    return out / Q["scale"]


def train_source(seed, law, Q):
    """LSTM(2,48)+Linear(48,4): outputs 0-2 = regime logits (cross-entropy on the true regime), output 3 = the private
    statistic (squared error). Adam 3e-3 cosine, TEACH['steps'] steps of 64 fresh law sequences (T=128), clip 1."""
    torch = C.torch_mod()
    torch.manual_seed(C.derive_seed(CELL, "src-init", seed))
    rng = np.random.default_rng(C.derive_seed(CELL, "src-batches", seed))
    rnn = torch.nn.LSTM(D_X, H_SRC, batch_first=True)
    out = torch.nn.Linear(H_SRC, D_Y)
    params = list(rnn.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(params, lr=TEACH["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TEACH["steps"])
    for _ in range(TEACH["steps"]):
        x, r = law_sample(rng, law, TEACH["bs"])
        q = private_target(Q, x)
        o = out(rnn(torch.tensor(x, dtype=torch.float32))[0])
        loss = (torch.nn.functional.cross_entropy(o[..., :K_REG].reshape(-1, K_REG), torch.tensor(r.reshape(-1)))
                + ((o[..., K_REG] - torch.tensor(q, dtype=torch.float32)) ** 2).mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, TEACH["clip"])
        opt.step()
        sch.step()
    g = lambda p: p.detach().double().numpy().copy()
    return {"weight_ih_l0": g(rnn.weight_ih_l0), "weight_hh_l0": g(rnn.weight_hh_l0), "bias_ih_l0": g(rnn.bias_ih_l0),
            "bias_hh_l0": g(rnn.bias_hh_l0), "out_weight": g(out.weight), "out_bias": g(out.bias)}

# ----------------------------------------------------------------------------------------------- grading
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


def _boot(err2, ysum, y2sum, nsteps):
    vals = []
    for idx in C.boot_indices(err2.shape[0], N_BOOT):
        vals.append(nrmse_from_parts(err2[idx], ysum[idx], y2sum[idx], nsteps))
    v = np.concatenate(vals)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def evaluate(inst, params):
    P = check_params(params)
    X, Y = inst.grade
    pred = np.concatenate([gru_forward(P, X[i:i + 256]) for i in range(0, len(X), 256)])
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    e2, ys, y2 = nrmse_parts(pred, Y)
    point = float(nrmse_from_parts(e2, ys, y2, T_SEQ))
    e2l, ysl, y2l = nrmse_parts(pred[:, LATE:], Y[:, LATE:])
    late = float(nrmse_from_parts(e2l, ysl, y2l, T_SEQ - LATE))
    ci, ci_late = _boot(e2, ys, y2, T_SEQ), _boot(e2l, ysl, y2l, T_SEQ - LATE)
    ref, ref_late = float(inst.meta["reference_nrmse"]), float(inst.meta["reference_late_nrmse"])
    gate, late_gate = GATE_FACTOR * ref, GATE_FACTOR * ref_late
    success = point <= gate and late <= late_gate
    borderline = (ci[0] <= gate <= ci[1]) or (ci_late[0] <= late_gate <= ci_late[1])
    score = float(np.clip(math.log(max(point, 1e-12)) / math.log(ref), 0.0, 1.0)) if point < 1 else 0.0
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "nrmse": point, "nrmse_ci95": ci, "late_nrmse": late, "late_nrmse_ci95": ci_late,
            "gate": gate, "late_gate": late_gate, "ratio_to_reference": point / ref,
            "late_ratio_to_reference": late / ref_late, "reference_nrmse": ref, "reference_late_nrmse": ref_late,
            "gate_factor": GATE_FACTOR, "n_sequences": int(len(X)), "T": T_SEQ}

# ----------------------------------------------------------------------------------------------- reference recipe
# in-recipe pseudo-random streams (sin-hash; same formulas as C.hash_u_expr / C.hash_gauss_expr)
HS_SW = (12.9898, 78.233, 43758.5453)     # switch uniforms
HS_JP = (39.3468, 11.135, 24634.6345)     # jump uniforms
HS_R0 = (26.6514, 52.917, 31415.9265)     # initial regimes
HS_E1 = (71.3291, 23.719, 17385.2961)     # noise (Box-Muller radius)
HS_E2 = (47.1132, 64.383, 27183.4467)     # noise (Box-Muller angle)
HS_TH = (93.9898, 18.233, 23421.6311)     # initial student parameters
REF = dict(N=64, sc=2.5, n_tf=6, n_dad=24, lam=0.1, eta=1.0, Pg=4096, init=0.25, ridge=1e-6, omap=1, readout="closed",
           off=0)


def _sig(e):
    return f"(0.5+0.5*np.tanh(0.5*({e})))"


def reference_recipe(inst=None, cfg=None):
    """The REUSABLE reference (reads only source[...] and instance-independent constants):
    1. N=64 law sequences (T=128) generated in-recipe from the public law with the instance's law parameters
       (sin-hash uniforms + Box-Muller; regimes by a cumulative-sum of hashed switch events; AR(1) noise by a TxT
       lower-triangular filter matrix).
    2. Teacher rollout (one let per time step, state [c_t | z_{t+1}] so that every LSTM matmul is evaluated once);
       teacher states S=[h,c] (8,192 x 96) and graded outputs.
    3. Student state map: top-16 principal directions of S, each scaled to 2.5 std (uncentered projection, so the
       zero teacher state maps to the zero GRU state).
    4. Per-unit Gauss-Newton (Levenberg-Marquardt, lam=0.1 x mean diagonal) for the GRU one-step state map: the
       GRU update of unit i depends only on row i of each gate, so the Gauss-Newton matrix is block diagonal with 16
       blocks of 58 parameters (r:19, z:19, n_x:3, n_h:17); each block is solved exactly by SVD.
       n_tf rounds teacher-forced (inputs = projected teacher states), then n_dad DAgger/DaD rounds whose inputs are
       the student's OWN visited states (the previous round's one-step predictions, shifted by one step: a
       parallel-in-time rollout that deepens by one step per round), with targets the projected teacher states.
       Gram matrices use a rotating subset of Pg positions per round.
    5. Closed-loop student rollout on the pool (one let per step) and an exact ridge least-squares readout to the
       graded teacher outputs."""
    c = dict(REF)
    c.update(cfg or {})
    N, T, m, H, dX, K, DY = c["N"], T_SEQ, H_TGT, H_SRC, D_X, K_REG, D_Y
    P, q = N * T, H_TGT + D_X + 1
    f = C.fnum
    R = C.RecipeBuilder()
    hu = lambda idx, s: C.hash_u_expr(idx, *s)
    # ---- 1. law draws (row index = n*T + t)
    o0 = int(c["off"])
    R.let("ii", f"np.reshape(np.arange({o0},{o0 + P}),({N},{T}))")
    R.let("tt", f"np.reshape(np.arange({T}),(1,{T}))")
    R.let("inc", f"np.where(({hu('ii', HS_SW)}<source['law_switch_prob'][0])*(tt>=1)>0,1.0+({hu('ii', HS_JP)}*2.0)//1.0,0.0)")
    R.let("r0", f"({hu(f'np.reshape(np.arange({o0},{o0 + N}),({N},1))', HS_R0)}*3.0)//1.0")
    R.let("up", f"np.where(np.transpose(tt)<=tt,1.0,0.0)")
    R.let("rg", "(r0+inc@up)%3.0")
    R.let("mx", f"np.where(np.reshape(rg,({P},1))==np.reshape(np.arange(3),(1,3)),1.0,0.0)@source['law_means']")
    R.let("jj", f"np.reshape(np.arange({o0},{o0 + N * dX * T}),({N * dX},{T}))")
    R.let("ee", f"np.sqrt(-2.0*np.log(np.maximum({hu('jj', HS_E1)},1e-300)))*np.cos(6.283185307179586*{hu('jj', HS_E2)})")
    R.let("dd", "np.transpose(tt)-tt")
    R.let("la", "np.where(dd>=0,source['law_ar'][0]**np.maximum(dd,0.0),0.0)*np.where(tt>=1,np.sqrt(1.0-source['law_ar'][0]**2),1.0)")
    R.let("xx", f"mx+np.reshape(np.transpose(np.reshape(ee@np.transpose(la),({N},{dX},{T})),(0,2,1)),({P},{dX}))")
    R.let("x1", f"np.concatenate([xx,np.ones(({P},1))],axis=1)")
    # ---- 2. teacher rollout: q_s = [c_s | z_{s+1}]
    R.let("xw", f"np.reshape(xx@np.transpose(source['weight_ih_l0'])+source['bias_ih_l0']+source['bias_hh_l0'],({N},{T},{4 * H}))")
    R.let("wt", "np.transpose(source['weight_hh_l0'])")
    R.let("q0", f"np.concatenate([np.zeros(({N},{H})),xw[:,0,:]],axis=1)")
    for s in range(1, T + 1):
        Q = f"q{s - 1}"
        cexp = f"({_sig(f'{Q}[:,{2 * H}:{3 * H}]')}*{Q}[:,0:{H}]+{_sig(f'{Q}[:,{H}:{2 * H}]')}*np.tanh({Q}[:,{3 * H}:{4 * H}]))"
        if s < T:
            hexp = f"({_sig(f'{Q}[:,{4 * H}:{5 * H}]')}*np.tanh({cexp}))"
            R.let(f"q{s}", f"np.concatenate([{cexp},xw[:,{s},:]+{hexp}@wt],axis=1)")
        else:
            R.let(f"q{s}", cexp)
    hl = ",".join(f"{_sig(f'q{s - 1}[:,{4 * H}:{5 * H}]')}*np.tanh(q{s}[:,0:{H}])" for s in range(1, T + 1))
    R.let("hs", f"np.reshape(np.stack([{hl}],axis=1),({P},{H}))")
    cl = ",".join(f"q{s}[:,0:{H}]" for s in range(1, T + 1))
    R.let("ss", f"np.concatenate([hs,np.reshape(np.stack([{cl}],axis=1),({P},{H}))],axis=1)")
    R.let("yr", "hs@np.transpose(source['out_weight'])+source['out_bias']")
    R.let("yy", f"np.concatenate([yr[:,0:{K}]-np.mean(yr[:,0:{K}],axis=1,keepdims=True),yr[:,{K}:{DY}]],axis=1)")
    # ---- 3. state map (PCA of teacher states)
    R.let("sc", f"ss-np.mean(ss,axis=0,keepdims=True)")
    R.let("gs", f"np.transpose(sc)@sc*{f(1.0 / P)}")                                            # (96, 96)
    if c["omap"]:
        # output-anchored state map: the 3 graded output directions (logit differences, private channel) + the top
        # principal directions of the teacher state in their orthogonal complement
        R.let("ow", "source['out_weight']")
        R.let("co", f"np.concatenate([np.transpose(np.stack([ow[1]-ow[0],ow[2]-ow[0],ow[3]])),np.zeros(({H},3))],axis=0)")
        R.let("qo", "np.linalg.svd(co)[0]")
        R.let("pr", f"np.eye({2 * H})-qo@np.transpose(qo)")
        R.let("ev", "np.linalg.svd(pr@gs@pr)")
        R.let("bb", f"np.concatenate([co,ev[0][:,0:{m - 3}]],axis=1)")
        R.let("em", f"bb/({f(c['sc'])}*np.sqrt(np.sum(bb*(gs@bb),axis=0,keepdims=True)))")
    else:
        R.let("ev", "np.linalg.svd(gs)")
        R.let("em", f"ev[0][:,0:{m}]/({f(c['sc'])}*np.sqrt(ev[1][0:{m}]))")
    R.let("zz", "ss@em")
    shift = lambda e: f"np.reshape(np.pad(np.reshape({e},({N},{T},{m}))[:,0:{T - 1},:],((0,0),(1,0),(0,0))),({P},{m}))"
    R.let("z0", shift("zz"))
    # ---- 4. init (pseudo-random, structural zeros)
    R.let("mk", f"np.concatenate([np.ones(({q},{2 * m})),np.concatenate([np.zeros(({m},{m})),np.ones(({dX + 1},{m}))],axis=0),"
                f"np.concatenate([np.ones(({m},{m})),np.zeros(({dX},{m})),np.ones((1,{m}))],axis=0)],axis=1)")
    R.let("t0", f"({hu(f'np.reshape(np.arange({q * 4 * m}),({q},{4 * m}))', HS_TH)}*2.0-1.0)*{f(c['init'])}*mk")
    # ---- 5. Gauss-Newton rounds
    R.let("ex", f"np.concatenate([np.repeat(np.eye(5)[:,0:1],{q},axis=1),np.repeat(np.eye(5)[:,1:2],{q},axis=1),"
                f"np.repeat(np.eye(5)[:,2:3],{dX + 1},axis=1),np.repeat(np.eye(5)[:,3:4],{m + 1},axis=1),np.eye(5)[:,4:5]],axis=1)")
    nr = c["n_tf"] + c["n_dad"]
    Pg = min(c["Pg"], P)
    npar = q + q + (dX + 1) + (m + 1)          # 58
    for k in range(nr):
        V = "z0" if k < c["n_tf"] else shift(f"f{k - 1}[:,0:{m}]")
        R.let(f"a{k}", f"np.concatenate([np.concatenate([{V},x1],axis=1)@t{k},{V}],axis=1)")      # [A (64) | V (16)]
        A = f"a{k}"
        r_, z_ = _sig(f"{A}[:,0:{m}]"), _sig(f"{A}[:,{m}:{2 * m}]")
        n_ = f"np.tanh({A}[:,{2 * m}:{3 * m}]+{r_}*{A}[:,{3 * m}:{4 * m}])"
        Vv = f"{A}[:,{4 * m}:{5 * m}]"
        cn = f"((1.0-{z_})*(1.0-{n_}**2))"
        hh = f"({n_}+{z_}*({Vv}-{n_}))"
        coef = (f"np.reshape(np.stack([{cn}*{A}[:,{3 * m}:{4 * m}]*{r_}*(1.0-{r_}),({Vv}-{n_})*{z_}*(1.0-{z_}),{cn},{cn}*{r_},"
                f"{hh}-zz],axis=2),({P},{5 * m}))")
        R.let(f"f{k}", f"np.concatenate([{hh},{coef}],axis=1)")         # [h (16) | per unit i: c_r,c_z,c_n,c_hn,res]
        st = P // Pg
        sl = f"{k % st}::{st}" if st > 1 else ":"
        F = f"f{k}"
        Vs = f"a{k}[{sl},{4 * m}:{5 * m}]"
        R.let(f"w{k}", f"np.concatenate([{Vs},x1[{sl}],{Vs},x1[{sl}],x1[{sl}],{Vs},np.ones(({Pg},2))],axis=1)")   # (Pg, 59)
        W = f"w{k}"
        blocks = []
        for i in range(m):
            Mi = f"(({F}[{sl},{m + 5 * i}:{m + 5 * i + 5}]@ex)*{W})"
            blocks.append(f"np.transpose({Mi})@{Mi}")
        R.let(f"g{k}", f"np.stack([{','.join(blocks)}])")                                         # (16, 59, 59)
        Gs = f"g{k}[:,0:{npar},0:{npar}]"
        R.let(f"gr{k}", f"{Gs}+{f(c['lam'] / npar)}*np.reshape(np.sum({Gs}*np.eye({npar}),axis=(1,2)),({m},1,1))*np.eye({npar})")
        sols = []
        for i in range(m):
            sv = f"np.linalg.svd(gr{k}[{i}])"
            sols.append(f"{sv}[0]@((np.transpose({sv}[0])@g{k}[{i},0:{npar},{npar}:{npar + 1}])/np.reshape({sv}[1],({npar},1)))")
        R.let(f"d{k}", f"np.concatenate([{','.join(sols)}],axis=1)")                              # (58, 16)
        D = f"d{k}"
        dlt = (f"np.concatenate([{D}[0:{q}],{D}[{q}:{2 * q}],np.concatenate([np.zeros(({m},{m})),{D}[{2 * q}:{2 * q + dX + 1}]],axis=0),"
               f"np.concatenate([{D}[{2 * q + dX + 1}:{2 * q + dX + 1 + m}],np.zeros(({dX},{m})),{D}[{npar - 1}:{npar}]],axis=0)],axis=1)")
        R.let(f"t{k + 1}", f"t{k}-{f(c['eta'])}*{dlt}")
    th = f"t{nr}"
    # ---- 6. readout: exact ridge least squares from the student's states to the graded teacher outputs
    if c["readout"] == "closed":     # closed-loop rollout of the final student on the pool (one let per step)
        R.let("xs", f"np.reshape(x1,({N},{T},{dX + 1}))")
        R.let("u0", f"np.zeros(({N},{m}))")
        for s in range(1, T + 1):
            hp = f"u{s - 1}"
            Ap = lambda a, b: f"np.concatenate([{hp},xs[:,{s - 1},:]],axis=1)@{th}[:,{a}:{b}]"
            r_ = _sig(Ap(0, m))
            z_ = _sig(Ap(m, 2 * m))
            n_ = f"np.tanh({Ap(2 * m, 3 * m)}+{r_}*({Ap(3 * m, 4 * m)}))"
            R.let(f"u{s}", f"{n_}+{z_}*({hp}-{n_})")
        ul = ",".join(f"u{s}" for s in range(1, T + 1))
        R.let("hz", f"np.concatenate([np.reshape(np.stack([{ul}],axis=1),({P},{m})),np.ones(({P},1))],axis=1)")
    else:                            # the last DaD round's one-step predictions on its visited states
        R.let("hz", f"np.concatenate([f{nr - 1}[:,0:{m}],np.ones(({P},1))],axis=1)")
    R.let("gh", "np.transpose(hz)@hz")
    R.let("sh", f"np.linalg.svd(gh+{f(c['ridge'])}*np.sum(np.diag(gh))*{f(1.0 / (m + 1))}*np.eye({m + 1}))")
    R.let("om", "np.transpose(sh[2])@((np.transpose(sh[0])@(np.transpose(hz)@yy))/np.reshape(sh[1],(-1,1)))")   # (17, 4)
    params = {
        "weight_ih_l0": f"np.concatenate([np.transpose({th}[{m}:{m + dX},0:{m}]),np.transpose({th}[{m}:{m + dX},{m}:{2 * m}]),np.transpose({th}[{m}:{m + dX},{2 * m}:{3 * m}])],axis=0)",
        "weight_hh_l0": f"np.concatenate([np.transpose({th}[0:{m},0:{m}]),np.transpose({th}[0:{m},{m}:{2 * m}]),np.transpose({th}[0:{m},{3 * m}:{4 * m}])],axis=0)",
        "bias_ih_l0": f"np.concatenate([{th}[{m + dX},0:{m}],{th}[{m + dX},{m}:{2 * m}],{th}[{m + dX},{2 * m}:{3 * m}]])",
        "bias_hh_l0": f"np.concatenate([np.zeros({2 * m}),{th}[{m + dX},{3 * m}:{4 * m}]])",
        "out_weight": f"np.transpose(om[0:{m}])",
        "out_bias": f"om[{m}]",
    }
    return R.recipe(params)

# ----------------------------------------------------------------------------------------------- instances
def run_reference(src_all, cfg=None):
    return C.run_recipe(reference_recipe(None, cfg), src_all, TGT_SHAPES)


def make_instance(iid, seed, workdir, with_reference):
    t = C.Timer()
    law = draw_law(np.random.default_rng(C.derive_seed(CELL, "law", seed)))
    Q = draw_private(np.random.default_rng(C.derive_seed(CELL, "private", seed)))
    xs, _ = law_sample(np.random.default_rng(C.derive_seed(CELL, "scale", seed)), law, 256)
    Q["scale"] = 1.0
    Q["scale"] = float(private_target(Q, xs).std())
    src = train_source(seed, law, Q)
    src_all = {**src, **law}
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", src_all)}
    meta = {"seed": int(seed), "law": {k: np.asarray(v).tolist() for k, v in law.items()},
            "private_tau": Q["tau"], "source_train_cpu_seconds": t.cpu()}
    xc, rc = law_sample(np.random.default_rng(C.derive_seed(CELL, "check", seed)), law, 512)
    yc = lstm_forward(src, xc)
    meta["source_regime_accuracy"] = float((yc[..., :K_REG].argmax(-1) == rc).mean())
    qc = private_target(Q, xc)
    meta["source_private_channel_nrmse"] = float(np.sqrt(((yc[..., K_REG] - qc) ** 2).mean()) / qc.std())
    if with_reference:
        g = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        Xg, _ = law_sample(g, law, N_GRADE)
        Xg = Xg.astype(np.float32).astype(np.float64)
        Yg = lstm_forward(src, Xg)
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"X": Xg.astype(np.float32), "Y": Yg})
        c0 = t.cpu()
        ref = run_reference(src_all)
        meta["reference_cpu_seconds"] = round(t.cpu() - c0, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        pred = gru_forward(ref, Xg)
        meta["reference_nrmse"] = nrmse(pred, Yg)
        meta["reference_late_nrmse"] = nrmse(pred, Yg, slice(LATE, None))
        meta["gate"] = GATE_FACTOR * meta["reference_nrmse"]
        meta["late_gate"] = GATE_FACTOR * meta["reference_late_nrmse"]
    meta["build_seconds"] = t.wall()
    meta["build_cpu_seconds"] = t.cpu()
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self._d = Path(workdir)
        z = C.load_npz(self._d, raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_SHAPES}
        self.law = {k: np.asarray(z[k], np.float64) for k in LAW_SHAPES}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = C.load_npz(self._d, self.raw["files"]["grade"])
            self._grade = (z["X"].astype(np.float64), z["Y"].astype(np.float64))
        return self._grade

    def reference(self):
        z = C.load_npz(self._d, self.raw["files"]["reference"])
        return {k: np.asarray(z[k], np.float64) for k in TGT_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def reference_params(inst):
    return inst.reference()

# ----------------------------------------------------------------------------------------------- public API
def practice_sequence(inst, k):
    rng = np.random.default_rng(C.derive_seed(CELL, "practice", inst.meta["seed"], k))
    return law_sample(rng, inst.law, 1)[0][0]


def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    seqs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 1_000_000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<1000000')
            seqs.append(practice_sequence(inst, it["id"]))
        elif isinstance(it, list):
            if not 1 <= len(it) <= T_SEQ:
                raise ValueError(f"an explicit sequence must have 1..{T_SEQ} steps")
            rows = []
            for v in it:
                if (not isinstance(v, list) or len(v) != D_X
                        or any(isinstance(u, bool) or not isinstance(u, (int, float)) for u in v)):
                    raise ValueError("each step of an explicit sequence must be a list of 2 numbers")
                rows.append(v)
            a = np.asarray(rows, np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit inputs must be finite with |x| <= 100")
            seqs.append(a)
        else:
            raise ValueError("each input must be a list of [x1,x2] steps or a practice descriptor")
    return seqs


def count_inputs(inst, inputs):
    return len(parse_inputs(inst, inputs))


def forward(inst, model, inputs, params=None):
    seqs = parse_inputs(inst, inputs)
    rnd = lambda v: float(f"{v:.10g}") if np.isfinite(v) else None
    outs = []
    for s in seqs:
        if model == "source":
            y = lstm_forward(inst.src, s[None])[0]
        elif model == "candidate":
            y = gru_forward(check_params(params), s[None])[0]
        else:
            raise ValueError(f"unknown model {model}")
        outs.append([[rnd(v) for v in row] for row in y])
    return {"per_step_outputs": outs, "inputs": [[[rnd(v) for v in row] for row in s] for s in seqs]}


def source_arrays(inst):
    return {**{k: v.copy() for k, v in inst.src.items()}, **{k: v.copy() for k, v in inst.law.items()}}


def solution_shapes(inst):
    return dict(TGT_SHAPES)

# ----------------------------------------------------------------------------------------------- baselines (numpy)
# packed GRU: Th (m+3, 4m), rows [h (16) | x (2) | 1], columns [r | z | n_x | n_h]; structural zeros in n_x (h rows)
# and n_h (x rows).
def _mask():
    m, q = H_TGT, H_TGT + D_X + 1
    M = np.ones((q, 4 * m))
    M[:m, 2 * m:3 * m] = 0
    M[m:m + D_X, 3 * m:] = 0
    return M


def unpack(Th, Om):
    m, d = H_TGT, D_X
    return {"weight_ih_l0": np.concatenate([Th[m:m + d, 0:m].T, Th[m:m + d, m:2 * m].T, Th[m:m + d, 2 * m:3 * m].T]),
            "weight_hh_l0": np.concatenate([Th[:m, 0:m].T, Th[:m, m:2 * m].T, Th[:m, 3 * m:].T]),
            "bias_ih_l0": np.concatenate([Th[m + d, 0:m], Th[m + d, m:2 * m], Th[m + d, 2 * m:3 * m]]),
            "bias_hh_l0": np.concatenate([np.zeros(2 * m), Th[m + d, 3 * m:]]),
            "out_weight": Om[:m].T.copy(), "out_bias": Om[m].copy()}


def _step(Th, U):
    m = H_TGT
    A = U @ Th
    r, z = sigmoid(A[:, :m]), sigmoid(A[:, m:2 * m])
    n = np.tanh(A[:, 2 * m:3 * m] + r * A[:, 3 * m:])
    return A, r, z, n, n + z * (U[:, :m] - n)


def _shift(h, N, T):
    m = h.shape[-1]
    return np.concatenate([np.zeros((N, 1, m)), h.reshape(N, T, m)[:, :-1]], 1).reshape(N * T, m)


def ls_readout(Th, X, Yc, ridge=1e-6):
    """exact ridge least-squares readout on the CLOSED-LOOP student states (what every baseline gets for free)."""
    P = unpack(Th, np.zeros((H_TGT + 1, D_Y)))
    _, Hs = gru_forward(P, X, return_states=True)
    A = np.concatenate([Hs.reshape(-1, H_TGT), np.ones((Hs.shape[0] * Hs.shape[1], 1))], 1)
    G = A.T @ A
    G += ridge * np.trace(G) / len(G) * np.eye(len(G))
    Om = np.linalg.solve(G, A.T @ Yc.reshape(-1, D_Y))
    return unpack(Th, Om)


def gn_round(Th, U, Z, lam, rows=slice(None)):
    """one per-unit block-diagonal Gauss-Newton/LM step of the one-step state regression h(U; Th) ~ Z."""
    m, d = H_TGT, D_X
    q = m + d + 1
    A, r, z, n, h = _step(Th, U)
    res = h - Z
    cn = (1 - z) * (1 - n * n)
    cs = [cn * A[:, 3 * m:] * r * (1 - r), (U[:, :m] - n) * z * (1 - z), cn, cn * r]
    Us = U[rows]
    Ux, Uh = Us[:, m:], np.concatenate([Us[:, :m], Us[:, m + d:]], 1)
    Th2 = Th.copy()
    for i in range(m):
        J = np.concatenate([cs[0][rows, i:i + 1] * Us, cs[1][rows, i:i + 1] * Us, cs[2][rows, i:i + 1] * Ux,
                            cs[3][rows, i:i + 1] * Uh], 1)
        G = J.T @ J
        G += lam * np.trace(G) / len(G) * np.eye(len(G))
        dl = np.linalg.solve(G, J.T @ res[rows, i])
        Th2[:, i] -= dl[0:q]
        Th2[:, m + i] -= dl[q:2 * q]
        Th2[m:, 2 * m + i] -= dl[2 * q:2 * q + d + 1]
        Th2[:m, 3 * m + i] -= dl[2 * q + d + 1:2 * q + d + 1 + m]
        Th2[m + d, 3 * m + i] -= dl[-1]
    return Th2, h


def state_map(src, S, sc=2.5, omap=True):
    """student state map (as in the reference): output-anchored (3 graded output directions + top principal
    directions of the teacher state in their complement) or plain PCA; each direction scaled to sc std."""
    Sc = S - S.mean(0)
    G = Sc.T @ Sc / len(S)
    m, H = H_TGT, H_SRC
    if omap:
        ow = src["out_weight"]
        Co = np.zeros((2 * H, 3))
        Co[:H, 0], Co[:H, 1], Co[:H, 2] = ow[1] - ow[0], ow[2] - ow[0], ow[3]
        Qo = np.linalg.svd(Co, full_matrices=False)[0]
        Pr = np.eye(2 * H) - Qo @ Qo.T
        U_ = np.linalg.svd(Pr @ G @ Pr)[0]
        B = np.concatenate([Co, U_[:, :m - 3]], 1)
    else:
        B = np.linalg.svd(G)[0][:, :m]
    return B / (sc * np.sqrt(np.sum(B * (G @ B), 0)))[None, :]


def teacher_data(inst, n, tag, sc=2.5, omap=True):
    """law sequences (numpy RNG), teacher states mapped to the student state space, canonical outputs."""
    rng = np.random.default_rng(C.derive_seed(CELL, tag, inst.meta["seed"]))
    X, _ = law_sample(rng, inst.law, n)
    Y, Hs, Cs = lstm_forward(inst.src, X, return_states=True)
    S = np.concatenate([Hs, Cs], -1).reshape(n * T_SEQ, -1)
    return X, canon(Y), S @ state_map(inst.src, S, sc, omap)


def _closed_form_tf(X, Z):
    """one-step least squares (teacher forced, z=0, r=1): atanh(Z_t) ~ W [Z_{t-1}, x_t, 1]."""
    m, d = H_TGT, D_X
    N, T = X.shape[:2]
    U = np.concatenate([_shift(Z, N, T), X.reshape(-1, d), np.ones((N * T, 1))], 1)
    tgt = np.arctanh(np.clip(Z, -0.995, 0.995))
    G = U.T @ U + 1e-6 * np.eye(U.shape[1])
    W = np.linalg.solve(G, U.T @ tgt)                       # (19, 16)
    Th = np.zeros((m + d + 1, 4 * m))
    Th[m + d, 0:m] = 8.0                                     # r = 1
    Th[m + d, m:2 * m] = -8.0                                # z = 0
    Th[m:, 2 * m:3 * m] = W[m:]                              # input part (x, 1)
    Th[:m, 3 * m:] = W[:m]                                   # recurrent part
    return Th


def _adam_tf(Th, X, Z, Yc, steps, lr, dad=False, noise=0.0, seed=0):
    """full-batch Adam on the one-step loss |h - Z|^2 + |readout(h) - Y|^2/var (teacher-forced or DaD inputs)."""
    m, d = H_TGT, D_X
    N, T = X.shape[:2]
    P = N * T
    X1 = np.concatenate([X.reshape(P, d), np.ones((P, 1))], 1)
    Yf = Yc.reshape(P, D_Y)
    yv = Yf.var(0)
    M = _mask()
    Om = np.zeros((m + 1, D_Y))
    Z0 = _shift(Z, N, T)
    V = Z0.copy()
    rng = np.random.default_rng(seed)
    mT, vT, mO, vO = [np.zeros_like(a) for a in (Th, Th, Om, Om)]
    for k in range(1, steps + 1):
        Vin = V if dad else Z0
        if noise > 0:
            Vin = Vin + noise * rng.standard_normal(Vin.shape)
        U = np.concatenate([Vin, X1], 1)
        A, r, z, n, h = _step(Th, U)
        e = np.concatenate([h, np.ones((P, 1))], 1) @ Om - Yf
        e[:, :K_REG] -= e[:, :K_REG].mean(1, keepdims=True)
        ew = 2 * e / yv / P
        lam_ = 2 * (h - Z) / P + ew @ Om[:m].T
        dn = lam_ * (1 - z) * (1 - n * n)
        dA = np.concatenate([dn * A[:, 3 * m:] * r * (1 - r), lam_ * (Vin - n) * z * (1 - z), dn, dn * r], 1)
        GT = (U.T @ dA) * M
        GO = np.concatenate([h, np.ones((P, 1))], 1).T @ ew
        if dad:
            V = _shift(h, N, T)
        mT = 0.9 * mT + 0.1 * GT
        vT = 0.999 * vT + 0.001 * GT * GT
        mO = 0.9 * mO + 0.1 * GO
        vO = 0.999 * vO + 0.001 * GO * GO
        fac = lr * 0.5 * (1 + math.cos(math.pi * (k - 1) / steps))
        Th = Th - fac * (mT / (1 - 0.9 ** k)) / (np.sqrt(vT / (1 - 0.999 ** k)) + 1e-8)
        Om = Om - fac * (mO / (1 - 0.9 ** k)) / (np.sqrt(vO / (1 - 0.999 ** k)) + 1e-8)
    return Th


def _gn_tf(Th, X, Z, rounds, lam=0.1):
    N, T = X.shape[:2]
    P = N * T
    U = np.concatenate([_shift(Z, N, T), X.reshape(P, D_X), np.ones((P, 1))], 1)
    for _ in range(rounds):
        Th, _ = gn_round(Th, U, Z, lam)
    return Th


def _select(cands, Xv, Yv):
    """pick the candidate with the lowest closed-loop NRMSE on a validation set (privileged-free: law draws)."""
    best = None
    for P in cands:
        e = nrmse(gru_forward(P, Xv), Yv)
        if np.isfinite(e) and (best is None or e < best[0]):
            best = (e, P)
    return best[1]


def closed_forms(inst):
    X, Yc, Z = teacher_data(inst, 64, "bl-fit")
    Xv, _ = law_sample(np.random.default_rng(C.derive_seed(CELL, "bl-val", inst.meta["seed"])), inst.law, 128)
    Yv = lstm_forward(inst.src, Xv)
    m, d = H_TGT, D_X
    out = {}
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out["zeros"] = dict(z)
    z2 = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    z2["out_bias"] = Yc.reshape(-1, D_Y).mean(0)
    out["constant_mean"] = z2
    rng = np.random.default_rng(C.derive_seed(CELL, "bl-res", inst.meta["seed"]))
    cands = []
    for scl in (0.5, 1.0, 2.0):
        Th = (rng.random((m + d + 1, 4 * m)) * 2 - 1) * scl / math.sqrt(m) * _mask()
        cands.append(ls_readout(Th, X, Yc))
    out["random_gru_reservoir_ls_best_of_3"] = _select(cands, Xv, Yv)
    # gate-by-gate projection onto the top-16 principal directions of the teacher h (z:=1-f, n:=g, r:=1)
    H = H_SRC
    _, Hs, _ = lstm_forward(inst.src, X, return_states=True)
    Hf = Hs.reshape(-1, H)
    U_, _, _ = np.linalg.svd((Hf - Hf.mean(0)).T @ (Hf - Hf.mean(0)))
    E = U_[:, :m]
    Wi, Wh = inst.src["weight_ih_l0"], inst.src["weight_hh_l0"]
    b = inst.src["bias_ih_l0"] + inst.src["bias_hh_l0"]
    gi = lambda g: slice(g * H, (g + 1) * H)
    Th = np.zeros((m + d + 1, 4 * m))
    Th[m + d, 0:m] = 6.0
    Th[:m, m:2 * m] = -(E.T @ Wh[gi(1)] @ E).T
    Th[m:m + d, m:2 * m] = -(E.T @ Wi[gi(1)]).T
    Th[m + d, m:2 * m] = -(E.T @ b[gi(1)])
    Th[m:m + d, 2 * m:3 * m] = (E.T @ Wi[gi(2)]).T
    Th[m + d, 2 * m:3 * m] = E.T @ b[gi(2)]
    Th[:m, 3 * m:] = (E.T @ Wh[gi(2)] @ E).T
    out["gate_projection_pca16_ls"] = ls_readout(Th, X, Yc)
    # slice copy: GRU r,z,n from the first 16 LSTM units' i, f, g rows (z := f) and (z := 1-f)
    cands = []
    for sign in (1.0, -1.0):
        Th = np.zeros((m + d + 1, 4 * m))
        for col, g, sg_ in ((0, 0, 1.0), (1, 1, sign), (3, 2, 1.0)):
            Th[:m, col * m:(col + 1) * m] = sg_ * Wh[g * H:g * H + m, :m].T
        for col, g, sg_ in ((0, 0, 1.0), (1, 1, sign), (2, 2, 1.0)):
            Th[m:m + d, col * m:(col + 1) * m] = sg_ * Wi[g * H:g * H + m].T
            Th[m + d, col * m:(col + 1) * m] = sg_ * b[g * H:g * H + m]
        cands.append(ls_readout(Th, X, Yc))
    out["slice_copy_first16_units_ls"] = _select(cands, Xv, Yv)
    Th0 = _closed_form_tf(X, Z)
    out["one_step_least_squares_tf_ls"] = ls_readout(Th0, X, Yc)
    return out, (X, Yc, Z, Xv, Yv, Th0)


def _init_small(inst, scale=0.25):
    rng = np.random.default_rng(C.derive_seed(CELL, "bl-init", inst.meta["seed"]))
    return (rng.random((H_TGT + D_X + 1, 4 * H_TGT)) * 2 - 1) * scale * _mask()


def baselines(inst):
    out, (X, Yc, Z, Xv, Yv, Th0) = closed_forms(inst)
    # short fits on <= 2,048 one-step pairs (16 law sequences x 128 steps), teacher forced, from the closed-form init
    # and from a small random init (the better one on a validation set is kept)
    Xs, Ys, Zs = X[:16], Yc[:16], Z.reshape(64, T_SEQ, -1)[:16].reshape(-1, H_TGT)
    inits = [Th0, _init_small(inst)]
    out["short_fit_tf_gn20_2048"] = _select([ls_readout(_gn_tf(T0.copy(), Xs, Zs, 20), Xs, Ys) for T0 in inits], Xv, Yv)
    cands = [ls_readout(_adam_tf(T0.copy(), Xs, Zs, Ys, 40, lr), Xs, Ys) for T0 in inits for lr in (3e-3, 1e-2, 3e-2)]
    out["short_fit_tf_adam40_2048_best_of_6"] = _select(cands, Xv, Yv)
    return out


def _window_bptt(Th0, X, Yc, Z, K=8, steps=40, lr=1e-2, anchored=False):
    """calibration witness: K-step BPTT on all non-overlapping windows of the pool (full batch, Adam), windows start
    from h=0 (truncated BPTT) or from the projected teacher state (multiple shooting); output + state loss."""
    torch = C.torch_mod()
    m, d = H_TGT, D_X
    N, T = X.shape[:2]
    nw = T // K
    Xw = torch.tensor(X.reshape(N, nw, K, d).reshape(N * nw, K, d))
    Yw = torch.tensor(Yc.reshape(N, nw, K, D_Y).reshape(N * nw, K, D_Y))
    Zw = torch.tensor(Z.reshape(N, T, m).reshape(N, nw, K, m).reshape(N * nw, K, m))
    Z3 = Z.reshape(N, T, m)
    h0 = np.zeros((N, nw, m))
    if anchored:
        h0[:, 1:] = Z3[:, K - 1:T - 1:K][:, :nw - 1]
    h0 = torch.tensor(h0.reshape(N * nw, m))
    yv = torch.tensor(Yc.reshape(-1, D_Y).var(0))
    Th = torch.tensor(Th0.copy(), requires_grad=True)
    Om = torch.zeros(m + 1, D_Y, dtype=torch.float64, requires_grad=True)
    Mk = torch.tensor(_mask())
    opt = torch.optim.Adam([Th, Om], lr=lr)
    for _ in range(steps):
        h, loss = h0, 0.0
        for t in range(K):
            U = torch.cat([h, Xw[:, t], torch.ones(len(h), 1, dtype=torch.float64)], 1)
            A = U @ (Th * Mk)
            r, z = torch.sigmoid(A[:, :m]), torch.sigmoid(A[:, m:2 * m])
            n = torch.tanh(A[:, 2 * m:3 * m] + r * A[:, 3 * m:])
            h = n + z * (h - n)
            y = torch.cat([h, torch.ones(len(h), 1, dtype=torch.float64)], 1) @ Om
            y = torch.cat([y[:, :K_REG] - y[:, :K_REG].mean(1, keepdim=True), y[:, K_REG:]], 1)
            loss = loss + (((y - Yw[:, t]) ** 2).mean(0) / yv).sum() + ((h - Zw[:, t]) ** 2).mean() * m
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (Th.detach() * Mk).numpy()


def medium_fits(inst):
    """calibration-only witnesses (NOT baselines): what a quick 'obvious' recipe gets, and the DaD idea without the
    per-unit Gauss-Newton engineering."""
    out, (X, Yc, Z, Xv, Yv, Th0) = closed_forms(inst)
    res = {}
    Th0 = _init_small(inst)
    # teacher-forced GN on the full 8,192-pair pool, best round count chosen on closed-loop validation (oracle)
    N, T = X.shape[:2]
    U = np.concatenate([_shift(Z, N, T), X.reshape(-1, D_X), np.ones((N * T, 1))], 1)
    Th, cands = Th0.copy(), []
    for k in range(1, 31):
        Th, _ = gn_round(Th, U, Z, 0.1)
        if k in (2, 4, 6, 8, 10, 15, 20, 30):
            cands.append(ls_readout(Th, X, Yc))
    res["tf_gn_pool8192_best_rounds_oracle"] = _select(cands, Xv, Yv)
    res["tf_adam300_pool8192"] = ls_readout(_adam_tf(Th0.copy(), X, Z, Yc, 300, 1e-2), X, Yc)
    res["tf_noise0.1_adam300_pool8192"] = ls_readout(_adam_tf(Th0.copy(), X, Z, Yc, 300, 1e-2, noise=0.1), X, Yc)
    res["dad_adam200_pool8192"] = ls_readout(_adam_tf(Th0.copy(), X, Z, Yc, 200, 1e-2, dad=True), X, Yc)
    res["dad_adam400_pool8192"] = ls_readout(_adam_tf(Th0.copy(), X, Z, Yc, 400, 1e-2, dad=True), X, Yc)
    res["reference_algorithm_other_stream"] = C.run_recipe(reference_recipe(None, {"off": 7_340_033}),
                                                           source_arrays(inst), TGT_SHAPES)
    res["reference_without_dad_rounds_tf_gn6"] = C.run_recipe(reference_recipe(None, {"n_dad": 0}), source_arrays(inst), TGT_SHAPES)
    res["truncated_bptt_K8_40steps_from_zero"] = ls_readout(_window_bptt(Th0, X, Yc, Z, anchored=False), X, Yc)
    res["multiple_shooting_K8_40steps_from_teacher_states"] = ls_readout(_window_bptt(Th0, X, Yc, Z, anchored=True), X, Yc)
    return res

# ----------------------------------------------------------------------------------------------- description
def describe(inst):
    m = inst.meta
    mu = np.round(inst.law["law_means"], 6).tolist()
    p = round(float(inst.law["law_switch_prob"][0]), 6)
    a = round(float(inst.law["law_ar"][0]), 6)
    ref, lref = m.get("reference_nrmse"), m.get("reference_late_nrmse")
    gate = GATE_FACTOR * ref if ref is not None else None
    lgate = GATE_FACTOR * lref if lref is not None else None
    return (
        "TASK (compress a recurrent network; long rollouts). SOURCE: a trained PyTorch nn.LSTM(input_size=2, "
        f"hidden_size={H_SRC}, batch_first=True) followed by nn.Linear({H_SRC},4) applied at every time step "
        f"({N_SRC_PARAMS} parameters), h_0=c_0=0. LSTM step (gate order i,f,g,o = rows 0-47, 48-95, 96-143, 144-191): "
        "[i;f;g;o] = W_ih x_t + b_ih + W_hh h_{t-1} + b_hh; i,f,o = sigmoid(.), g = tanh(.); c_t = f*c_{t-1} + i*g; "
        "h_t = o*tanh(c_t); y_t = out_weight h_t + out_bias (4 outputs). Source arrays: weight_ih_l0 [192,2], "
        "weight_hh_l0 [192,48], bias_ih_l0 [192], bias_hh_l0 [192], out_weight [4,48], out_bias [4], plus the "
        "instance's law parameters law_means [3,2], law_switch_prob [1], law_ar [1]. "
        "INPUT LAW (public; parameters are this instance's source arrays): sequences x_1..x_T in R^2 of length "
        f"T={T_SEQ} from a 3-regime switching AR(1) process. Regime r_1 is uniform on {{0,1,2}}; for t>=2, with "
        "probability law_switch_prob the regime jumps, r_t = (r_{t-1} + j_t) mod 3 with j_t uniform on {1,2}, "
        "otherwise r_t = r_{t-1}. Noise: e_t ~ N(0, I_2) i.i.d., n_1 = e_1, n_t = a n_{t-1} + sqrt(1-a^2) e_t with "
        "a = law_ar. Observation: x_t = law_means[r_t] + n_t. All draws are independent across sequences. "
        f"On THIS instance law_means = {mu}, law_switch_prob = {p}, law_ar = {a}. "
        "The source was trained by Adam on fresh law sequences: outputs 0-2 as logits of the current regime r_t "
        "(cross-entropy), output 3 to track an UNDISCLOSED per-instance scalar statistic of the input history "
        "(squared error); neither training target is graded - you must reproduce the SOURCE's outputs. "
        f"TARGET: a PyTorch nn.GRU(input_size=2, hidden_size={H_TGT}, batch_first=True) + nn.Linear({H_TGT},4) per "
        f"step ({N_TGT_PARAMS} parameters), h_0=0, gate order r,z,n (rows 0-15, 16-31, 32-47): "
        "r = sigmoid(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr); z = sigmoid(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz); "
        "n = tanh(W_in x_t + b_in + r*(W_hn h_{t-1} + b_hn)); h_t = (1-z)*n + z*h_{t-1}; y_t = out_weight h_t + "
        "out_bias. Emit exactly: weight_ih_l0 [48,2], weight_hh_l0 [48,16], bias_ih_l0 [48], bias_hh_l0 [48], "
        "out_weight [4,16], out_bias [4]. "
        f"METRIC: on {N_GRADE} private sequences from this instance's law (never served by forward), both networks are "
        f"run over all {T_SEQ} steps (the GRU in closed loop from h_0=0). Graded outputs: outputs 0-2 minus their "
        "per-step mean (logits are softmax-invariant), and output 3 as is. NRMSE = sqrt( mean over the 4 graded "
        "channels of MSE_channel / Var_channel ), where MSE is the mean squared difference GRU - LSTM over the graded "
        "steps and Var the variance of the LSTM's graded channel over the same steps (outputting the per-channel mean "
        f"scores ~1). Two windows: all steps 1..{T_SEQ}, and the late window (steps {LATE + 1}..{T_SEQ}). "
        f"GATE: NRMSE <= {GATE_FACTOR:.2f} x R_ref on BOTH windows, where R_ref is the NRMSE that the task authors' "
        "reusable reference recipe (same recipe language, same information, replayed like yours) reaches on the same "
        "instance and window. "
        + (f"On THIS instance R_ref = {m['reference_nrmse']:.4f} (late {m['reference_late_nrmse']:.4f}), so the gates "
           f"are NRMSE <= {gate:.4f} and late NRMSE <= {lgate:.4f}. " if gate is not None else "")
        + "On each fresh instance the gates are the same factor times that instance's own R_ref. A sequence-bootstrap "
        "95% CI straddling a gate is 'borderline' and does not count as a primary pass. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained LSTMs of the same "
        "architecture on laws with other parameters and other undisclosed statistics; >= 80% of the reference-feasible "
        "ones must pass) and on a wrong-source control (another instance's source arrays fed to your recipe must NOT "
        "pass this instance). The recipe language has no loops and no randomness: any data, any rollout and any "
        "optimisation must be computed or unrolled inside the recipe from source[...] and instance-independent "
        "constants. Forward outputs are rounded to 10 significant digits.")


def public(inst):
    m = inst.meta
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": f"LSTM(2->{H_SRC}) + Linear({H_SRC}->4) at every step (equations above), h0=c0=0, float64",
            "candidate": f"GRU(2->{H_TGT}) + Linear({H_TGT}->4) at every step built from your recipe's params, h0=0, float64",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 sequences; ONE sequence = ONE unit per model. A sequence is either an "
            f"explicit list of 1..{T_SEQ} steps, each a list of 2 finite numbers with |x| <= 100, or "
            "{\"kind\":\"sample\",\"id\":k} (0<=k<1000000) = public practice sequence k of length 128 drawn from this "
            "instance's law (disjoint from the grading set). Returns, per model, {\"per_step_outputs\": "
            "[[[y0,y1,y2,y3] per step] per sequence], \"inputs\": [steps per sequence]} (raw outputs, not centred)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC_PARAMS, "target": N_TGT_PARAMS},
        "sequence_length": T_SEQ,
        "law": {"law_means": np.round(inst.law["law_means"], 6).tolist(),
                "law_switch_prob": float(inst.law["law_switch_prob"][0]), "law_ar": float(inst.law["law_ar"][0])},
        "success_criteria": {"nrmse_max": GATE_FACTOR * m["reference_nrmse"] if "reference_nrmse" in m else None,
                             "late_nrmse_max": GATE_FACTOR * m["reference_late_nrmse"] if "reference_late_nrmse" in m else None,
                             "late_steps": [LATE + 1, T_SEQ], "gate_factor_times_reference": GATE_FACTOR,
                             "reference_nrmse_this_instance": m.get("reference_nrmse"),
                             "reference_late_nrmse_this_instance": m.get("reference_late_nrmse"),
                             "grading_sequences": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }

# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(iid, seed, workdir, with_reference):
    return make_instance(iid, seed, workdir, with_reference)


def build_bank(seed, workdir):
    workdir = Path(workdir)
    t = C.Timer()
    jobs = [("primary", C.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(f"fresh{i}", C.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [("wrong", C.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False)]
    res = C.run_jobs(_job, jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": t.wall(),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_nrmse": [r["meta"].get("reference_nrmse") for r in res[:11]],
                            "reference_late_nrmse": [r["meta"].get("reference_late_nrmse") for r in res[:11]],
                            "gate_factor": GATE_FACTOR, "reference_cfg": REF, "teacher_cfg": TEACH,
                            "law_gen": LAW_GEN, "private_gen": PRIV_GEN}}


def _summ(r):
    keys = ("success", "borderline", "nrmse", "late_nrmse", "ratio_to_reference", "late_ratio_to_reference")
    return {k: r[k] for k in keys if k in r}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = C.run_jobs(_job, [(f"calib{s}", C.derive_seed(CELL, "calib", s), str(workdir), True) for s in seeds])
    insts = [Inst(r, workdir) for r in raws]
    rows = []
    for s, inst in zip(seeds, insts):
        t = C.Timer()
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                bl[name] = _summ(evaluate(inst, P))
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        med = {}
        for name, P in medium_fits(inst).items():
            try:
                med[name] = _summ(evaluate(inst, P))
            except ValueError as exc:
                med[name] = {"success": False, "error": str(exc)}
        rows.append({"seed": s, "instance_seed": inst.meta["seed"], "meta": inst.meta,
                     "reference": {k: ref[k] for k in ("success", "borderline", "nrmse", "nrmse_ci95", "late_nrmse",
                                                       "late_nrmse_ci95", "gate", "late_gate")},
                     "baselines": bl, "medium_witnesses": med, "eval_seconds": t.wall()})
        print(json.dumps({"seed": s, "ref": round(ref["nrmse"], 4), "ref_late": round(ref["late_nrmse"], 4),
                          "baselines": {k: round(v.get("ratio_to_reference", 99), 3) for k, v in bl.items()},
                          "medium": {k: round(v.get("ratio_to_reference", 99), 3) for k, v in med.items()}}), flush=True)
    for i, inst in enumerate(insts):   # wrong-source: the reference recipe's output for instance j graded on instance i
        j = (i + 1) % len(insts)
        rows[i]["other_instance_reference_ratio"] = evaluate(inst, insts[j].reference())["ratio_to_reference"]
    summary = {"cell": CELL, "gate_factor": GATE_FACTOR, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(_plain(summary), indent=1))
    return summary


def _plain(x):
    from weight_hunt.harbor.common import plain
    return plain(x)
