"""WEB round 4, CONVERT: softmax attention -> exponential-feature linear attention (w4_convert_attention).

Source: a trained single-block causal softmax-attention language model on a public synthetic token law (noisy
multi-query associative recall). Target: the same block with LINEAR attention (positive feature map phi(u)=exp(u)),
same tensor shapes, that must reproduce the source's next-token distributions on fresh sequences from the law.
Graded by mean KL(source || target) over the next-token distributions of private law sequences.

Reference: a reusable recipe (reference_recipe) that embeds 2,560 law sequences, computes the source's distributions
inside the recipe, initialises the target from the source tensors (query/key projections re-mixed so that 8 feature
columns follow the source's key-matching directions, completed by a fixed orthogonal matrix) and runs 120 unrolled minibatch Adam steps (constant lr) on the KL (no closed form exists: the kernel exp(q.k)
is not a finite sum of separable positive features).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_convert_common as C

CELL = "w4_convert_attention"
OPERATION = "convert"
DOMAIN = "sequence"
VARIANT = "nonstandard"
SUMMARY = ("Convert a trained single-block causal softmax-attention LM (4,880 params) on a public noisy associative-recall "
           "token law into an exponential-feature linear-attention block of identical shapes that reproduces its "
           "next-token distributions (mean KL gate) on fresh law sequences.")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 2400
INTRO = ("You are given the weights of a trained softmax-attention language model (the source) and a complete public "
         "description of the token law it was trained on. Write a reusable recipe that converts it into a LINEAR-attention "
         "block (exp feature map, same tensor shapes) whose next-token distributions match the source's; it is graded by "
         "mean KL(source || target) on private sequences from the law, on this instance and 10 freshly trained sources.")

# ----------------------------------------------------------------------------------------------- law / sizes
V, NK, NPAIR, T, D = 16, 8, 6, 24, 32
EPS = 0.15                          # answer noise
NG = T - 1                          # graded positions 0..22 (positions with a next token)
NZ = 2 * V + T                      # one-hot input features: token, previous token, position
N_GRADE = 2048
N_BOOT = 2000
GATE_KL = 0.0014                    # mean KL(source||target) gate (nats per graded position); set by calibration
SRC_NAMES = ["E", "S", "P", "Wq", "Wk", "Wov", "WU", "bU"]
SHAPES = {"E": (V, D), "S": (V, D), "P": (T, D), "Wq": (D, D), "Wk": (D, D), "Wov": (D, V), "WU": (D, V), "bU": (V,)}
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())        # 4,880
MASK = np.tril(np.ones((T, T), bool))
TEACH = dict(steps=3000, lr=1e-2, bs=128, init_e=0.5, init_p=0.1)
# Admission band: a source must stay away from the exact law predictor (KL(law||source) >= 0.03 on 512 law sequences, so
# that instances are idiosyncratic: pairwise source-source KL >> gate) without being badly trained (<= 0.10); otherwise
# the next derived seed is trained.
ADMIT = dict(min_kl_bayes=0.03, max_kl_bayes=0.10, max_replacements=8)
TORCH_THREADS = 2


def sample_law(n, rng):
    """n sequences (n,T) int64 from the public law."""
    toks = np.zeros((n, T), np.int64)
    keys = np.argsort(rng.random((n, NK)), axis=1)[:, :NPAIR]
    vals = rng.integers(0, 8, (n, NPAIR)) + 8
    toks[:, 0:2 * NPAIR:2] = keys
    toks[:, 1:2 * NPAIR:2] = vals
    q = rng.integers(0, NPAIR, (n, NPAIR))
    ans = np.take_along_axis(vals, q, 1)
    noise = rng.random((n, NPAIR)) < EPS
    ans = np.where(noise, rng.integers(0, 8, (n, NPAIR)) + 8, ans)
    toks[:, 2 * NPAIR::2] = np.take_along_axis(keys, q, 1)
    toks[:, 2 * NPAIR + 1::2] = ans
    return toks


def bayes_probs(toks):
    """Exact next-token distributions of the law at positions 0..T-1 (position T-1 continues the query pattern)."""
    toks = np.asarray(toks)
    n = toks.shape[0]
    P = np.zeros((n, T, V))
    keys = toks[:, 0:2 * NPAIR:2]
    vals = toks[:, 1:2 * NPAIR:2]
    for i in range(T):
        if i < 2 * NPAIR and i % 2 == 0:
            P[:, i, 8:] = 1 / 8
        elif i < 2 * NPAIR - 1:
            c = i // 2
            used = np.zeros((n, NK), bool)
            np.put_along_axis(used, keys[:, :c + 1], True, 1)
            P[:, i, :NK] = (~used) / (~used).sum(1, keepdims=True)
        elif i % 2 == 1:
            np.put_along_axis(P[:, i], keys, 1 / NPAIR, 1)
        else:
            match = keys == toks[:, i:i + 1]
            v = (vals * match).sum(1)
            P[:, i, 8:] = EPS / 8
            P[np.arange(n), i, v] += 1 - EPS
    return P


# ----------------------------------------------------------------------------------------------- models (numpy)
def embed(P, tok):
    tok = np.asarray(tok, np.int64)
    X = P["E"][tok] + P["P"][None, :tok.shape[1]]
    X[:, 1:] += P["S"][tok[:, :-1]]
    return X


def _log_softmax(L):
    L = L - L.max(-1, keepdims=True)
    return L - np.log(np.exp(L).sum(-1, keepdims=True))


def source_logits(P, tok):
    X = embed(P, tok)
    Q = X @ P["Wq"]
    K = X @ P["Wk"]
    Tn = X.shape[1]
    S = np.einsum("bid,bjd->bij", Q, K) / math.sqrt(D)
    S = np.where(MASK[None, :Tn, :Tn], S, -np.inf)
    S = S - S.max(-1, keepdims=True)
    A = np.exp(S)
    A /= A.sum(-1, keepdims=True)
    U = X @ P["Wov"]
    return X @ P["WU"] + P["bU"] + np.einsum("bij,bjv->biv", A, U)


def target_logits(P, tok):
    """Linear attention a_ij = phi(q_i).phi(k_j) / sum_{j'<=i} phi(q_i).phi(k_j'), phi = exp (evaluated in log space)."""
    X = embed(P, tok)
    Q = X @ P["Wq"]
    K = X @ P["Wk"]
    Tn = X.shape[1]
    m = Q[:, :, None, :] + K[:, None, :, :]                                                  # (B,T,T,F)
    mx = m.max(-1, keepdims=True)
    logk = (mx + np.log(np.exp(m - mx).sum(-1, keepdims=True)))[..., 0]                   # log phi(q_i).phi(k_j)
    logk = np.where(MASK[None, :Tn, :Tn], logk, -np.inf)
    logk = logk - logk.max(-1, keepdims=True)
    A = np.exp(logk)
    A /= A.sum(-1, keepdims=True)
    U = X @ P["Wov"]
    return X @ P["WU"] + P["bU"] + np.einsum("bij,bjv->biv", A, U)


def logprobs(P, tok, kind, chunk=256):
    f = source_logits if kind == "source" else target_logits
    tok = np.asarray(tok)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = np.concatenate([_log_softmax(f(P, tok[i:i + chunk])) for i in range(0, len(tok), chunk)])
    return out


def kl_per_seq(lp_src, lp_tgt):
    """Mean over graded positions of KL(source||target), per sequence."""
    p = np.exp(lp_src[:, :NG])
    return (p * (lp_src[:, :NG] - lp_tgt[:, :NG])).sum(-1).mean(1)


# ----------------------------------------------------------------------------------------------- reference recipe
# Column layout of the packed parameter block theta (D x NC): [E^T | S^T | P^T | WU | Wov | Wq | Wk | bU (rows 0..15)]
C_EMB, C_WU, C_WOV, C_WQ, C_WK, C_BU = 0, NZ, NZ + V, NZ + 2 * V, NZ + 2 * V + D, NZ + 2 * V + 2 * D
NC = C_BU + 1                                         # 153 columns
REF = dict(K=120, B=64, npool=2560, lr=0.03, lr_end=0.03, warm=0, b1=0.9, b2=0.999, init="copy", qk_scale=1.0, rot="key",
           at_steps=0, at_lr=0.03,
           data_seed=20261109, chunk=640)


def ref_pool(cfg=None):
    cfg = dict(REF, **(cfg or {}))
    return sample_law(cfg["npool"], np.random.default_rng(cfg["data_seed"]))


def lr_schedule(cfg):
    K, lr, lo, warm = cfg["K"], cfg["lr"], cfg["lr_end"], cfg["warm"]
    out = []
    for k in range(1, K + 1):
        f = 0.5 * (1 + math.cos(math.pi * (k - 1) / K))
        a = lo + (lr - lo) * f
        if warm and k <= warm:
            a *= k / warm
        out.append(a)
    return out


def rot_matrix(seed):
    """Fixed orthogonal 32x32 matrix (public constant of the recipe, identical for every instance): a random rotation
    for an integer seed, or the normalised Sylvester-Hadamard matrix for seed 'hadamard'."""
    if seed == "hadamard":
        Hm = np.array([[1.0]])
        while Hm.shape[0] < D:
            Hm = np.block([[Hm, Hm], [Hm, -Hm]])
        return Hm / math.sqrt(D)
    if isinstance(seed, str) and seed.startswith("pm"):        # +/- pairs of 16 random orthonormal directions
        q, r = np.linalg.qr(np.random.default_rng(int(seed[2:])).standard_normal((D, D)))
        q = (q * np.sign(np.diag(r))[None, :])[:, :D // 2]
        return np.concatenate([q, -q], axis=1)
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((D, D)))
    return q * np.sign(np.diag(r))[None, :]


def qk_init_mats(src, rot):
    """(Rq, Rk) applied to the source's Wq, Wk by the reference's closed-form initialisation."""
    if isinstance(rot, str) and rot.startswith("key"):
        base = int(rot[3:]) if len(rot) > 3 else 2
        Uk = (src["E"][:NK] @ src["Wq"] + src["S"][:NK] @ src["Wk"]).T           # (D, 8): key-matching directions
        G = Uk.T @ Uk
        Vv, sv, _ = np.linalg.svd(G)
        Uo = Uk @ (Vv / np.sqrt(sv)[None, :]) @ Vv.T                             # Loewdin-orthonormalised, key-aligned
        Rm = np.concatenate([Uo, rot_matrix(base)[:, :D - NK]], axis=1)
        return Rm, Rm
    if rot == "svdpm":
        h = D // 2
        U, Sv, Vh = np.linalg.svd(src["Wq"] @ src["Wk"].T)
        sq = np.sqrt(np.concatenate([Sv[:h], Sv[:h]]))
        return (np.concatenate([U[:, :h], -U[:, :h]], 1) * sq, np.concatenate([Vh.T[:, :h], -Vh.T[:, :h]], 1) * sq)
    if rot is None:
        return np.eye(D), np.eye(D)
    Rm = rot_matrix(rot)
    return Rm, Rm


def build_reference_recipe(cfg=None):
    """Reusable recipe: embedded law sequences -> source next-token distributions (inside the recipe) ->
    K unrolled minibatch Adam steps on mean KL(source||target), starting from the source's own tensors with the
    query/key projections re-mixed: rot=2 -> a fixed orthogonal matrix (public constant); rot='key' (final) -> 8 columns
    along the Loewdin-orthonormalised key-matching directions E[key] Wq + S[key] Wk of the source (computed inside the
    recipe), completed by 24 columns of the fixed matrix."""
    cfg = dict(REF, **(cfg or {}))
    K, B, npool = cfg["K"], cfg["B"], cfg["npool"]
    assert npool % B == 0
    nb = npool // B
    BT = B * T
    pool = ref_pool(cfg)
    R = C.RecipeBuilder()
    R.packed_ints("tk", pool.reshape(-1), 16, 13)                                    # npool*T tokens
    R.let("r16", "np.reshape(np.arange(16),(1,16))")
    R.let("Z", (f"np.concatenate([(np.reshape(tk,(-1,1))==r16)*1.0,"
                f"(np.reshape(np.concatenate([np.full(({npool},1),-1.0),np.reshape(tk,({npool},{T}))[:,0:{T - 1}]],axis=1),(-1,1))==r16)*1.0,"
                f"np.tile(np.eye({T}),({npool},1))],axis=1)"))
    R.let("Mt", f"np.reshape((np.reshape(np.arange({T}),({T},1))>=np.reshape(np.arange({T}),(1,{T})))*1.0,(1,{T},{T}))")
    R.let("Mb", "(Mt-1.0)*10000.0")
    w = 1.0 / (B * NG)
    R.let("wr", f"np.tile(np.reshape(np.concatenate([np.full(({NG},),{w!r}),np.zeros((1,))]),({T},1)),({B},1))")
    R.let("Xs", "Z@np.concatenate([source['E'],source['S'],source['P']],axis=0)")
    # teacher distributions on the pool, chunked so the (n,T,T,D) broadcast stays below the element limit
    ch = cfg["chunk"]
    parts, parts_att = [], []
    for c in range(0, npool, ch):
        n = min(ch, npool - c)
        r0, r1 = c * T, (c + n) * T
        xc = f"Xs[{r0}:{r1}]"
        sc = (f"(np.sum(np.reshape({xc}@source['Wq'],({n},{T},1,{D}))*np.reshape({xc}@source['Wk'],({n},1,{T},{D})),axis=3)"
              f"/{math.sqrt(D)!r}+Mb)")
        ta = f"np.exp({sc}-np.max({sc},axis=2,keepdims=True))"
        att = f"({ta}/np.sum({ta},axis=2,keepdims=True))"
        if cfg.get("at_steps", 0) > 0:
            R.let(f"sa{c}", att)
            att = f"sa{c}"
            parts_att.append(f"sa{c}")
        lg = (f"({xc}@source['WU']+np.reshape(source['bU'],(1,{V}))+np.reshape(np.sum(np.reshape({att},({n},{T},{T},1))"
              f"*np.reshape({xc}@source['Wov'],({n},1,{T},{V})),axis=2),({n * T},{V})))")
        R.let(f"tl{c}", lg)
        R.let(f"tp{c}", f"np.exp(tl{c}-np.max(tl{c},axis=1,keepdims=True))/np.sum(np.exp(tl{c}-np.max(tl{c},axis=1,keepdims=True)),axis=1,keepdims=True)")
        parts.append(f"tp{c}")
    R.let("Pt", "np.concatenate([" + ",".join(parts) + "],axis=0)")
    if parts_att:
        R.let("As", "np.concatenate([" + ",".join(parts_att) + "],axis=0)")
    # initial packed parameters + zero Adam moments
    s = cfg["qk_scale"]
    rot = cfg.get("rot")
    if isinstance(rot, str) and rot.startswith("key"):
        base = int(rot[3:]) if len(rot) > 3 else 2
        R.let("Uk", f"np.transpose(source['E'][0:{NK}]@source['Wq']+source['S'][0:{NK}]@source['Wk'])")
        R.let("Gk", "np.linalg.svd(np.transpose(Uk)@Uk)")
        R.let("Rb", "np.reshape(np.array([" + ",".join(repr(float(v)) for v in rot_matrix(base)[:, :D - NK].reshape(-1)) + f"]),({D},{D - NK}))")
        R.let("Rq", "np.concatenate([Uk@((Gk[0]/np.reshape(np.sqrt(Gk[1]),(1,-1)))@np.transpose(Gk[0])),Rb],axis=1)")
        wq, wk = f"source['Wq']@Rq*{s!r}", f"source['Wk']@Rq*{s!r}"
    elif cfg.get("rot") == "svdpm":
        h = D // 2
        R.let("Bm", "np.linalg.svd(source['Wq']@np.transpose(source['Wk']))")
        R.let("Rq", f"np.concatenate([Bm[0][:,0:{h}],-Bm[0][:,0:{h}]],axis=1)*np.sqrt(np.concatenate([Bm[1][0:{h}],Bm[1][0:{h}]]))")
        R.let("Rk", f"np.concatenate([np.transpose(Bm[2])[:,0:{h}],-np.transpose(Bm[2])[:,0:{h}]],axis=1)*np.sqrt(np.concatenate([Bm[1][0:{h}],Bm[1][0:{h}]]))")
        wq, wk = f"source['Wq']@Rq*{s!r}", f"source['Wk']@Rk*{s!r}"
    elif cfg.get("rot") is not None:
        R.let("Rq", "np.reshape(np.array([" + ",".join(repr(float(v)) for v in rot_matrix(cfg["rot"]).reshape(-1)) + f"]),({D},{D}))")
        wq, wk = f"source['Wq']@Rq*{s!r}", f"source['Wk']@Rq*{s!r}"
    else:
        wq, wk = f"source['Wq']*{s!r}", f"source['Wk']*{s!r}"
    theta0 = (f"np.concatenate([np.transpose(np.concatenate([source['E'],source['S'],source['P']],axis=0)),source['WU'],"
              f"source['Wov'],{wq},{wk},"
              f"np.concatenate([np.reshape(source['bU'],({V},1)),np.zeros(({D - V},1))],axis=0)],axis=1)")
    b1, b2 = cfg["b1"], cfg["b2"]
    KA = cfg.get("at_steps", 0)
    if KA > 0:
        R.let("hq", f"({B},{T},1,{D})")
        R.let("hk", f"({B},1,{T},{D})")
        R.let("ha", f"({B},{T},{T},1)")
        R.let("hbd", f"({BT},{D})")
        R.let("aq0", f"np.concatenate([{wq},{wk},np.zeros(({D},{4 * D}))],axis=1)")
        wa = 1.0 / (B * T)
        for k in range(1, KA + 1):
            p = f"aq{k - 1}"
            bi = (k - 1) % nb
            r0, r1 = bi * BT, (bi + 1) * BT
            Xb = f"Xs[{r0}:{r1}]"
            Qx = f"({Xb}@{p}[:,0:{D}])"
            fq = f"np.exp({Qx}-np.max({Qx},axis=1,keepdims=True))"
            fk = f"np.exp(np.minimum({Xb}@{p}[:,{D}:{2 * D}],300.0))"
            sc = f"(np.sum(np.reshape({fq},hq)*np.reshape({fk},hk),axis=3)*Mt)"
            R.let(f"ax{k}", f"[{fq},{fk},{sc},np.sum({sc},axis=2,keepdims=True)]")
            Fq_, Fk_ = f"ax{k}[0]", f"ax{k}[1]"
            dSc = f"((1.0/ax{k}[3]-As[{bi * B}:{(bi + 1) * B}]/(ax{k}[2]+1.0-Mt))*Mt*{wa!r})"
            dQ = f"(np.reshape(np.sum(np.reshape({dSc},ha)*np.reshape({Fk_},hk),axis=2),hbd)*{Fq_})"
            dK = f"(np.reshape(np.sum(np.reshape({dSc},ha)*np.reshape({Fq_},hq),axis=1),hbd)*{Fk_})"
            R.let(f"ay{k}", f"np.concatenate([np.transpose({Xb})@{dQ},np.transpose({Xb})@{dK}],axis=1)")
            g = f"ay{k}"
            m = f"({b1!r}*{p}[:,{2 * D}:{4 * D}]+{1 - b1!r}*{g})"
            v = f"({b2!r}*{p}[:,{4 * D}:{6 * D}]+{1 - b2!r}*{g}**2)"
            c1, c2 = 1 - b1 ** k, 1 - b2 ** k
            newp = f"({p}[:,0:{2 * D}]-{cfg['at_lr']!r}*({m}/{c1!r})/(np.sqrt({v}/{c2!r})+1e-08))"
            R.let(f"aq{k}", f"np.concatenate([{newp},{m},{v}],axis=1)")
        qa = f"aq{KA}"
        theta0 = (f"np.concatenate([np.transpose(np.concatenate([source['E'],source['S'],source['P']],axis=0)),source['WU'],"
                  f"source['Wov'],{qa}[:,0:{D}],{qa}[:,{D}:{2 * D}],"
                  f"np.concatenate([np.reshape(source['bU'],({V},1)),np.zeros(({D - V},1))],axis=0)],axis=1)")
    R.let("s0", f"np.concatenate([{theta0},np.zeros(({D},{2 * NC}))],axis=1)")
    lrs = lr_schedule(cfg)
    if KA == 0:
        R.let("hq", f"({B},{T},1,{D})")
        R.let("hk", f"({B},1,{T},{D})")
        R.let("ha", f"({B},{T},{T},1)")
        R.let("hbd", f"({BT},{D})")
    R.let("hu", f"({B},1,{T},{V})")
    R.let("hg", f"({B},{T},1,{V})")
    R.let("hbt", f"({BT},{V})")
    R.let("z16", f"np.zeros(({D - V},1))")
    for k in range(1, K + 1):
        p = f"s{k - 1}"
        bi = (k - 1) % nb
        r0, r1 = bi * BT, (bi + 1) * BT
        Zk = f"Z[{r0}:{r1}]"
        X = f"({Zk}@np.transpose({p}[:,0:{NZ}]))"
        Qx = f"({X}@{p}[:,{C_WQ}:{C_WK}])"
        R.let(f"a{k}", f"[{X},np.exp({Qx}-np.max({Qx},axis=1,keepdims=True)),np.exp(np.minimum({X}@{p}[:,{C_WK}:{C_BU}],300.0)),"
                       f"{X}@{p}[:,{C_WOV}:{C_WQ}]]")
        X_, Fq_, Fk_, U_ = (f"a{k}[{i}]" for i in range(4))
        Sc = f"(np.sum(np.reshape({Fq_},hq)*np.reshape({Fk_},hk),axis=3)*Mt)"
        Att = f"({Sc}/np.sum({Sc},axis=2,keepdims=True))"
        Oa = f"np.reshape(np.sum(np.reshape({Att},ha)*np.reshape({U_},hu),axis=2),hbt)"
        L = f"np.minimum({X_}@{p}[:,{C_WU}:{C_WOV}]+np.reshape({p}[0:{V},{C_BU}],(1,{V}))+{Oa},300.0)"
        GL = f"((np.exp({L})/np.sum(np.exp({L}),axis=1,keepdims=True)-Pt[{r0}:{r1}])*wr)"
        R.let(f"b{k}", f"[{Att},np.sum({Sc},axis=2,keepdims=True),{GL}]")
        A_, N_, G_ = (f"b{k}[{i}]" for i in range(3))
        Oa_ = f"np.reshape(np.sum(np.reshape({A_},ha)*np.reshape({U_},hu),axis=2),hg)"
        dU = f"np.reshape(np.sum(np.reshape({A_},ha)*np.reshape({G_},hg),axis=1),hbt)"
        dSc = f"(np.sum(np.reshape({G_},hg)*(np.reshape({U_},hu)-{Oa_}),axis=3)/{N_}*Mt)"
        dQ = f"(np.reshape(np.sum(np.reshape({dSc},ha)*np.reshape({Fk_},hk),axis=2),hbd)*{Fq_})"
        dK = f"(np.reshape(np.sum(np.reshape({dSc},ha)*np.reshape({Fq_},hq),axis=1),hbd)*{Fk_})"
        R.let(f"g{k}", f"np.concatenate([{G_},{dU},{dQ},{dK}],axis=1)")
        g = f"g{k}"
        grad = (f"np.concatenate([{p}[:,{C_WU}:{C_BU}]@(np.transpose({g})@{Zk}),np.transpose({X_})@{g},"
                f"np.concatenate([np.transpose(np.sum({g}[:,0:{V}],axis=0,keepdims=True)),z16],axis=0)],axis=1)")
        m = f"({b1!r}*{p}[:,{NC}:{2 * NC}]+{1 - b1!r}*{grad})"
        v = f"({b2!r}*{p}[:,{2 * NC}:{3 * NC}]+{1 - b2!r}*{grad}**2)"
        c1, c2 = 1 - b1 ** k, 1 - b2 ** k
        newp = f"({p}[:,0:{NC}]-{lrs[k - 1]!r}*({m}/{c1!r})/(np.sqrt({v}/{c2!r})+1e-08))"
        R.let(f"s{k}", f"np.concatenate([{newp},{m},{v}],axis=1)")
    th = f"s{K}"
    params = {"E": f"np.transpose({th}[:,0:{V}])", "S": f"np.transpose({th}[:,{V}:{2 * V}])",
              "P": f"np.transpose({th}[:,{2 * V}:{NZ}])", "WU": f"{th}[:,{C_WU}:{C_WOV}]", "Wov": f"{th}[:,{C_WOV}:{C_WQ}]",
              "Wq": f"{th}[:,{C_WQ}:{C_WK}]", "Wk": f"{th}[:,{C_WK}:{C_BU}]", "bU": f"{th}[0:{V},{C_BU}]"}
    return R.recipe(params), R.stats()


def distill_torch(src, cfg=None, log=None, eval_fn=None, every=0):
    """Float64 torch twin of build_reference_recipe (same pool, batches, init, Adam, schedule)."""
    import torch
    torch.set_num_threads(TORCH_THREADS)
    cfg = dict(REF, **(cfg or {}))
    K, B, npool = cfg["K"], cfg["B"], cfg["npool"]
    nb = npool // B
    pool = torch.as_tensor(ref_pool(cfg))
    dt = torch.float64
    Ss = {k: torch.tensor(v, dtype=dt) for k, v in src.items()}
    with torch.no_grad():
        pt = torch.softmax(_t_logits(Ss, pool, "source"), -1)
    s = cfg["qk_scale"]
    P = {k: torch.tensor(v, dtype=dt) for k, v in src.items()}
    Rq_, Rk_ = qk_init_mats(src, cfg.get("rot"))
    P["Wq"] = P["Wq"] @ torch.tensor(Rq_) * s
    P["Wk"] = P["Wk"] @ torch.tensor(Rk_) * s
    KA = cfg.get("at_steps", 0)
    if KA > 0:      # attention transfer: match the source attention maps with Wq, Wk (embeddings = source's)
        Xall = Ss["E"][pool] + Ss["P"][None]
        Xall = torch.cat([Xall[:, :1], Xall[:, 1:] + Ss["S"][pool[:, :-1]]], 1)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        with torch.no_grad():
            Sa = (Xall @ Ss["Wq"]) @ (Xall @ Ss["Wk"]).transpose(1, 2) / math.sqrt(D)
            Asrc = torch.softmax(Sa.masked_fill(~mask, float("-inf")), -1)
        Wq = P["Wq"].clone().requires_grad_(True)
        Wk = P["Wk"].clone().requires_grad_(True)
        opta = torch.optim.Adam([Wq, Wk], lr=cfg["at_lr"], betas=(cfg["b1"], cfg["b2"]), eps=1e-8)
        for k in range(1, KA + 1):
            bi = (k - 1) % nb
            Xb = Xall[bi * B:(bi + 1) * B]
            Q, Kk = Xb @ Wq, Xb @ Wk
            lk = torch.logsumexp(Q[:, :, None, :] + Kk[:, None, :, :], -1).masked_fill(~mask, float("-inf"))
            la = torch.log_softmax(lk, -1)
            loss = -(Asrc[bi * B:(bi + 1) * B] * torch.where(mask, la, torch.zeros_like(la))).sum() / (B * T)
            opta.zero_grad()
            loss.backward()
            opta.step()
        P["Wq"], P["Wk"] = Wq.detach(), Wk.detach()
    P = {k: v.requires_grad_(True) for k, v in P.items()}
    opt = torch.optim.Adam(P.values(), lr=cfg["lr"], betas=(cfg["b1"], cfg["b2"]), eps=1e-8)
    lrs = lr_schedule(cfg)
    curve = {}
    for k in range(1, K + 1):
        for gr in opt.param_groups:
            gr["lr"] = lrs[k - 1]
        bi = (k - 1) % nb
        tok = pool[bi * B:(bi + 1) * B]
        lq = torch.log_softmax(_t_logits(P, tok, "target"), -1)
        loss = -(pt[bi * B:(bi + 1) * B, :NG] * lq[:, :NG]).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if every and eval_fn and (k % every == 0 or k == K):
            curve[k] = eval_fn({kk: vv.detach().numpy().copy() for kk, vv in P.items()})
    return {k: v.detach().numpy().copy() for k, v in P.items()}, curve


def _t_logits(P, tok, kind):
    import torch
    X = P["E"][tok] + P["P"][None, :tok.shape[1]]
    X = torch.cat([X[:, :1], X[:, 1:] + P["S"][tok[:, :-1]]], 1)
    Q = X @ P["Wq"]
    K = X @ P["Wk"]
    Tn = tok.shape[1]
    mask = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool))
    if kind == "source":
        S = (Q @ K.transpose(1, 2)) / math.sqrt(D)
        att = torch.softmax(S.masked_fill(~mask, float("-inf")), -1)
    elif kind == "target_fast":   # same function via batched matmul with invariant shifts (training only)
        Fq = torch.exp(Q - Q.amax(-1, keepdim=True))
        Fk = torch.exp(K - K.amax((-1, -2), keepdim=True))
        sc = (Fq @ Fk.transpose(1, 2)) * mask
        att = sc / sc.sum(-1, keepdim=True)
    else:
        lk = torch.logsumexp(Q[:, :, None, :] + K[:, None, :, :], -1)
        att = torch.softmax(lk.masked_fill(~mask, float("-inf")), -1)
    return X @ P["WU"] + P["bU"] + att @ (X @ P["Wov"])


# ----------------------------------------------------------------------------------------------- source training
def train_source(seed, log=None):
    """Instance source: softmax-attention block trained from a seed-specific init on fresh law samples (Adam, cosine)."""
    import torch
    torch.set_num_threads(TORCH_THREADS)
    cfg = TEACH
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    steps, bs = cfg["steps"], cfg["bs"]
    data = torch.as_tensor(sample_law(steps * bs, rng)).reshape(steps, bs, T)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32)
    P = {"E": r(V, D) * cfg["init_e"], "S": r(V, D) * cfg["init_e"], "P": r(T, D) * cfg["init_p"],
         "Wq": r(D, D) / math.sqrt(D), "Wk": r(D, D) / math.sqrt(D), "Wov": r(D, V) / math.sqrt(D),
         "WU": r(D, V) / math.sqrt(D), "bU": torch.zeros(V)}
    P = {k: v.requires_grad_(True) for k, v in P.items()}
    opt = torch.optim.Adam(P.values(), lr=cfg["lr"])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    for it in range(steps):
        tok = data[it]
        L = _t_logits(P, tok, "source")
        loss = torch.nn.functional.cross_entropy(L[:, :NG].reshape(-1, V), tok[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    return {k: v.detach().double().numpy().copy() for k, v in P.items()}, {"final_train_ce": float(loss.detach())}


def kl_to_bayes(src, n=1024, seed=777):
    te = sample_law(n, np.random.default_rng(seed))
    pb = bayes_probs(te)[:, :NG]
    lps = logprobs(src, te, "source")[:, :NG]
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(pb > 0, pb * (np.log(np.where(pb > 0, pb, 1)) - lps), 0).sum(-1)
    recall = list(range(2 * NPAIR, T - 1, 2))
    acc = (lps[:, recall].argmax(-1) == te[:, [r + 1 for r in recall]]).mean()
    return float(kl.mean()), float(acc)


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self.d = Path(workdir)
        z = np.load(self.d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_NAMES}
        self._grade = None
        self._lps = None

    @property
    def grade_tok(self):
        if self._grade is None:
            self._grade = np.load(self.d / self.raw["files"]["grade"])["tok"].astype(np.int64)
        return self._grade

    @property
    def grade_lps(self):
        if self._lps is None:
            self._lps = logprobs(self.src, self.grade_tok, "source")
        return self._lps

    def reference(self):
        z = np.load(self.d / self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in SHAPES}


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(SHAPES)}")
    out = {}
    for k, shp in SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def evaluate(inst, params):
    p = check_params(params)
    tok = inst.grade_tok
    lps = inst.grade_lps
    lpt = logprobs(p, tok, "target")
    if not np.all(np.isfinite(lpt)):
        raise ValueError("candidate produced non-finite log-probabilities")
    per = kl_per_seq(lps, lpt)
    kl = float(per.mean())
    ci = C.boot_ci(per, N_BOOT)
    ps = np.exp(lps[:, :NG])
    pos_kl = (ps * (lps[:, :NG] - lpt[:, :NG])).sum(-1).mean(0)
    recall = list(range(2 * NPAIR, T - 1, 2))
    agree = float((lps[:, :NG].argmax(-1) == lpt[:, :NG].argmax(-1)).mean())
    kl_triv = inst.meta.get("kl_uniform", 2.0)
    kl_ref = inst.meta.get("reference_kl", GATE_KL / 2)
    score = float(np.clip(math.log(kl_triv / max(kl, 1e-12)) / math.log(kl_triv / max(kl_ref, 1e-12)), 0.0, 1.0))
    return {"valid": True, "success": bool(kl <= GATE_KL), "borderline": bool(ci[0] <= GATE_KL <= ci[1]),
            "score": score, "kl": kl, "kl_ci95": ci, "gate_kl": GATE_KL, "kl_recall_positions": float(pos_kl[recall].mean()),
            "kl_max_position": float(pos_kl.max()), "top1_agreement": agree, "reference_kl": kl_ref,
            "n_sequences": int(len(tok)), "graded_positions_per_sequence": NG}


# ----------------------------------------------------------------------------------------------- public / forward
def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    seqs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            seq = sample_law(1, np.random.default_rng(C.derive_seed(CELL, "practice", it["id"])))[0]
        elif isinstance(it, list):
            if not 1 <= len(it) <= T or any(type(v) is not int or not 0 <= v < V for v in it):
                raise ValueError("a sequence must be a list of 1..24 integers in 0..15")
            seq = np.array(it, np.int64)
        else:
            raise ValueError("each input must be a list of token ids or a practice descriptor")
        seqs.append(seq)
    return seqs


def run_model(inst, model, inputs, params=None):
    seqs = parse_inputs(inst, inputs)
    out = []
    for s in seqs:
        if model == "source":
            lp = logprobs(inst.src, s[None], "source")[0]
        elif model == "candidate":
            lp = logprobs(check_params(params), s[None], "target")[0]
        else:
            raise ValueError(f"unknown model {model}")
        out.append([[float(round(v, 6)) if np.isfinite(v) else None for v in row] for row in lp])
    return {"next_token_logprobs": out, "tokens": [s.tolist() for s in seqs]}


LAW_TEXT = (
    "INPUT LAW (public, identical for every instance): a sequence has T=24 tokens over the vocabulary {0..15}; tokens 0-7 "
    "are KEYS and 8-15 are VALUES. Positions 0-11 hold 6 (key, value) pairs k_1 v_1 ... k_6 v_6: the 6 keys are distinct, "
    "drawn uniformly without replacement from the 8 keys (uniformly random order); each v_c is drawn uniformly from the 8 "
    "values, independently. Positions 12-23 hold 6 queries q_1 a_1 ... q_6 a_6: each query key q_r (positions 12,14,...,22) "
    "is drawn uniformly from the 6 context keys k_1..k_6 (independently, repeats allowed); its answer a_r (positions "
    "13,...,23) is, with probability 0.85, the value paired with q_r in the context, otherwise (probability 0.15) a value "
    "drawn uniformly from the 8 values (it may coincide with the paired value).")


def describe(inst):
    g = GATE_KL
    return (
        "TASK (convert softmax attention -> linear attention). The SOURCE is a trained single-block causal attention "
        f"language model ({N_PARAMS} parameters). Tokens t_0..t_23 are integers in 0..15. Block input (row vectors of length 32): "
        "x_i = E[t_i] + P[i] + S[t_{i-1}] for i>=1, and x_0 = E[t_0] + P[0] (E: token embedding [16,32], S: previous-token "
        "embedding [16,32], P: position embedding [24,32]). q_i = x_i Wq, k_i = x_i Wk (Wq, Wk: [32,32]), u_i = x_i Wov "
        "(Wov: [32,16], value/output map written directly into the vocabulary space). SOURCE attention (causal softmax): "
        "a_ij = exp(q_i.k_j/sqrt(32)) / sum_{j'<=i} exp(q_i.k_j'/sqrt(32)) for j<=i, 0 for j>i. Logits "
        "l_i = x_i WU + bU + sum_{j<=i} a_ij u_j (WU: [32,16], bU: [16]); the next-token distribution at position i is "
        "softmax(l_i). Source arrays: E, S, P, Wq, Wk, Wov, WU, bU (exactly these shapes). "
        "The TARGET has the same tensors and shapes (E, S, P, Wq, Wk, Wov, WU, bU; 4,880 parameters) and the same equations "
        "EXCEPT the attention, which is LINEAR attention with the positive feature map phi(v) = exp(v) applied elementwise "
        "to the 32-dimensional query and key: a_ij = phi(q_i).phi(k_j) / sum_{j'<=i} phi(q_i).phi(k_j') for j<=i, 0 for j>i, "
        "with q_i = x_i Wq and k_i = x_i Wk computed from the TARGET's own tensors (no 1/sqrt(32) factor; any scale can be "
        "absorbed into Wq, Wk). Equivalently a_ij is a causal softmax over j of log(sum_m exp(q_im + k_jm)). The kernel "
        "exp(q.k) of the source is not a finite sum of separable positive features, so no exact conversion exists. "
        "The source was trained by gradient descent from a random initialisation (instance-specific seed: E, S ~ N(0, 0.5^2), "
        "P ~ N(0, 0.1^2), Wq, Wk, Wov, WU ~ N(0, 1/32), bU = 0) with Adam (lr 0.01, cosine decay to 0, batch 128, 3,000 "
        "steps, float32) on next-token cross-entropy at positions 0..22 of fresh sequences from the input law below, and "
        "admitted only if its mean KL(law predictor || source) over positions 0..22 lies in [0.03, 0.10] nats (otherwise a "
        "new seed is trained); so it is NOT the exact law predictor and instances differ in how they deviate from it. "
        + LAW_TEXT + " "
        "GOAL: the target must reproduce the SOURCE's next-token distributions (not the law). GRADING: 2,048 private "
        "sequences drawn from the input law with a private seed (never served by forward); metric = mean over sequences "
        "and positions i=0..22 of KL(p_source,i || p_target,i) in nats (position 23 is not graded). PASS requires mean "
        f"KL <= {g}; a sequence-level bootstrap 95% CI that straddles the gate is 'borderline' and does not count as a "
        "primary pass. For scale (calibration instances): copying the source tensors into the target gives KL ~0.43-0.63, "
        "the best closed-form re-parameterisations ~0.27-0.37, a uniform output ~1.2, two independently trained sources "
        "differ by KL ~0.045-0.10, 40 full-batch Adam distillation steps on 2,048 law sequences ~0.002-0.005, and a target "
        "distilled from the source by a long unrolled optimisation inside a recipe typically ~0.0002-0.0009 (a few harder "
        "instances ~0.0012-0.0019). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (sources "
        "trained the same way from other seeds; >=80% of the reference-feasible ones must pass) and on a wrong-source "
        "control (another instance's source arrays fed to your recipe must NOT pass this instance). Constants valid for "
        "every instance (including token sequences drawn from the public law) may be embedded in the recipe; numbers fitted "
        "to this instance will not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "softmax-attention block above, float64; returns log next-token probabilities per position",
            "candidate": "linear-attention (phi=exp) block built from your recipe's tensors, float64",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 sequences; ONE sequence = ONE unit per model. A sequence is either a list of "
            "1..24 integers in 0..15 (positions 0..L-1) or {\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public practice "
            "sequence k drawn from the input law (disjoint from the grading set). Returns, per model, "
            "{\"next_token_logprobs\": [per sequence: L rows of 16 log-probabilities (natural log, 6 decimals)], "
            "\"tokens\": [the token lists]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_PARAMS, "target": N_PARAMS},
        "sequence_length": T,
        "vocab": V,
        "success_criteria": {"mean_kl_max": GATE_KL, "graded_positions": [0, NG - 1], "grading_sequences": N_GRADE,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


# ----------------------------------------------------------------------------------------------- baselines
SHORT = dict(n=2048, steps=40, lrs=(0.02, 0.03, 0.045), scheds=("const",), inits=((None, 0.7), (2, 0.7), ("key", 1.0)), data_seed=4711)


def copy_init(src, scale):
    P = {k: v.copy() for k, v in src.items()}
    P["Wq"] = src["Wq"] * scale
    P["Wk"] = src["Wk"] * scale
    return P


def short_fit_candidates(src, cfg=None):
    """Mandatory short_fit family: closed-form init (source tensors, q/k rescaled) + 40 FULL-BATCH Adam steps on 2,048
    law sequences labelled by the source, for every (init scale, lr, schedule) in the grid. Returns {name: params}."""
    import torch
    torch.set_num_threads(TORCH_THREADS)
    cfg = dict(SHORT, **(cfg or {}))
    pool = torch.as_tensor(sample_law(cfg["n"], np.random.default_rng(cfg["data_seed"])))
    Ss = {k: torch.tensor(v) for k, v in src.items()}
    with torch.no_grad():
        pt = torch.softmax(_t_logits(Ss, pool, "source"), -1).float()
    out = {}
    for rot, sc in cfg["inits"]:
        for lr in cfg["lrs"]:
            for sched in cfg["scheds"]:
                P0 = copy_init(src, sc) if rot is None else rotated_init(src, rot, sc)
                P = {k: torch.tensor(v, dtype=torch.float32, requires_grad=True) for k, v in P0.items()}
                opt = torch.optim.Adam(P.values(), lr=lr)
                for it in range(cfg["steps"]):
                    if sched == "cos":
                        for gr in opt.param_groups:
                            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / cfg["steps"]))
                    lq = torch.log_softmax(_t_logits(P, pool, "target_fast"), -1)
                    loss = -(pt[:, :NG] * lq[:, :NG]).sum(-1).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                tag = "copy" if rot is None else ("keyaligned" if rot == "key" else f"rot{rot}_")
                out[f"short_fit_{tag}{sc}_lr{lr}_{sched}"] = {k: v.detach().double().numpy().copy() for k, v in P.items()}
    return out


def rotated_init(src, rot, scale):
    """Closed forms used by the reference: source tensors with the q/k projections re-mixed (fixed orthogonal matrix,
    or key-aligned directions) and rescaled."""
    Rq, Rk = qk_init_mats(src, rot)
    P = {k: v.copy() for k, v in src.items()}
    P["Wq"] = src["Wq"] @ Rq * scale
    P["Wk"] = src["Wk"] @ Rk * scale
    return P


def random_feature_init(src, sigma, seed):
    """FAVOR-style closed form: phi(Wq'^T x) with Wq' = Wq R, Wk' = Wk R, R Gaussian (sigma^2 = scale)."""
    R = np.random.default_rng(seed).standard_normal((D, D)) * sigma
    P = {k: v.copy() for k, v in src.items()}
    P["Wq"] = src["Wq"] @ R
    P["Wk"] = src["Wk"] @ R
    return P


def closed_form_baselines(src):
    out = {"uniform_output": {k: np.zeros(s) for k, s in SHAPES.items()},
           "copy_source_tensors": {k: v.copy() for k, v in src.items()}}
    for sc in (0.42, 0.7, 1.0, 1.4):
        out[f"copy_qk_scale_{sc}"] = copy_init(src, sc)
        out[f"rotated_qk_scale_{sc}"] = rotated_init(src, 2, sc)
        out[f"key_aligned_qk_scale_{sc}"] = rotated_init(src, "key", sc)
    for sig in (0.3, 0.42, 0.6):
        out[f"random_features_sigma{sig}"] = random_feature_init(src, sig, 12345)
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
WORKERS = 2
REUSE_SOURCES = False


def reference_recipe(inst=None):
    """The reusable reference recipe (identical for every instance; reads only source[...])."""
    return build_reference_recipe()[0]


def make_instance(iid, seed, workdir, with_reference=True, extra=False, log=None):
    """Train one source; optionally the private grading set, the reference (by running the recipe) and baselines."""
    t0, c0 = time.time(), time.process_time()
    workdir = Path(workdir)
    cached = workdir / f"{iid}/source.npz"
    tries = []
    for rep in range(ADMIT["max_replacements"] + 1):
        s_rep = seed if rep == 0 else C.derive_seed(CELL, "replacement", seed, rep)
        zc = np.load(cached) if (REUSE_SOURCES and cached.exists()) else None          # calibration re-runs only
        if zc is not None and (int(zc["seed"]) if "seed" in zc.files else seed) == s_rep:
            src, st = {k: zc[k].astype(np.float64) for k in SRC_NAMES}, {"reused": True}
        else:
            src, st = train_source(s_rep)
        klb, acc = kl_to_bayes(src, n=512)
        tries.append({"seed": s_rep, "kl_bayes_to_source": klb, "recall_acc": acc})
        if ADMIT["min_kl_bayes"] <= klb <= ADMIT["max_kl_bayes"]:
            break
    else:
        raise RuntimeError(f"{iid}: no admitted source after {len(tries)} seeds")
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", {**src, "seed": np.array(s_rep)})}
    meta = {"seed": seed, "source_seed": s_rep, "teacher": st, "kl_bayes_to_source": klb, "source_recall_acc": acc,
            "admission_tries": tries, "source_train_seconds": round(time.time() - t0, 1)}
    if with_reference:
        tok = sample_law(N_GRADE, np.random.default_rng(C.derive_seed(CELL, "grade", seed))).astype(np.uint8)
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"tok": tok})
        lps = logprobs(src, tok.astype(np.int64), "source")
        meta["kl_uniform"] = float(kl_per_seq(lps, np.full_like(lps, -math.log(V))).mean())
        t1 = time.time()
        ref = C.run_recipe(reference_recipe(), src, SHAPES)
        meta["reference_recipe_seconds"] = round(time.time() - t1, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        per = kl_per_seq(lps, logprobs(ref, tok.astype(np.int64), "target"))
        meta["reference_kl"] = float(per.mean())
        meta["reference_kl_ci95"] = C.boot_ci(per, N_BOOT)
        if extra:   # primary only: a reduced short_fit grid (the full grid is run in calibrate)
            sf = short_fit_candidates(src, dict(lrs=(0.03,), inits=((None, 0.7), (2, 0.7), ("key", 0.7))))
            best = min(sf, key=lambda k: kl_per_seq(lps, logprobs(sf[k], tok.astype(np.int64), "target")).mean())
            files["short_fit"] = C.save_npz(workdir, f"{iid}/short_fit.npz", sf[best])
            meta["short_fit_best_config"] = best
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def _worker_init():
    global TORCH_THREADS
    TORCH_THREADS = 1


def _run_jobs(jobs):
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if WORKERS <= 1:
        return [make_instance(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        futs = [ex.submit(make_instance, *j) for j in jobs]
        return [f.result() for f in futs]


def build_bank(seed, workdir):
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [("primary", C.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True, True)]
    jobs += [(f"fresh{i}", C.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True, False) for i in range(10)]
    jobs += [("wrong", C.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False, False)]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_kl": [r["meta"].get("reference_kl") for r in res[:11]], "gate_kl": GATE_KL,
                            "reference_cfg": REF, "teacher_cfg": TEACH}}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def reference_params(inst):
    return inst.reference()


def baselines(inst):
    out = closed_form_baselines(inst.src)
    if "short_fit" in inst.raw["files"]:
        z = np.load(inst.d / inst.raw["files"]["short_fit"])
        out["short_fit_best_precomputed"] = {k: z[k].astype(np.float64) for k in SHAPES}
    return out


def count_inputs(inst, inputs):
    return len(parse_inputs(inst, inputs))


def forward(inst, model, inputs, params=None):
    return run_model(inst, model, inputs, params)


def calibrate(seeds, workdir, log=print):
    """Train calibration instances; report reference, every baseline incl. the full short_fit grid, wrong-source."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{sd}", C.derive_seed(CELL, "calib", sd), str(workdir), True, False) for sd in seeds])
    rows, insts = [], []
    for sd, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference())
        bl = {}
        cands = dict(closed_form_baselines(inst.src))
        cands.update(short_fit_candidates(inst.src))
        for name, P in cands.items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in ("success", "borderline", "kl", "kl_ci95", "top1_agreement")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        best_sf = min((v["kl"], k) for k, v in bl.items() if k.startswith("short_fit") and "kl" in v)
        best_cf = min((v["kl"], k) for k, v in bl.items() if not k.startswith("short_fit") and "kl" in v)
        row = {"seed": sd, "instance_seed": raw["meta"]["seed"], "kl_bayes_to_source": raw["meta"]["kl_bayes_to_source"],
               "source_recall_acc": raw["meta"]["source_recall_acc"],
               "reference": {k: ref[k] for k in ("success", "borderline", "kl", "kl_ci95", "top1_agreement", "kl_recall_positions")},
               "best_short_fit": best_sf, "best_closed_form": best_cf, "baselines": bl,
               "build_seconds": raw["meta"]["build_seconds"], "build_cpu_seconds": raw["meta"]["build_cpu_seconds"],
               "reference_recipe_seconds": raw["meta"]["reference_recipe_seconds"]}
        log(json.dumps({k: row[k] for k in ("seed", "reference", "best_short_fit", "best_closed_form")}))
        rows.append(row)
        insts.append(inst)
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        rows[i]["wrong_source_reference_kl"] = evaluate(inst, insts[j].reference())["kl"]
        rows[i]["teacher_teacher_kl"] = float(kl_per_seq(inst.grade_lps, logprobs(insts[j].src, inst.grade_tok, "source")).mean())
    summary = {"cell": CELL, "gate_kl": GATE_KL, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(C.plain(summary), indent=1))
    return summary


def baseline_recipes():
    """Baselines written as reusable recipes (for grade_recipe checks; all must fail)."""
    def rec(params):
        return {"format": "weight-transfer-v1", "let": [], "params": params}
    out = {"copy_source_tensors": rec({k: f"source['{k}']" for k in SHAPES}),
           "uniform_output_zeros": rec({k: f"np.zeros(shapes['{k}'])" for k in SHAPES}),
           "copy_qk_scale_0.7": rec({k: (f"source['{k}']*0.7" if k in ("Wq", "Wk") else f"source['{k}']") for k in SHAPES})}
    out["short_unrolled_adam_K40"] = build_reference_recipe(dict(K=40))[0]
    return out
