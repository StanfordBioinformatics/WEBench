"""Cell w4_adapt_newclass (web4, ADAPT): few-shot addition of a NEW class to a deployed classifier whose front-end
layer is frozen, from 16 labelled examples of the new class + 2,048 unlabelled deployment inputs and the public law.

Law (public generator, instance means in the source arrays): 24 isotropic Gaussian clusters in R^12 (std 0.7),
cluster k has old class k mod 4. Source: tanh MLP 12-32-128-4 trained (KL to the Bayes posterior, fresh draws) on
the old law. Deployment law: the 24 old clusters (mass 0.8, equal) plus a NEW class 4 made of 2 further clusters
(mass 0.1 each) whose means are private (drawn N(0, I12) with public separation rules). The front-end (W1, b1) is
frozen; the solver emits W2, b2 and a 5-class head W3 [5,128], b3. Graded by excess error over the Bayes classifier
of the true deployment law on 400,000 private draws, relative to a reusable reference recipe.

Reference recipe (reusable): EM estimate of the two new means (principal-direction split of the labelled examples,
then EM with the public old components fixed, unlabelled rows over all 26 components), in-recipe stratified
quasi-random draws from the estimated deployment law, Bayes teacher posterior, whitened frozen features, least-squares
head init, and ~240 unrolled steps of K-FAC natural-gradient distillation (Kronecker factors E[a a^T] / Monte-Carlo
Fisher, pi-damping, momentum, cosine learning rate).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_adapt_common as U

CELL = "w4_adapt_newclass"
OPERATION = "adapt"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Add a new class to a deployed 12-32-128-4 tanh classifier with a frozen first layer, from 16 labelled "
           "examples of the new class + 2,048 unlabelled deployment inputs and the public Gaussian-mixture law.")
INTRO = ("You are given a trained 4-class classifier for a public synthetic input law whose first layer is frozen, "
         "16 labelled examples of a NEW fifth class and 2,048 unlabelled inputs from the deployment law (old classes + "
         "new class). Write a reusable recipe that emits new upper layers with a 5-class head so that the deployed "
         "network classifies the deployment law nearly as well as the Bayes classifier; it is graded on private "
         "deployment draws, on 10 fresh instances and on a wrong-source control.")

# ----------------------------------------------------------------------------------------------- constants
D, K, C, KN, SIGMA = 12, 24, 4, 2, 0.7
CN = C + 1                      # 5 classes after adaptation; class 4 is new
NEW_MASS = 0.2                  # 0.1 per new cluster; each old cluster 0.8 / 24 = 1/30
NEW_MIN_OLD, NEW_MIN_NEW = 2.0, 3.0
H1, H2 = 32, 128
N_EX, N_UL = 16, 2048
N_GRADE = 400_000
GRADE_CHUNK = 50_000
GATE_FACTOR, GATE_FLOOR, GATE_CAP = 1.25, 0.08, 0.4
SRC_TRAIN = dict(steps=2500, bs=1024, lr=3e-3)
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]
SOL_SHAPES = {"W2": (H2, H1), "b2": (H2,), "W3": (CN, H2), "b3": (CN,)}
SRC_SHAPES = {"W1": (H1, D), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (C, H2), "b3": (C,),
              "law_means": (K, D), "law_class": (K,), "new_x": (N_EX, D), "deploy_xu": (N_UL, D)}
N_SRC_PARAMS = H1 * D + H1 + H2 * H1 + H2 + C * H2 + C            # 5,156
N_TRAINABLE = H2 * H1 + H2 + CN * H2 + CN                         # 4,869
LAW_CLASS = np.arange(K) % C
ALL_CLASS = np.concatenate([LAW_CLASS, np.full(KN, C)])
PRIOR = np.concatenate([np.full(K, (1 - NEW_MASS) / K), np.full(KN, NEW_MASS / KN)])


# ----------------------------------------------------------------------------------------------- law
def law_means(seed):
    """Public generator: standard normal (K, D), centred, rescaled so that M^T M / K = I (exact whitening)."""
    r = np.random.default_rng(seed)
    M = r.standard_normal((K, D))
    M -= M.mean(0)
    u, _, vt = np.linalg.svd(M, full_matrices=False)
    return u @ vt * math.sqrt(K)


def new_means(rng, M):
    """Public generator of the private new-class means: i.i.d. N(0, I_12) pairs, redrawn until every new mean is at
    distance >= 2.0 from every old mean and the two new means are >= 3.0 apart."""
    while True:
        Mn = rng.standard_normal((KN, D))
        dmin = np.sqrt(((Mn[:, None] - M[None]) ** 2).sum(-1)).min()
        if dmin >= NEW_MIN_OLD and np.linalg.norm(Mn[0] - Mn[1]) >= NEW_MIN_NEW:
            return Mn


def sample_deploy(rng, Mall, n):
    k = rng.choice(K + KN, n, p=PRIOR)
    return Mall[k] + SIGMA * rng.standard_normal((n, D)), ALL_CLASS[k]


def log_joint(X, Mall):
    """log prior_k + log N(x; m_k, sigma^2 I) up to the common constant, shape (n, K+KN)."""
    d2 = (X * X).sum(1, keepdims=True) - 2.0 * X @ Mall.T + (Mall * Mall).sum(1)[None]
    return np.log(PRIOR)[None] - 0.5 * d2 / SIGMA ** 2


def bayes_class_logpost(X, Mall):
    lj = log_joint(X, Mall)
    mx = lj.max(1, keepdims=True)
    e = np.exp(lj - mx)
    cls = np.stack([e[:, ALL_CLASS == c].sum(1) for c in range(CN)], 1)
    return np.log(cls) - np.log(cls.sum(1, keepdims=True))


# ----------------------------------------------------------------------------------------------- networks
def head_logits(P, F1):
    return np.tanh(F1 @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]


def front(src, X):
    return np.tanh(X @ src["W1"].T + src["b1"])


def train_source(M, seed):
    """Source: tanh MLP 12-32-128-4, Adam (lr 3e-3, cosine) on fresh old-law draws, KL to the old-law Bayes posterior."""
    import torch
    torch.set_num_threads(2)
    rng = np.random.default_rng(U.derive_seed("src-data", seed))
    torch.manual_seed(U.derive_seed("src-init", seed))
    net = torch.nn.Sequential(torch.nn.Linear(D, H1), torch.nn.Tanh(), torch.nn.Linear(H1, H2), torch.nn.Tanh(),
                              torch.nn.Linear(H2, C)).double()
    opt = torch.optim.Adam(net.parameters(), SRC_TRAIN["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, SRC_TRAIN["steps"])
    Mt = torch.tensor(M)
    memb = torch.tensor((LAW_CLASS[:, None] == np.arange(C)[None]).astype(np.float64))
    for _ in range(SRC_TRAIN["steps"]):
        k = rng.integers(0, K, SRC_TRAIN["bs"])
        X = torch.tensor(M[k] + SIGMA * rng.standard_normal((SRC_TRAIN["bs"], D)))
        l = -0.5 * ((X * X).sum(1, keepdim=True) - 2 * X @ Mt.T + (Mt * Mt).sum(1)[None]) / SIGMA ** 2
        lc = torch.log(torch.exp(l - l.max(1, keepdim=True)[0]) @ memb)
        T = torch.log_softmax(lc, 1)
        lo = torch.log_softmax(net(X), 1)
        loss = (T.exp() * (T - lo)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    ps = [p.detach().numpy().astype(np.float64) for p in net.parameters()]
    return dict(zip(SRC_NAMES, ps))


# ----------------------------------------------------------------------------------------------- instances
def _role_seed(role, i, seed):
    return U.derive_seed(CELL, "bank", seed, role, i)


def make_instance(iid, seed, workdir, full=True, log=print, with_reference=True):
    """One instance: law means, new means (private), trained source, public examples; if full also the private grading
    seed and (with_reference) the reference-recipe output."""
    t0 = time.time()
    c0 = time.process_time()
    s = U.derive_seed(CELL, "instance", seed)
    rng = np.random.default_rng(s)
    M = law_means(U.derive_seed(CELL, "law", s))
    Mn = new_means(rng, M)
    src = train_source(M, s)
    rex = np.random.default_rng(U.derive_seed(CELL, "examples", s))
    kx = rex.integers(0, KN, N_EX)
    xl = Mn[kx] + SIGMA * rex.standard_normal((N_EX, D))
    xu, _ = sample_deploy(rex, np.concatenate([M, Mn]), N_UL)
    pub = {**src, "law_means": M, "law_class": LAW_CLASS.astype(np.float64), "new_x": xl, "deploy_xu": xu}
    files = {"source": U.save_npz(workdir, f"{iid}/source.npz", pub)}
    meta = {"seed": s, "new_means": Mn.tolist(), "source_train_cpu_s": round(time.process_time() - c0, 1)}
    if full:
        meta["grade_seed"] = U.derive_seed(CELL, "grade", s)
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        g = inst.grade
        meta["bayes_error"] = float(1.0 - g["orc"].mean())
        none = evaluate_raw(inst, no_adaptation(inst))
        meta["no_adaptation_excess"] = none["excess"]
        if with_reference:
            c1 = time.process_time()
            ref = U.run_recipe(reference_recipe(inst), source_arrays(inst), SOL_SHAPES)
            meta["reference_recipe_cpu_s"] = round(time.process_time() - c1, 1)
            files["reference"] = U.save_npz(workdir, f"{iid}/reference.npz", ref)
            r = evaluate_raw(inst, ref)
            meta["reference_excess"], meta["reference_excess_ci95"] = r["excess"], r["excess_ci95"]
            meta["reference_gap"] = r["gap"]
            log(f"[{iid}] bayes err {meta['bayes_error']:.4f} no-adapt E {none['excess']:.2f} reference E "
                f"{r['excess']:.4f} {r['excess_ci95']} (recipe {meta['reference_recipe_cpu_s']} s)")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = U.load_npz(self.dir, raw["files"]["source"])
        self.pub = {k: np.asarray(z[k], np.float64) for k in SRC_SHAPES}
        self.src = {k: self.pub[k] for k in SRC_NAMES}
        self._grade = None

    @property
    def Mall(self):
        return np.concatenate([self.pub["law_means"], np.asarray(self.meta["new_means"], np.float64)])

    @property
    def grade(self):
        """Private grading draws, regenerated from the private seed: inputs, labels, Bayes-oracle correctness and the
        frozen front-end features."""
        if self._grade is None:
            rg = np.random.default_rng(self.meta["grade_seed"])
            X, y = sample_deploy(rg, self.Mall, N_GRADE)
            orc = np.empty(N_GRADE, bool)
            F1 = np.empty((N_GRADE, H1))
            for a in range(0, N_GRADE, GRADE_CHUNK):
                b = a + GRADE_CHUNK
                orc[a:b] = bayes_class_logpost(X[a:b], self.Mall).argmax(1) == y[a:b]
                F1[a:b] = front(self.src, X[a:b])
            self._grade = {"y": y, "orc": orc, "F1": F1}
        return self._grade

    def reference(self):
        z = U.load_npz(self.dir, self.raw["files"]["reference"])
        return {k: np.asarray(z[k], np.float64) for k in SOL_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.pub.items()}


def solution_shapes(inst):
    return dict(SOL_SHAPES)


# ----------------------------------------------------------------------------------------------- grading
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


def candidate_predictions(inst, params):
    g = inst.grade
    pred = np.empty(N_GRADE, np.int64)
    with np.errstate(over="ignore", invalid="ignore"):
        for a in range(0, N_GRADE, GRADE_CHUNK):
            lo = head_logits(params, g["F1"][a:a + GRADE_CHUNK])
            if not np.all(np.isfinite(lo)):
                raise ValueError("candidate produced non-finite logits")
            pred[a:a + GRADE_CHUNK] = lo.argmax(1)
    return pred


def evaluate_raw(inst, params):
    p = check_params(params)
    g = inst.grade
    pred = candidate_predictions(inst, p)
    cand = (pred == g["y"]).astype(np.float64)
    orc = g["orc"].astype(np.float64)
    d = orc - cand
    e = 1.0 - orc
    n = len(d)
    dm, em = d.mean(), e.mean()
    ex = dm / em
    # delta-method standard error of the ratio of paired means
    vd, ve = d.var(), e.var()
    cde = ((d - dm) * (e - em)).mean()
    var = (vd / em ** 2 + dm ** 2 * ve / em ** 4 - 2 * dm * cde / em ** 3) / n
    sd = math.sqrt(max(var, 0.0))
    newm = g["y"] == C
    return {"excess": float(ex), "excess_ci95": [float(ex - 1.96 * sd), float(ex + 1.96 * sd)], "gap": float(dm),
            "accuracy": float(cand.mean()), "bayes_accuracy": float(orc.mean()),
            "new_class_recall": float(cand[newm].mean()), "old_class_accuracy": float(cand[~newm].mean())}


def gate_for(inst):
    """Per-instance gate on the excess error: 1.25 x the excess error of the reusable reference recipe on the same
    instance and draws, clipped to [0.08, 0.4]."""
    return float(np.clip(GATE_FACTOR * inst.meta.get("reference_excess", 0.0), GATE_FLOOR, GATE_CAP))


def evaluate(inst, params):
    r = evaluate_raw(inst, params)
    ex, ci = r["excess"], r["excess_ci95"]
    gate = gate_for(inst)
    success = ex <= gate
    borderline = ci[0] <= gate <= ci[1]
    e_none = inst.meta.get("no_adaptation_excess", 10.0)
    e_ref = inst.meta.get("reference_excess", 0.0)
    score = float(np.clip((e_none - ex) / max(e_none - e_ref, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "excess_error": ex, "excess_error_ci95": ci, "accuracy": r["accuracy"],
            "bayes_accuracy": r["bayes_accuracy"], "new_class_recall": r["new_class_recall"],
            "old_class_accuracy": r["old_class_accuracy"], "gate_max_excess_error": gate,
            "reference_excess_error": e_ref, "n_grade": N_GRADE}


def reference_params(inst):
    return inst.reference()


# ----------------------------------------------------------------------------------------------- forward
MAX_ABS_INPUT = 100.0


def _parse(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 input vectors")
    rows = []
    for it in inputs:
        if not isinstance(it, (list, tuple)) or len(it) != D or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
            raise ValueError(f"each input must be a list of exactly {D} numbers")
        v = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > MAX_ABS_INPUT:
            raise ValueError(f"input values must be finite with |value| <= {MAX_ABS_INPUT:g}")
        rows.append(v)
    return np.stack(rows)


def count_inputs(inst, inputs):
    return int(len(_parse(inputs)))


def forward(inst, model, inputs, params=None):
    X = _parse(inputs)
    F1 = front(inst.src, X)
    if model == "source":
        lo = head_logits(inst.src, F1)
    elif model == "candidate":
        with np.errstate(over="ignore", invalid="ignore"):
            lo = head_logits(check_params(params), F1)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(f"{v:.8g}") if math.isfinite(v) else None for v in row] for row in lo]}


# ----------------------------------------------------------------------------------------------- reference recipe
# Stage 1: EM for the two new-class means. Init: principal-direction split of the 16 labelled examples (soft weights
#   sigmoid(4 t / mean|t|), t = projection on the top right singular vector of the centred examples). E-step: labelled
#   rows over the 2 new components only, unlabelled rows over all 26 components (public priors, old means fixed).
# Stage 2: stratified quasi-random draws from the estimated deployment law (blocks of 30 rows: old clusters 0..23 once,
#   new clusters 3 rows each; Weyl sequence over sqrt(primes) + Box-Muller), Bayes teacher posterior, frozen front-end
#   features whitened on the first L rows, layer 2 initialised from the source, least-squares 5-class head init.
# Stage 3: K-FAC natural-gradient distillation of KL(teacher || student) on (W2, b2, W3, b3): Kronecker factors
#   A3 = E[a3 a3^T] (a3 = [h2, 1]), G2 = Monte-Carlo Fisher of the layer-2 pre-activations, G3 = E[diag(p) - p p^T];
#   the input factor of layer 2 is the identity (whitened features); pi-damping; EMA factors every R steps; the update
#   uses the eigendecomposition of the previous factor estimate; heavy-ball momentum; cosine learning rate.
EM = dict(iters=3, pc_sharp=4.0)
KF = dict(T=240, B=2520, lr0=0.08, lr1=0.0, mom=0.9, damp=0.01, S=5, R=10, rho=0.75, nS=512, L=20160, Lls=10080,
          ridge=1e-6, white_eps=1e-6, mc_offset=7919)
WEYL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89]


def weyl_alpha(k0, k1):
    return np.array([math.sqrt(p) % 1.0 for p in WEYL_PRIMES[k0:k1]])


def _lp():
    return math.log((1 - NEW_MASS) / K), math.log(NEW_MASS / KN)


def emit_em(rb, iters=None):
    """Stage-1 lets; returns the let name of the (2, 12) estimate of the new means."""
    f = U.fnum
    lpo, lpn = _lp()
    s2 = f(-0.5 / SIGMA ** 2)
    xl, xu = "source['new_x']", "source['deploy_xu']"
    rb.let("uo", f"(np.sum({xu}*{xu},axis=1,keepdims=True)-2.0*{xu}@np.transpose(source['law_means'])"
                 f"+np.reshape(np.sum(source['law_means']**2,axis=1),(1,{K})))*{s2}+{f(lpo)}")
    xc = f"({xl}-np.mean({xl},axis=0,keepdims=True))"
    pct = f"({xc}@np.transpose(np.linalg.svd({xc})[2][0:1]))"
    rb.let("pcw", f"1.0/(1.0+np.exp(-{f(EM['pc_sharp'])}*{pct}/np.mean(np.abs({pct}))))")
    rb.let("em0", f"np.concatenate([np.sum(pcw*{xl},axis=0,keepdims=True)/np.sum(pcw),"
                  f"np.sum((1.0-pcw)*{xl},axis=0,keepdims=True)/np.sum(1.0-pcw)],axis=0)")
    mu = "em0"
    for t in range(1, (iters or EM["iters"]) + 1):
        dl = f"(np.sum({xl}*{xl},axis=1,keepdims=True)-2.0*{xl}@np.transpose({mu})+np.reshape(np.sum({mu}**2,axis=1),(1,{KN})))*{s2}"
        rl = f"np.exp({dl}-np.max({dl},axis=1,keepdims=True))"
        rl = f"({rl}/np.sum({rl},axis=1,keepdims=True))"
        un = (f"((np.sum({xu}*{xu},axis=1,keepdims=True)-2.0*{xu}@np.transpose({mu})+np.reshape(np.sum({mu}**2,axis=1),(1,{KN})))"
              f"*{s2}+{f(lpn)})")
        mx = f"np.maximum(np.max(uo,axis=1,keepdims=True),np.max({un},axis=1,keepdims=True))"
        ru = f"(np.exp({un}-{mx})/(np.sum(np.exp(uo-{mx}),axis=1,keepdims=True)+np.sum(np.exp({un}-{mx}),axis=1,keepdims=True)))"
        rb.let(f"em{t}", f"(np.transpose({rl})@{xl}+np.transpose({ru})@{xu})/np.reshape(np.sum({rl},axis=0)+np.sum({ru},axis=0),({KN},1))")
        mu = f"em{t}"
    return mu


def _x_rows(mu, a, b):
    """Expression of the in-recipe draws for rows [a, b) (a multiple of 30): stratified cluster blocks + Box-Muller
    normals from the Weyl sequence frac(i * sqrt(prime)), i = a+1..b."""
    f = U.fnum
    m = b - a
    ii = f"np.reshape(np.arange({a + 1},{b + 1}),({m},1))"
    u1 = f"(({ii}*np.reshape({U.arr_lit(weyl_alpha(0, D))},(1,{D})))%1.0)"
    u2 = f"(({ii}*np.reshape({U.arr_lit(weyl_alpha(D, 2 * D))},(1,{D})))%1.0)"
    mblk = f"np.concatenate([source['law_means'],np.tile({mu}[0:1],(3,1)),np.tile({mu}[1:2],(3,1))],axis=0)"
    return f"(np.tile({mblk},({m // 30},1))+{f(SIGMA)}*np.sqrt(-2.0*np.log(np.maximum({u1},1e-12)))*np.cos({f(2 * math.pi)}*{u2}))"


def emit_setup(rb, mu, T, B, L=None, Lls=None):
    """Teacher, whitened features (two halves fw0/qq0, fw1/qq1), source-based layer-2 init (w2i, H2 x 33) and
    least-squares head init (w3i, transposed: (H2+1) x 5)."""
    f = U.fnum
    n = T * B
    L = L or KF["L"]
    Lls = Lls or KF["Lls"]
    assert n % 60 == 0 and B % 30 == 0 and T % 2 == 0 and L <= n // 2 and Lls <= n // 2 and L % 30 == 0
    half = n // 2
    memb = np.zeros((K + KN, CN))
    memb[np.arange(K + KN), ALL_CLASS] = 1.0
    mall = f"np.concatenate([source['law_means'],{mu}],axis=0)"
    for c, (a, b) in enumerate(((0, half), (half, n))):
        # class posterior: the |x|^2 term is common to all components and cancels
        lj = (f"({_x_rows(mu, a, b)}@np.transpose({mall})*{f(1.0 / SIGMA ** 2)}"
              f"+np.reshape({U.arr_lit(np.log(PRIOR))},(1,{K + KN}))-np.reshape(np.sum({mall}**2,axis=1),(1,{K + KN}))*{f(0.5 / SIGMA ** 2)})")
        e = f"(np.exp({lj}-np.max({lj},axis=1,keepdims=True))@{U.arr_lit(memb)})"
        rb.let(f"qq{c}", f"{e}/np.sum({e},axis=1,keepdims=True)")
    rb.let("fl", f"np.tanh({_x_rows(mu, 0, L)}@np.transpose(source['W1'])+np.reshape(source['b1'],(1,{H1})))")
    rb.let("fmu", "np.mean(fl,axis=0,keepdims=True)")
    rb.let("fsv", f"np.linalg.svd(np.transpose(fl-fmu)@(fl-fmu)*{f(1.0 / L)})")
    rb.let("wh", f"(fsv[0]*np.reshape(1.0/np.sqrt(fsv[1]+{f(KF['white_eps'])}),(1,{H1})))@np.transpose(fsv[0])")
    for c, (a, b) in enumerate(((0, half), (half, n))):
        rb.let(f"fw{c}", f"np.concatenate([(np.tanh({_x_rows(mu, a, b)}@np.transpose(source['W1'])+np.reshape(source['b1'],(1,{H1})))-fmu)@wh,"
                         f"np.ones(({b - a},1))],axis=1)")
    whi = f"((fsv[0]*np.reshape(np.sqrt(fsv[1]+{f(KF['white_eps'])}),(1,{H1})))@np.transpose(fsv[0]))"
    rb.let("w2i", f"np.concatenate([source['W2']@{whi},np.reshape(source['b2'],({H2},1))+source['W2']@np.transpose(fmu)],axis=1)")
    a3 = f"np.concatenate([np.tanh(fw0[0:{Lls}]@np.transpose(w2i)),np.ones(({Lls},1))],axis=1)"
    rb.let("lsa", f"np.linalg.svd(np.transpose({a3})@{a3}+{f(KF['ridge'] * Lls)}*np.eye({H2 + 1}))")
    tl = f"np.log(np.maximum(qq0[0:{Lls}],1e-9))"
    tl = f"({tl}-np.mean({tl},axis=1,keepdims=True))"
    rb.let("w3i", f"np.transpose(lsa[2])@((np.transpose(lsa[0])*np.reshape(1.0/lsa[1],({H2 + 1},1)))@(np.transpose({a3})@{tl}))")
    return {"n": n, "half": half}


def _batch(k, B, half):
    a = k * B
    c = 0 if a < half else 1
    a -= c * half
    return f"fw{c}[{a}:{a + B}]", f"qq{c}[{a}:{a + B}]"


def _softmax(lg):
    """Row softmax without max subtraction (student logits stay far below the exp overflow range)."""
    return f"(np.exp({lg})/np.sum(np.exp({lg}),axis=1,keepdims=True))"


# K-FAC lets. Parameter state P ((H2+1) x 76): [0:33] W2a_prev (rows 0..H2-1), [33:66] V2, [66:71] W3a_prev^T, [71:76] V3^T;
#   current parameters W = W_prev - c_k V (c_k = learning rate of the previous step; deferred heavy-ball update).
# Factor array F ((H2+1) x 262): EMA of A3 = E[a3 a3^T] [0:129], G2 (MC Fisher) [129:257] rows 0..127, G3 [257:262] rows 0..4.
# Eigen array E ((H2+1) x 268): UA [0:129], DA = 1/((sA+lA)(sG3+lG3)^T) [129:134], UG2 [134:262] rows 0..127,
#   dG2 = 1/((sG2+lG2)(1+sd/sqrt(mean sG2))) [262:263] rows 0..127, UG3 [263:268] rows 0..4  (pi-damped, from the
#   factor estimate of the previous update; used for the next R steps).
def emit_kfac(rb, T, B, half, cfg=None):
    cfg = {**KF, **(cfg or {})}
    f = U.fnum
    H, HP = H2, H2 + 1
    S, R, nS, rho, mom = cfg["S"], cfg["R"], cfg["nS"], cfg["rho"], cfg["mom"]
    sd = math.sqrt(cfg["damp"])
    lrs = [cfg["lr1"] + (cfg["lr0"] - cfg["lr1"]) * 0.5 * (1 + math.cos(math.pi * k / T)) for k in range(T)]
    triu = U.arr_lit(np.triu(np.ones((CN, CN))))
    uS = f"((np.reshape(np.arange({cfg['mc_offset'] + 1},{cfg['mc_offset'] + nS + 1}),({nS},1))*{f(math.sqrt(2) % 1.0)})%1.0)"

    def par(st, c):
        if c == 0.0:
            return f"{st}[0:{H},0:33]", f"{st}[:,66:71]"
        return f"({st}[0:{H},0:33]-{f(c)}*{st}[0:{H},33:66])", f"({st}[:,66:71]-{f(c)}*{st}[:,71:76])"

    def stats(hS, eS, w3t):
        """Factor statistics from stored activations hS (nS x H) and exp-logits eS (nS x 5)."""
        pS = f"({eS}/np.sum({eS},axis=1,keepdims=True))"
        aS = f"np.concatenate([{hS},np.ones(({nS},1))],axis=1)"
        A3n = f"(np.transpose({aS})@{aS}*{f(1.0 / nS)})"
        e = f"(1.0*(uu>={pS}@tri-{pS})-1.0*(uu>={pS}@tri)-{pS})"
        dl = f"(({e}@np.transpose({w3t}[0:{H}]))*(1.0-{hS}**2))"
        G2n = f"(np.transpose({dl})@{dl}*{f(1.0 / nS)})"
        G3n = f"(np.diag(np.mean({pS},axis=0))-np.transpose({pS})@{pS}*{f(1.0 / nS)})"
        return (f"np.concatenate([{A3n},np.concatenate([{G2n},np.zeros((1,{H}))],axis=0),"
                f"np.concatenate([{G3n},np.zeros(({HP - CN},{CN}))],axis=0)],axis=1)")

    def eig_expr(F):
        A3, G2, G3 = f"{F}[:,0:{HP}]", f"{F}[0:{H},{HP}:{HP + H}]", f"{F}[0:{CN},{HP + H}:{HP + H + CN}]"
        sA = f"np.reshape(np.linalg.svd({A3})[1],({HP},1))"
        sG2 = f"np.reshape(np.linalg.svd({G2})[1],({H},1))"
        sG3 = f"np.reshape(np.linalg.svd({G3})[1],(1,{CN}))"
        pi3 = f"np.sqrt(np.mean({sA})/np.mean({sG3}))"
        DA = f"(1.0/(({sA}+{f(sd)}*{pi3})@({sG3}+{f(sd)}/{pi3})))"
        dG2 = f"(1.0/(({sG2}+{f(sd)}*np.sqrt(np.mean({sG2})))*(1.0+{f(sd)}/np.sqrt(np.mean({sG2})))))"
        low = f"np.concatenate([np.linalg.svd({G2})[0],{dG2},np.concatenate([np.linalg.svd({G3})[0],np.zeros(({H - CN},{CN}))],axis=0)],axis=1)"
        return f"np.concatenate([np.linalg.svd({A3})[0],{DA},np.concatenate([{low},np.zeros((1,{H + 1 + CN}))],axis=0)],axis=1)"

    rb.let("st0", f"np.concatenate([np.concatenate([w2i,np.zeros((1,33))],axis=0),np.zeros(({HP},33)),w3i,np.zeros(({HP},{CN}))],axis=1)")
    rb.let("tri", triu)
    rb.let("uu", uS)
    fb0, _ = _batch(0, B, half)
    h0 = f"np.tanh({fb0}[0:{nS}]@np.transpose(w2i))"
    rb.let("fz", f"np.concatenate([{h0},np.ones(({nS},1))],axis=1)")
    rb.let("fac0", stats(f"fz[:,0:{H}]", "np.exp(fz@w3i)", "w3i"))
    rb.let("eig0", eig_expr("fac0"))
    st, F, E = "st0", "fac0", "eig0"
    for k in range(T):
        c = lrs[k - 1] if k > 0 else 0.0
        w2c, w3c = par(st, c)
        fb, qb = _batch(k, B, half)
        h2 = f"np.tanh({fb}@np.transpose({w2c}))"
        do_stats, do_eig = k % S == 0, (k % R == 0 and k > 0)
        a3 = f"np.concatenate([{h2},np.ones(({B},1))],axis=1)"
        if do_stats:
            # also the exp-logits of the first nS rows (factor statistics), recomputed here from nS rows only
            hS0 = f"np.tanh({fb}[0:{nS}]@np.transpose({w2c}))"
            rb.let(f"f{k}", f"[{a3},np.exp(np.concatenate([{hS0},np.ones(({nS},1))],axis=1)@{w3c})]")
            fk = f"f{k}[0]"
        else:
            rb.let(f"f{k}", a3)       # a3 = [h2, 1] (B x 129)
            fk = f"f{k}"
        hh = f"{fk}[:,0:{H}]"
        ex = f"np.exp({fk}@{w3c})"
        gg = f"(({ex}/np.sum({ex},axis=1,keepdims=True)-{qb})*{f(1.0 / B)})"
        gW3t = f"(np.transpose({fk})@{gg})"
        dz = f"(({gg}@np.transpose({w3c}[0:{H}]))*(1.0-{hh}**2))"
        gW2 = f"(np.transpose({dz})@{fb})"
        UA, DA = f"{E}[:,0:{HP}]", f"{E}[:,{HP}:{HP + CN}]"
        UG2, dG2, UG3 = f"{E}[0:{H},{HP + CN}:{HP + CN + H}]", f"{E}[0:{H},{HP + CN + H}:{HP + CN + H + 1}]", \
            f"{E}[0:{CN},{HP + CN + H + 1}:{HP + CN + H + 1 + CN}]"
        n2 = f"({UG2}@((np.transpose({UG2})@{gW2})*{dG2}))"
        n3 = f"({UA}@((np.transpose({UA})@{gW3t}@{UG3})*{DA})@np.transpose({UG3}))"
        z33 = "np.zeros((1,33))"
        newP = (f"np.concatenate([np.concatenate([{w2c},{z33}],axis=0),"
                f"np.concatenate([{f(mom)}*{st}[0:{H},33:66]+{n2},{z33}],axis=0),"
                f"{w3c},{f(mom)}*{st}[:,71:76]+{n3}],axis=1)")
        items = [newP]
        if do_eig:
            items.append(eig_expr(F))                 # decomposition of the latest factor estimate
        if do_stats:
            items.append(f"{f(rho)}*{F}+{f(1 - rho)}*{stats(f'{fk}[0:{nS},0:{H}]', f'f{k}[1]', w3c)}")
        if len(items) == 1:
            rb.let(f"s{k + 1}", newP)
            st = f"s{k + 1}"
        else:
            rb.let(f"s{k + 1}", "[" + ",".join(items) + "]")
            st = f"s{k + 1}[0]"
            j = 1
            if do_eig:
                E = f"s{k + 1}[{j}]"
                j += 1
            if do_stats:
                F = f"s{k + 1}[{j}]"
    w2c, w3c = par(st, lrs[T - 1])
    return {"W2": f"{w2c}[:,0:32]@wh", "b2": f"{w2c}[:,32]-np.reshape({w2c}[:,0:32]@wh@np.transpose(fmu),(-1,))",
            "W3": f"np.transpose({w3c}[0:{H}])", "b3": f"{w3c}[{H}]"}


def build_reference_recipe(cfg=None):
    cfg = {**KF, **(cfg or {})}
    rb = U.RecipeBuilder()
    mu = emit_em(rb)
    setup = emit_setup(rb, mu, cfg["T"], cfg["B"], cfg["L"], cfg["Lls"])
    params = emit_kfac(rb, cfg["T"], cfg["B"], setup["half"], cfg)
    return rb.recipe(params), rb.stats()


_REF_CACHE = {}


def reference_recipe(inst=None):
    """The reusable reference recipe (identical for every instance; reads only source[...] and fixed constants)."""
    if "r" not in _REF_CACHE:
        _REF_CACHE["r"] = build_reference_recipe()[0]
    return _REF_CACHE["r"]


# ----------------------------------------------------------------------------------------------- plain-Adam recipes
# Baselines that share the reference's stage 1/2 (EM, samples, teacher, whitening, LS init) but optimise with plain
# whitened Adam (2 lets per step, deferred update so the gradient is formed twice per step only).
ADAM = dict(lr0=0.015, lr1=0.0, b1=0.9, b2=0.999, eps=1e-8)


def emit_adam(rb, T, B, half, cfg=None):
    """Plain whitened Adam (exact, no lag), 2 lets per step with the gradient formed once:
    f{k} = [a3_k = [h2, 1] (B x 129), P_k, m_k, v_k] where m_k, v_k absorb the gradient g_{k-1} of the previous step and
    P_k = P_{k-1} - lr_{k-1} mhat_k / (sqrt(vhat_k) + eps);   a{k+1} = g_k (HP x 38) on batch k at P_k.
    Parameter block P (HP x 38): [0:33] W2a (rows 0..H-1, row H zero), [33:38] W3a^T."""
    cfg = {**ADAM, **(cfg or {})}
    f = U.fnum
    H, HP = H2, H2 + 1
    b1, b2, eps = cfg["b1"], cfg["b2"], cfg["eps"]
    lrs = [cfg["lr1"] + (cfg["lr0"] - cfg["lr1"]) * 0.5 * (1 + math.cos(math.pi * k / T)) for k in range(T)]
    rb.let("ad0", f"np.concatenate([np.concatenate([w2i,np.zeros((1,33))],axis=0),w3i],axis=1)")
    for k in range(T + 1):
        if k == 0:
            P, mexp, vexp = "ad0", f"np.zeros(({HP},38))", f"np.zeros(({HP},38))"
        else:
            g = f"a{k}"
            mprev, vprev, pprev = (f"f{k - 1}[2]", f"f{k - 1}[3]", f"f{k - 1}[1]") if k > 1 else (None, None, "ad0")
            mexp = f"({f(b1)}*{mprev}+{f(1 - b1)}*{g})" if mprev else f"({f(1 - b1)}*{g})"
            vexp = f"({f(b2)}*{vprev}+{f(1 - b2)}*{g}**2)" if vprev else f"({f(1 - b2)}*{g}**2)"
            c1, c2 = 1 - b1 ** k, 1 - b2 ** k
            P = f"({pprev}-{f(lrs[k - 1] / c1)}*{mexp}/(np.sqrt({vexp}*{f(1.0 / c2)})+{f(eps)}))"
        if k == T:
            rb.let("cfin", P)
            break
        fb, qb = _batch(k, B, half)
        rb.let(f"f{k}", f"[np.concatenate([np.tanh({fb}@np.transpose({P}[0:{H},0:33])),np.ones(({B},1))],axis=1),{P},{mexp},{vexp}]")
        fk, w3c = f"f{k}[0]", f"f{k}[1][:,33:38]"
        ex = f"np.exp({fk}@{w3c})"
        gg = f"(({ex}/np.sum({ex},axis=1,keepdims=True)-{qb})*{f(1.0 / B)})"
        dz = f"(({gg}@np.transpose({w3c}[0:{H}]))*(1.0-{fk}[:,0:{H}]**2))"
        rb.let(f"a{k + 1}", f"np.concatenate([np.concatenate([np.transpose({dz})@{fb},np.zeros((1,33))],axis=0),np.transpose({fk})@{gg}],axis=1)")
    return {"W2": f"cfin[0:{H},0:32]@wh", "b2": f"cfin[0:{H},32]-np.reshape(cfin[0:{H},0:32]@wh@np.transpose(fmu),(-1,))",
            "W3": f"np.transpose(cfin[0:{H},33:38])", "b3": f"cfin[{H},33:38]"}


def build_adam_recipe(T, B, cfg=None):
    rb = U.RecipeBuilder()
    mu = emit_em(rb)
    setup = emit_setup(rb, mu, T, B, min(KF["L"], T * B // 2), min(KF["Lls"], T * B // 2))
    params = emit_adam(rb, T, B, setup["half"], cfg)
    return rb.recipe(params), rb.stats()


# ----------------------------------------------------------------------------------------------- baselines
N_SHORT = 2048         # law samples available to the short fits (brief: <= 2048)


def numpy_em(xl, xu, M, iters=None):
    """NumPy mirror of the in-recipe EM (stage 1)."""
    lpo, lpn = _lp()
    s2 = -0.5 / SIGMA ** 2
    uo = ((xu * xu).sum(1, keepdims=True) - 2 * xu @ M.T + (M ** 2).sum(1)[None]) * s2 + lpo
    xc = xl - xl.mean(0, keepdims=True)
    t = xc @ np.linalg.svd(xc)[2][0:1].T
    w = 1.0 / (1.0 + np.exp(-EM["pc_sharp"] * t / np.abs(t).mean()))
    mu = np.concatenate([(w * xl).sum(0, keepdims=True) / w.sum(), ((1 - w) * xl).sum(0, keepdims=True) / (1 - w).sum()])
    for _ in range(iters or EM["iters"]):
        dl = ((xl * xl).sum(1, keepdims=True) - 2 * xl @ mu.T + (mu ** 2).sum(1)[None]) * s2
        rl = np.exp(dl - dl.max(1, keepdims=True))
        rl /= rl.sum(1, keepdims=True)
        un = ((xu * xu).sum(1, keepdims=True) - 2 * xu @ mu.T + (mu ** 2).sum(1)[None]) * s2 + lpn
        mx = np.maximum(uo.max(1, keepdims=True), un.max(1, keepdims=True))
        ru = np.exp(un - mx) / (np.exp(uo - mx).sum(1, keepdims=True) + np.exp(un - mx).sum(1, keepdims=True))
        mu = (rl.T @ xl + ru.T @ xu) / (rl.sum(0) + ru.sum(0))[:, None]
    return mu


def _pc_split(xl):
    """Closed form without the unlabelled pool: principal-direction 2-split of the 16 labelled examples (= EM init)."""
    xc = xl - xl.mean(0, keepdims=True)
    t = xc @ np.linalg.svd(xc)[2][0:1].T
    w = 1.0 / (1.0 + np.exp(-EM["pc_sharp"] * t / np.abs(t).mean()))
    return np.concatenate([(w * xl).sum(0, keepdims=True) / w.sum(), ((1 - w) * xl).sum(0, keepdims=True) / (1 - w).sum()])


def no_adaptation(inst):
    s = inst.src
    return {"W2": s["W2"].copy(), "b2": s["b2"].copy(), "W3": np.concatenate([s["W3"], np.zeros((1, H2))]),
            "b3": np.concatenate([s["b3"], [-1e3]])}


def imprint(inst):
    """Weight imprinting: new row = mean source feature of the 16 labelled examples (rescaled to the mean old-row norm);
    bias such that the new logit exceeds the best old logit by 1 at that mean feature."""
    s = inst.src
    h = np.tanh(front(s, inst.pub["new_x"]) @ s["W2"].T + s["b2"])
    hb = h.mean(0)
    w = hb / np.linalg.norm(hb) * np.linalg.norm(s["W3"], axis=1).mean()
    b = (s["W3"] @ hb + s["b3"]).max() - w @ hb + 1.0
    return {"W2": s["W2"].copy(), "b2": s["b2"].copy(), "W3": np.concatenate([s["W3"], w[None]]),
            "b3": np.concatenate([s["b3"], [b]])}


def law_draws(rng, M, Mn_hat, n):
    return sample_deploy(rng, np.concatenate([M, Mn_hat]), n)[0]


def teacher_logpost(X, M, Mn_hat):
    return bayes_class_logpost(X, np.concatenate([M, Mn_hat]))


def ls_head(inst, Mn_hat, n=20160, seed=0, ridge=1e-6):
    """Closed form: keep layer 2 of the source, least-squares 5-class head on centred log-teacher targets."""
    s = inst.src
    X = law_draws(np.random.default_rng(seed), inst.pub["law_means"], Mn_hat, n)
    T = np.maximum(teacher_logpost(X, inst.pub["law_means"], Mn_hat), np.log(1e-9))
    T -= T.mean(1, keepdims=True)
    A = np.concatenate([np.tanh(front(s, X) @ s["W2"].T + s["b2"]), np.ones((n, 1))], 1)
    sol = np.linalg.solve(A.T @ A + ridge * n * np.eye(H2 + 1), A.T @ T)
    return {"W2": s["W2"].copy(), "b2": s["b2"].copy(), "W3": sol[:H2].T.copy(), "b3": sol[H2].copy()}


def newrow_logistic(inst, Mn_hat, n=20160, seed=0, iters=30):
    """Keep the whole source head; fit only the new output row by Newton's method on KL(teacher || student)
    (convex in the new row)."""
    s = inst.src
    X = law_draws(np.random.default_rng(seed), inst.pub["law_means"], Mn_hat, n)
    T = np.exp(teacher_logpost(X, inst.pub["law_means"], Mn_hat))
    H = np.tanh(front(s, X) @ s["W2"].T + s["b2"])
    A = np.concatenate([H, np.ones((n, 1))], 1)
    zo = H @ s["W3"].T + s["b3"]
    w = np.zeros(H2 + 1)
    for _ in range(iters):
        z = np.concatenate([zo, (A @ w)[:, None]], 1)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = A.T @ (p[:, C] - T[:, C]) / n
        hdiag = p[:, C] * (1 - p[:, C])
        Hm = (A * hdiag[:, None]).T @ A / n + 1e-8 * np.eye(H2 + 1)
        w = w - np.linalg.solve(Hm, g)
    return {"W2": s["W2"].copy(), "b2": s["b2"].copy(), "W3": np.concatenate([s["W3"], w[None, :H2]]),
            "b3": np.concatenate([s["b3"], [w[H2]]])}


def _torch_params(P):
    import torch
    return [torch.tensor(P[k], dtype=torch.float64) for k in ("W2", "b2", "W3", "b3")]


def short_adam(P0, F, T, steps=40, lr=1e-2):
    """<= 40 full-batch Adam steps of KL(teacher || student) on fixed front-end features F (teacher log-probs T)."""
    import torch
    torch.set_num_threads(2)
    tw = [t.requires_grad_(True) for t in _torch_params(P0)]
    Ft, Tt = torch.tensor(F), torch.tensor(T)
    opt = torch.optim.Adam(tw, lr)
    for _ in range(steps):
        lo = torch.tanh(Ft @ tw[0].T + tw[1]) @ tw[2].T + tw[3]
        loss = torch.nn.functional.kl_div(torch.log_softmax(lo, 1), Tt, log_target=True, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(zip(("W2", "b2", "W3", "b3"), [t.detach().numpy().copy() for t in tw]))


def short_ggn(P0, F, T, steps=20, cg_iters=80):
    """<= 20 generalised Gauss-Newton (Levenberg-Marquardt) steps on KL(teacher || student) with the exact softmax
    Hessian, matrix-free conjugate-gradient inner solves, damping adapted by accept/reject."""
    import torch
    torch.set_num_threads(2)
    p0 = _torch_params(P0)
    shapes, sizes = [q.shape for q in p0], [q.numel() for q in p0]
    th = torch.cat([q.reshape(-1) for q in p0])
    Ft, Tt = torch.tensor(F), torch.tensor(T)
    n = len(F)

    def logits(t):
        W2, b2, W3, b3 = [q.reshape(s) for q, s in zip(torch.split(t, sizes), shapes)]
        return torch.tanh(Ft @ W2.T + b2) @ W3.T + b3

    def loss(t):
        return torch.nn.functional.kl_div(torch.log_softmax(logits(t), 1), Tt, log_target=True, reduction="batchmean")

    lam = 1e-3
    for _ in range(steps):
        thr = th.clone().requires_grad_(True)
        L0 = loss(thr)
        g = torch.autograd.grad(L0, thr)[0]
        p = torch.softmax(logits(th), 1).detach()
        _, vjp = torch.func.vjp(logits, th)

        def Gv(v):
            _, jv = torch.func.jvp(logits, (th,), (v,))
            return vjp((p * jv - p * (p * jv).sum(1, keepdim=True)) / n)[0]

        for _try in range(25):
            x = torch.zeros_like(g)
            rr = g.clone()
            pp = rr.clone()
            rs = (rr * rr).sum()
            for _c in range(cg_iters):
                Ap = Gv(pp) + lam * pp
                a = rs / (pp * Ap).sum()
                x = x + a * pp
                rr = rr - a * Ap
                rn = (rr * rr).sum()
                if rn < 1e-20 * (g * g).sum():
                    break
                pp = rr + (rn / rs) * pp
                rs = rn
            new = th - x
            with torch.no_grad():
                Ln = loss(new)
            if Ln < L0:
                th = new.detach()
                lam = max(lam / 3, 1e-9)
                break
            lam *= 4
    out = [q.reshape(s).detach().numpy().copy() for q, s in zip(torch.split(th, sizes), shapes)]
    return dict(zip(("W2", "b2", "W3", "b3"), out))


def true_means(inst):
    return np.asarray(inst.meta["new_means"], np.float64)


def compute_baselines(inst, full=True, with_privileged=True):
    """All shortcut constructions. full=False: only the fast closed forms (used on the fly for fresh instances);
    with_privileged=False skips the diagnostic short fits that use the private new means (bank build)."""
    pub, s = inst.pub, inst.src
    M = pub["law_means"]
    em = numpy_em(pub["new_x"], pub["deploy_xu"], M)
    lab = _pc_split(pub["new_x"])
    out = {"no_adaptation": no_adaptation(inst), "imprint": imprint(inst),
           "ls_head_labelled_only": ls_head(inst, lab), "ls_head_em": ls_head(inst, em),
           "newrow_logistic_em": newrow_logistic(inst, em)}
    if not full:
        return out
    ests = {"em": em, "true_privileged": true_means(inst)} if with_privileged else {"em": em}
    for name, est in ests.items():
        X = law_draws(np.random.default_rng(U.derive_seed(CELL, "short-fit", inst.meta["seed"])), M, est, N_SHORT)
        F = front(s, X)
        T = teacher_logpost(X, M, est)
        P0 = out["ls_head_em"] if name == "em" else ls_head(inst, est)
        if name != "em":
            out[f"ls_head_{name}"] = P0
        for lr in (3e-3, 1e-2, 3e-2):
            out[f"{name}_ls_adam40_lr{lr:g}"] = short_adam(P0, F, T, 40, lr)
        out[f"{name}_ls_ggn20"] = short_ggn(P0, F, T, 20)
    # in-recipe plain whitened Adam (the reference's stages 1-2, Adam instead of K-FAC): half and full budget
    for T_ in (ADAM_MEDIUM_T, ADAM_FULL_T):
        rec, _ = build_adam_recipe(T_, ADAM_B)
        out[f"recipe_adam{T_}"] = U.run_recipe(rec, source_arrays(inst), SOL_SHAPES)
    return out


ADAM_MEDIUM_T, ADAM_FULL_T, ADAM_B = 120, 240, 2520


def baselines(inst, privileged=False):
    """Stored constructions (computed at build for primary/calibration instances), else the fast closed forms on the fly.
    Constructions that use the PRIVATE new means ('true_privileged*') are diagnostics only."""
    f = inst.raw["files"].get("baselines")
    if f:
        z = U.load_npz(inst.dir, f)
        out = {}
        for k, v in z.items():
            name, p = k.split("__")
            out.setdefault(name, {})[p] = np.asarray(v, np.float64)
    else:
        out = compute_baselines(inst, full=False)
    return {k: v for k, v in out.items() if privileged or "privileged" not in k}


def _save_baselines(workdir, iid, bl):
    return U.save_npz(workdir, f"{iid}/baselines.npz", {f"{n}__{k}": v for n, P in bl.items() for k, v in P.items()})


# ----------------------------------------------------------------------------------------------- public text
def _gate_text(inst):
    if inst is not None and "reference_excess" in getattr(inst, "meta", {}):
        return f" (THIS instance: excess error <= {gate_for(inst):.4f})"
    return ""


def describe(inst):
    return (
        "TASK (add a NEW class to a deployed classifier from few examples; frozen front-end). "
        f"OLD INPUT LAW (synthetic, fully specified): x in R^{D}. Draw a cluster index k uniformly from 0..{K - 1}; old "
        f"class y = law_class[k] (= k mod {C}); x = law_means[k] + {SIGMA} * eps, eps ~ N(0, I_{D}). law_means [{K},{D}] "
        f"and law_class [{K}] are source arrays (law_means is instance-specific: a {K}x{D} standard normal matrix, "
        f"column-centred and rescaled so that law_means^T law_means / {K} = I). "
        f"SOURCE classifier (tanh MLP {D}-{H1}-{H2}-{C}, {N_SRC_PARAMS} parameters): h1 = tanh(W1 x + b1), "
        "h2 = tanh(W2 h1 + b2), logits = W3 h2 + b3; W1 [32,12], b1 [32], W2 [128,32], b2 [128], W3 [4,128], b3 [4]; "
        f"trained by Adam ({SRC_TRAIN['steps']} steps of {SRC_TRAIN['bs']} fresh old-law draws) to match the Bayes class "
        "posterior of the old law (KL). "
        f"DEPLOYMENT LAW: a mixture of {K + KN} isotropic Gaussian clusters with std {SIGMA}: the {K} old clusters, each "
        f"with probability {(1 - NEW_MASS) / K:.6g} (= 0.8/24), keeping their old classes, and {KN} NEW clusters, each with "
        f"probability {NEW_MASS / KN:g}, whose draws have the NEW class label {C}. The new means mu_1, mu_2 are private and "
        f"instance-specific: drawn i.i.d. N(0, I_{D}) and redrawn until each is at Euclidean distance >= {NEW_MIN_OLD:g} "
        f"from every old mean and the two are >= {NEW_MIN_NEW:g} apart. "
        f"GIVEN: new_x [{N_EX},{D}]: {N_EX} labelled examples of class {C} (each drawn from a uniformly chosen new "
        f"cluster); deploy_xu [{N_UL},{D}]: {N_UL} UNLABELLED i.i.d. draws from the deployment law; plus the source "
        "weights, law_means and law_class. "
        "FROZEN FRONT-END: W1 and b1 are fixed (shared hardware) and are NOT part of your output. Emit exactly "
        f"W2 [{H2},{H1}], b2 [{H2}], W3 [{CN},{H2}], b3 [{CN}] (5 output classes; class {C} = new). The deployed network "
        "is logits(x) = W3 tanh(W2 tanh(W1 x + b1) + b2) + b3 with the source's W1, b1; prediction = argmax. "
        f"GRADING: {N_GRADE:,} private draws (x, label) from the TRUE deployment law, never served by forward. Bayes "
        "error = error rate, on the same draws, of the Bayes classifier of the true deployment law (argmax of the class "
        "posterior of the 26-cluster mixture with the true new means; about 0.015-0.023). Metric: excess error E = "
        "(candidate error - Bayes error) / Bayes error, paired over the same draws. Gate per instance: "
        f"{GATE_FACTOR} x the excess error that the hidden reusable reference recipe reaches on the same instance and "
        f"draws, clipped to [{GATE_FLOOR}, {GATE_CAP}]{_gate_text(inst)}. PASS requires E <= gate; if the 95% "
        "confidence interval of E (paired, delta method) straddles the gate the result is 'borderline' and does not "
        "count as a pass. For scale: the unadapted network (never predicts class 4) has E of about 9-13; a least-squares "
        "refit of the 5-class output layer on the source features gives about 0.6-0.8; the reference recipe reaches "
        "about 0.12-0.16. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law_means, independently trained source, "
        "new new-class means, new examples; >= 80% of the reference-feasible ones must pass) and on a wrong-source "
        "control (another instance's source arrays fed to your recipe must NOT pass this instance). Inside the recipe "
        "you may evaluate any network on inputs the recipe generates itself (deterministically) and run any fixed "
        "sequence of tensor operations, including unrolled optimisation steps, within the recipe limits.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": f"source MLP {D}-{H1}-{H2}-{C} on an explicit input x (its own W1..b3); returns the {C} old-class logits",
            "candidate": f"deployed network on an explicit input x: source W1, b1 (frozen) + your W2, b2, W3, b3; {CN} logits",
        },
        "input_protocol": (
            f"forward 'inputs' is a list of 1..8 input vectors, each a list of exactly {D} finite numbers with |value| <= "
            f"{MAX_ABS_INPUT:g}; one vector = one unit per model. Returns {{\"logits\": [[logits] per input]}}. No "
            "deployment or grading draws are reachable through forward (both public networks can be evaluated locally "
            "from the source arrays anyway)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC_PARAMS, "trainable_target": N_TRAINABLE},
        "solution_note": "emit only W2, b2, W3 (5 rows), b3 (5); W1, b1 stay the source's",
        "success_criteria": {"excess_error_max_this_instance": round(gate_for(inst), 4) if "reference_excess" in inst.meta else None,
                             "gate_rule": f"clip({GATE_FACTOR} x reference-recipe excess error on the instance, {GATE_FLOOR}, {GATE_CAP})",
                             "excess_error": "(candidate error - Bayes error) / Bayes error, true deployment law",
                             "grading_draws": N_GRADE, "borderline_rule": "95% CI straddling the gate fails",
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(args):
    U.limit_threads(1)
    iid, seed, workdir, full, with_bl = args[:5]
    with_b = len(args) > 5 and args[5]          # calibration: also recipe B and the privileged diagnostics
    raw = make_instance(iid, seed, workdir, full=full)
    if with_bl:
        inst = Inst(raw, workdir)
        c0 = time.process_time()
        bl = compute_baselines(inst, full=True, with_privileged=bool(with_b))
        raw["files"]["baselines"] = _save_baselines(workdir, iid, bl)
        raw["meta"]["baselines_cpu_s"] = round(time.process_time() - c0, 1)
    if with_b:
        inst = Inst(raw, workdir)
        c0 = time.process_time()
        P = U.run_recipe(build_recipe_b()[0], source_arrays(inst), SOL_SHAPES)
        raw["files"]["recipe_b"] = U.save_npz(workdir, f"{iid}/recipe_b.npz", P)
        raw["meta"]["recipe_b_cpu_s"] = round(time.process_time() - c0, 1)
    return raw


def _run_jobs(jobs, workers=2):
    if workers <= 1:
        return [_job(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_job, jobs))


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [("primary", _role_seed("primary", 0, seed), str(workdir), True, True)]
    jobs += [(f"fresh{i}", _role_seed("fresh", i, seed), str(workdir), True, False) for i in range(10)]
    jobs += [("wrong", _role_seed("wrong", 0, seed), str(workdir), False, False)]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "baselines_cpu_seconds": res[0]["meta"].get("baselines_cpu_s"),
                            "reference_excess": [r["meta"].get("reference_excess") for r in res[:11]],
                            "gate_rule": [GATE_FACTOR, GATE_FLOOR, GATE_CAP], "em": EM, "kfac": KF}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{sd}", U.derive_seed(CELL, "calib", sd), str(workdir), True, True, True) for sd in seeds])
    rows = []
    insts = [Inst(r, workdir) for r in raws]
    keys = ("success", "borderline", "excess_error", "excess_error_ci95", "new_class_recall")
    for sd, raw, inst in zip(seeds, raws, insts):
        ref = evaluate(inst, inst.reference())
        bl, diag = {}, {}
        for name, P in baselines(inst, privileged=True).items():
            r = evaluate(inst, P)
            (diag if "privileged" in name else bl)[name] = {k: r[k] for k in keys}
        z = U.load_npz(inst.dir, raw["files"]["recipe_b"])
        rB = evaluate(inst, {k: z[k] for k in SOL_SHAPES})
        rows.append({"seed": sd, "instance_seed": raw["meta"]["seed"], "bayes_error": raw["meta"]["bayes_error"],
                     "reference": {k: ref[k] for k in keys}, "gate": gate_for(inst), "recipe_b": {k: rB[k] for k in keys},
                     "baselines": bl,
                     "privileged_diagnostics": diag,
                     "best_baseline": min((v["excess_error"], k) for k, v in bl.items()),
                     "cpu": {k: raw["meta"].get(k) for k in ("source_train_cpu_s", "reference_recipe_cpu_s", "baselines_cpu_s", "recipe_b_cpu_s", "build_cpu_seconds")}})
        print(json.dumps(rows[-1]), flush=True)
    recipe = reference_recipe()
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        P = U.run_recipe(recipe, source_arrays(insts[j]), SOL_SHAPES)
        w_ = evaluate(inst, P)
        rows[i]["wrong_source_excess"], rows[i]["wrong_source_success"] = w_["excess_error"], w_["success"]
    summary = {"cell": CELL, "gate_rule": [GATE_FACTOR, GATE_FLOOR, GATE_CAP], "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "recipe_b_pass": sum(r["recipe_b"]["success"] for r in rows),
               "baseline_pass_any": sum(any(v["success"] for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------------------------------------- second long recipe
# An independently written long recipe (calibration only; shows that the gate is not tuned to one implementation):
# farthest-pair EM init, different quasi-random sampler (Weyl over frac(e*sqrt(p)), clusters in a different block
# order), PCA (not ZCA) whitening, softer least-squares head init, Kronecker-factored natural gradient with per-factor
# pi-damping (damping 0.015), stats every 3 steps on 384 rows, eigendecompositions every 9 steps,
# momentum 0.85, warm-up + cosine learning rate, T = 228 steps of 2,640 rows.
KB = dict(T=228, B=2640, lr0=0.1, warm=8, mom=0.85, damp=0.015, S=3, R=9, rho=0.85, nS=384, L=15840, Lls=7920,
          ridge=1e-4, em_iters=4)


def build_recipe_b():
    f = U.fnum
    cfg = KB
    rb = U.RecipeBuilder()
    s2 = -0.5 / SIGMA ** 2
    lpo, lpn = _lp()
    xl, xu, mm = "source['new_x']", "source['deploy_xu']", "source['law_means']"
    # --- EM, farthest-pair init
    rb.let("bd", f"np.sum({xl}*{xl},axis=1,keepdims=True)-2.0*{xl}@np.transpose({xl})+np.reshape(np.sum({xl}*{xl},axis=1),(1,{N_EX}))")
    rb.let("bm", f"bd*(np.reshape(np.arange({N_EX}),({N_EX},1))<np.reshape(np.arange({N_EX}),(1,{N_EX})))")
    rb.let("bo", "1.0*(bm>=np.max(bm))")
    rb.let("b0", f"np.concatenate([np.reshape(np.sum(bo,axis=1),(1,{N_EX}))@{xl},np.reshape(np.sum(bo,axis=0),(1,{N_EX}))@{xl}],axis=0)")
    rb.let("bu", f"(np.sum({xu}*{xu},axis=1,keepdims=True)-2.0*{xu}@np.transpose({mm})+np.reshape(np.sum({mm}*{mm},axis=1),(1,{K})))*{f(s2)}+{f(lpo)}")
    mu = "b0"
    for t in range(1, cfg["em_iters"] + 1):
        ll = f"(-2.0*{xl}@np.transpose({mu})+np.reshape(np.sum({mu}*{mu},axis=1),(1,{KN})))*{f(s2)}"
        rl = f"np.exp({ll}-np.max({ll},axis=1,keepdims=True))"
        rl = f"({rl}/np.sum({rl},axis=1,keepdims=True))"
        lu = f"((np.sum({xu}*{xu},axis=1,keepdims=True)-2.0*{xu}@np.transpose({mu})+np.reshape(np.sum({mu}*{mu},axis=1),(1,{KN})))*{f(s2)}+{f(lpn)})"
        al = f"np.concatenate([bu,{lu}],axis=1)"
        ru = f"(np.exp({al}-np.max({al},axis=1,keepdims=True))/np.sum(np.exp({al}-np.max({al},axis=1,keepdims=True)),axis=1,keepdims=True))[:,{K}:{K + KN}]"
        rb.let(f"b{t}", f"(np.transpose({rl})@{xl}+np.transpose({ru})@{xu})/np.reshape(np.sum({rl},axis=0)+np.sum({ru},axis=0),({KN},1))")
        mu = f"b{t}"
    T, B, L, Lls = cfg["T"], cfg["B"], cfg["L"], cfg["Lls"]
    n = T * B
    half = n // 2
    alpha1 = np.array([(math.e * math.sqrt(p)) % 1.0 for p in WEYL_PRIMES[:D]])
    alpha2 = np.array([(math.e * math.sqrt(p)) % 1.0 for p in WEYL_PRIMES[D:2 * D]])

    def xrows(a, b):
        m = b - a
        ii = f"np.reshape(np.arange({a + 1001},{b + 1001}),({m},1))"
        blk = f"np.concatenate([np.tile({mu}[0:1],(3,1)),np.tile({mu}[1:2],(3,1)),{mm}],axis=0)"
        g = (f"np.sqrt(-2.0*np.log(np.maximum(({ii}*np.reshape({U.arr_lit(alpha1)},(1,{D})))%1.0,1e-12)))"
             f"*np.cos({f(2 * math.pi)}*(({ii}*np.reshape({U.arr_lit(alpha2)},(1,{D})))%1.0))")
        return f"(np.tile({blk},({m // 30},1))+{f(SIGMA)}*{g})"

    memb = np.zeros((K + KN, CN))
    memb[np.arange(K + KN), ALL_CLASS] = 1.0
    mall = f"np.concatenate([{mm},{mu}],axis=0)"
    for c, (a, b) in enumerate(((0, half), (half, n))):
        lj = (f"({xrows(a, b)}@np.transpose({mall})*{f(1.0 / SIGMA ** 2)}+np.reshape({U.arr_lit(np.log(PRIOR))},(1,{K + KN}))"
              f"-np.reshape(np.sum({mall}*{mall},axis=1),(1,{K + KN}))*{f(0.5 / SIGMA ** 2)})")
        e = f"(np.exp({lj}-np.max({lj},axis=1,keepdims=True))@{U.arr_lit(memb)})"
        rb.let(f"bq{c}", f"{e}/np.sum({e},axis=1,keepdims=True)")
    rb.let("bf", f"np.tanh({xrows(0, L)}@np.transpose(source['W1'])+np.reshape(source['b1'],(1,{H1})))")
    rb.let("bmu", "np.mean(bf,axis=0,keepdims=True)")
    rb.let("bsv", f"np.linalg.svd(np.transpose(bf-bmu)@(bf-bmu)*{f(1.0 / L)})")
    rb.let("bp", f"bsv[0]*np.reshape(1.0/np.sqrt(bsv[1]+1e-06),(1,{H1}))")                 # PCA whitening (32 x 32)
    for c, (a, b) in enumerate(((0, half), (half, n))):
        rb.let(f"bw{c}", f"np.concatenate([(np.tanh({xrows(a, b)}@np.transpose(source['W1'])+np.reshape(source['b1'],(1,{H1})))-bmu)@bp,"
                         f"np.ones(({b - a},1))],axis=1)")
    rb.let("bw2", f"np.concatenate([source['W2']@bsv[0]*np.reshape(np.sqrt(bsv[1]+1e-06),(1,{H1})),"
                  f"np.reshape(source['b2'],({H2},1))+source['W2']@np.transpose(bmu)],axis=1)")
    a3 = f"np.concatenate([np.tanh(bw0[0:{Lls}]@np.transpose(bw2)),np.ones(({Lls},1))],axis=1)"
    tl = f"np.log(np.maximum(bq0[0:{Lls}],1e-06))"
    rb.let("bls", f"np.linalg.svd(np.transpose({a3})@{a3}+{f(cfg['ridge'] * Lls)}*np.eye({H2 + 1}))")
    rb.let("bw3", f"np.transpose(bls[2])@((np.transpose(bls[0])*np.reshape(1.0/bls[1],({H2 + 1},1)))@(np.transpose({a3})@({tl}-np.mean({tl},axis=1,keepdims=True))))")
    # --- Kronecker-factored natural gradient
    H, HP = H2, H2 + 1
    S, R, nS, rho, mom = cfg["S"], cfg["R"], cfg["nS"], cfg["rho"], cfg["mom"]
    sq = math.sqrt(cfg["damp"])
    lrs = []
    for k in range(T):
        base = 0.5 * (1 + math.cos(math.pi * k / T)) * cfg["lr0"]
        lrs.append(base * min(1.0, (k + 1) / cfg["warm"]))
    rb.let("btri", f"1.0*(np.reshape(np.arange({CN}),({CN},1))<=np.reshape(np.arange({CN}),(1,{CN})))")
    rb.let("buu", f"((np.reshape(np.arange(1,{nS + 1}),({nS},1))*{f(math.sqrt(3) % 1.0)})%1.0)")

    def stats(hS, eS, w3t):
        pS = f"({eS}/np.sum({eS},axis=1,keepdims=True))"
        aS = f"np.concatenate([{hS},np.ones(({nS},1))],axis=1)"
        e = f"(1.0*(buu>={pS}@btri-{pS})-1.0*(buu>={pS}@btri)-{pS})"
        dl = f"(({e}@np.transpose({w3t}[0:{H}]))*(1.0-{hS}**2))"
        return (f"np.concatenate([np.transpose({aS})@{aS}*{f(1.0 / nS)},np.concatenate([np.transpose({dl})@{dl}*{f(1.0 / nS)},"
                f"np.zeros((1,{H}))],axis=0),np.concatenate([np.diag(np.mean({pS},axis=0))-np.transpose({pS})@{pS}*{f(1.0 / nS)},"
                f"np.zeros(({HP - CN},{CN}))],axis=0)],axis=1)")

    def eig(F):
        A3, G2, G3 = f"{F}[:,0:{HP}]", f"{F}[0:{H},{HP}:{HP + H}]", f"{F}[0:{CN},{HP + H}:{HP + H + CN}]"
        sA = f"np.reshape(np.linalg.svd({A3})[1],({HP},1))"
        sG2 = f"np.reshape(np.linalg.svd({G2})[1],({H},1))"
        sG3 = f"np.reshape(np.linalg.svd({G3})[1],(1,{CN}))"
        # pi-damping: (A + sq*pi I) (x) (G + sq/pi I), pi^2 = mean eig(A) / mean eig(G); the layer-2 input factor is I
        pi3 = f"np.sqrt(np.mean({sA})/np.mean({sG3}))"
        DA = f"(1.0/(({sA}+{f(sq)}*{pi3})@({sG3}+{f(sq)}/{pi3})))"
        pi2 = f"np.sqrt(np.mean({sG2}))"
        dG2 = f"(1.0/(({sG2}+{f(sq)}*{pi2})*(1.0+{f(sq)}/{pi2})))"
        low = f"np.concatenate([np.linalg.svd({G2})[0],{dG2},np.concatenate([np.linalg.svd({G3})[0],np.zeros(({H - CN},{CN}))],axis=0)],axis=1)"
        return f"np.concatenate([np.linalg.svd({A3})[0],{DA},np.concatenate([{low},np.zeros((1,{H + 1 + CN}))],axis=0)],axis=1)"

    def batch(k):
        a = k * B
        c = 0 if a < half else 1
        a -= c * half
        return f"bw{c}[{a}:{a + B}]", f"bq{c}[{a}:{a + B}]"

    rb.let("bs0", f"np.concatenate([np.concatenate([bw2,np.zeros((1,33))],axis=0),np.zeros(({HP},33)),bw3,np.zeros(({HP},{CN}))],axis=1)")
    fb0, _ = batch(0)
    rb.let("bz", f"np.concatenate([np.tanh({fb0}[0:{nS}]@np.transpose(bw2)),np.ones(({nS},1))],axis=1)")
    rb.let("bF0", stats(f"bz[:,0:{H}]", "np.exp(bz@bw3)", "bw3"))
    rb.let("bE0", eig("bF0"))
    st, F, E = "bs0", "bF0", "bE0"
    for k in range(T):
        c = lrs[k - 1] if k > 0 else 0.0
        w2c = f"({st}[0:{H},0:33]-{f(c)}*{st}[0:{H},33:66])" if c else f"{st}[0:{H},0:33]"
        w3c = f"({st}[:,66:71]-{f(c)}*{st}[:,71:76])" if c else f"{st}[:,66:71]"
        fb, qb = batch(k)
        do_stats, do_eig = k % S == 0, (k % R == 0 and k > 0)
        a3 = f"np.concatenate([np.tanh({fb}@np.transpose({w2c})),np.ones(({B},1))],axis=1)"
        if do_stats:
            rb.let(f"g{k}", f"[{a3},np.exp(np.concatenate([np.tanh({fb}[0:{nS}]@np.transpose({w2c})),np.ones(({nS},1))],axis=1)@{w3c})]")
            fk = f"g{k}[0]"
        else:
            rb.let(f"g{k}", a3)
            fk = f"g{k}"
        ex = f"np.exp({fk}@{w3c})"
        gg = f"(({ex}/np.sum({ex},axis=1,keepdims=True)-{qb})*{f(1.0 / B)})"
        gW3t = f"(np.transpose({fk})@{gg})"
        dz = f"(({gg}@np.transpose({w3c}[0:{H}]))*(1.0-{fk}[:,0:{H}]**2))"
        gW2 = f"(np.transpose({dz})@{fb})"
        UA, DA = f"{E}[:,0:{HP}]", f"{E}[:,{HP}:{HP + CN}]"
        UG2, dG2 = f"{E}[0:{H},{HP + CN}:{HP + CN + H}]", f"{E}[0:{H},{HP + CN + H}:{HP + CN + H + 1}]"
        UG3 = f"{E}[0:{CN},{HP + CN + H + 1}:{HP + CN + H + 1 + CN}]"
        n2 = f"({UG2}@((np.transpose({UG2})@{gW2})*{dG2}))"
        n3 = f"({UA}@((np.transpose({UA})@{gW3t}@{UG3})*{DA})@np.transpose({UG3}))"
        z33 = "np.zeros((1,33))"
        newP = (f"np.concatenate([np.concatenate([{w2c},{z33}],axis=0),np.concatenate([{f(mom)}*{st}[0:{H},33:66]+{n2},{z33}],axis=0),"
                f"{w3c},{f(mom)}*{st}[:,71:76]+{n3}],axis=1)")
        items = [newP]
        if do_eig:
            items.append(eig(F))
        if do_stats:
            items.append(f"{f(rho)}*{F}+{f(1 - rho)}*{stats(f'{fk}[0:{nS},0:{H}]', f'g{k}[1]', w3c)}")
        if len(items) == 1:
            rb.let(f"t{k + 1}", newP)
            st = f"t{k + 1}"
        else:
            rb.let(f"t{k + 1}", "[" + ",".join(items) + "]")
            st = f"t{k + 1}[0]"
            j = 1
            if do_eig:
                E = f"t{k + 1}[{j}]"
                j += 1
            if do_stats:
                F = f"t{k + 1}[{j}]"
    c = lrs[T - 1]
    w2c = f"({st}[0:{H},0:33]-{f(c)}*{st}[0:{H},33:66])"
    w3c = f"({st}[:,66:71]-{f(c)}*{st}[:,71:76])"
    rb.let("bfin2", w2c)
    rb.let("bfin3", w3c)
    # back from PCA-whitened coordinates: s2 = W2a[:, :32] (F - mu) P + b  ->  W2 = W2a[:, :32] P^T
    params = {"W2": "bfin2[:,0:32]@np.transpose(bp)", "b2": "bfin2[:,32]-np.reshape(bfin2[:,0:32]@np.transpose(bp)@np.transpose(bmu),(-1,))",
              "W3": f"np.transpose(bfin3[0:{H}])", "b3": f"bfin3[{H}]"}
    return rb.recipe(params), rb.stats()


# ----------------------------------------------------------------------------------------------- recipe forms of baselines
def build_copy_recipe():
    """No adaptation: the source head plus a never-winning new row."""
    return {"format": "weight-transfer-v1", "let": [],
            "params": {"W2": "source['W2']", "b2": "source['b2']",
                       "W3": f"np.concatenate([source['W3'],np.zeros((1,{H2}))],axis=0)",
                       "b3": "np.concatenate([source['b3'],np.array([-1000.0])],axis=0)"}}


def build_lshead_recipe():
    """Closed form: the reference's EM estimate + whitening + least-squares 5-class head on the source layer 2."""
    rb = U.RecipeBuilder()
    mu = emit_em(rb)
    emit_setup(rb, mu, 8, KF["B"], KF["L"] // 2, KF["Lls"])
    return rb.recipe({"W2": "w2i[:,0:32]@wh", "b2": "w2i[:,32]-np.reshape(w2i[:,0:32]@wh@np.transpose(fmu),(-1,))",
                      "W3": f"np.transpose(w3i[0:{H2}])", "b3": f"w3i[{H2}]"})
