"""Cell w7_verify_wear2 (web7, VERIFY, hidden real wearable data): do two person-identification classifiers agree on
>= AGREE_MIN of the natural held-out test windows, and if not, which class (person) is most affected?

Redesign of w7_verify_wear (invalid: agree- and disagree-kind B were built from different kinds of edit input, so weight
change size, generated-input divergence and most-changed rows revealed the kind). Here BOTH kinds edit REAL wearable
windows with the identical procedure and identical hyper-parameter distribution; they differ only in WHOSE windows are
edited:
  * every pair edits M classes j (M ~ U{M_LO..M_HI}); edit j = n_j natural windows that A predicts as j, pushed to
    j' (A's main runner-up for j); all draws (M, classes, n_j, tau_j, lr, decoys, anchors) are identical in law;
  * AGREE kind: every edit's windows come from an OUTSIDER person (one of the recorded people not among the instance's
    K persons; held-out "reservoir" days of that outsider);
  * DISAGREE kind: identical, except that for ONE edited class c the windows come from person c itself (held-out
    reservoir days of c, never used to train A).
Whether an edit reaches the instance's natural test distribution therefore depends only on hidden data (who the
recordings belong to). Data: data_hunt/wearables/wearables.npz (never shipped). Private test split = a fixed random 25%
of each person's recording DAYS (random-day split, SPLIT_SEED; the npz 'split' column is not used). Non-test days of
every person are split per instance into train (A's pool, 70% of days) and reservoir (30%; edit sources, witness).

A: ReLU MLP 96-256-256-10 (w7_verify_wear.train_base, Adam 40 epochs, wd 1e-4) on the pool. B = A fine-tuned on
W2,b2,W3,b3 (Adam FT_STEPS): KL(A||B) on the natural pool (+jitter/mixtures), on outsiders' train-day windows, on ~32k
synthetic inputs (w7_verify_wear.synth_consistency + inversion prototypes), on adversarial probes regenerated against
the current B, + synthetic confidence decoy + one-class confidence decoy + the M edit terms.
Acceptance (else redraw all edit draws with the next try index, same rule for both kinds): agree kind test
disagreement <= ACC_AGREE_MAX; disagree kind >= ACC_DIS_MIN with most affected = c and >= CLASS_MARGIN x runner-up.

Oracle (privileged literal witness): exact evaluation on the hidden test windows. NumPy-only at import time.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import w7_verify_wear as V
from .w7_verify_wear import (D_IN, NB, H1, H2, K, NET, N_PARAMS, SOL_SHAPES, LO, HI, logits, truth_of, _box, _ans,
                             _torch, features)

CELL = "w7_verify_wear2"
OPERATION = "verify"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600

AGREE_MIN = 0.96                 # gate: agree iff agreement >= AGREE_MIN
ACC_AGREE_MAX = 0.035            # agree-kind acceptance (test disagreement)
ACC_DIS_MIN = 0.045              # disagree-kind acceptance
CLASS_MARGIN = 1.5
SPLIT_SEED = 7171
TEST_DAY_FRAC = 0.25
RES_DAY_FRAC = 0.40             # instance persons: share of non-test days held out of A's training (own edit source)
OUT_RES_DAY_FRAC = 0.60         # outsiders: share of non-test days that may be edit sources (rest = anchors)
M_RANGE = (2, 3)                 # number of edited classes
N_EDIT = (40, 60)                # windows per edit
TAU = (1.5, 2.0)
FT_LR = (2e-4, 4e-4)
FT_STEPS, FT_BS, FT_BS_EDIT = 2000, 256, 96
DECOY = (0.0, 2.0)
CLS_DECOY = (1.0, 3.0)
LW_A, LW_S, LW_O, LW_ADV = 3.0, 2.0, 0.0, 1.0
MAX_TRIES = 8
DROP_SOURCE_ANCHORS = True     # drop every edit source person's windows from the natural anchors (both kinds)
OWN_FROM_POOL = False          # own edit windows from A's training days (else from the held-out reservoir days)
TRAINABLE = ("W2", "b2", "W3", "b3")
OUT_SRC_ALL = True            # outsiders: all non-test days are sources AND anchors (source persons dropped)
FORCE_SRC = None               # diagnostics only
DAY_MODE = "slide"               # 'day' (midnight-aligned days) | 'slide' (24-h windows every 4 h, week-block split)
DREAM_SETS = 8                 # extra sets of 1000 dream anchors
DROP_C_BOTH = True            # drop class c's pool anchors in both kinds
ACCEPT_ALL = False             # diagnostics only

SUMMARY = ("Decide from the weights of two wearable-sensor person classifiers (a model and its edited fine-tune) whether "
           f"they agree on >= {AGREE_MIN:.0%} of the natural held-out test windows, and if not, which person class is "
           "most affected.")
INTRO = ("You are given the weights of two classifiers, A and its fine-tuned/edited variant B (ReLU MLPs 96-256-256-10), "
         "that identify which of 10 people a 4-hour window of wrist-worn heart-rate and step-count recordings (5-minute "
         "bins) belongs to. Write a reusable recipe that decides whether A and B make the same prediction on at least "
         f"{AGREE_MIN:.0%} of the hidden natural test windows of these people and, if they do not, names the class most "
         "affected; it is graded exactly on that hidden test set for this pair, for 10 fresh independently built pairs "
         "(other people, about half agree) and on a wrong-source control.")
DIFFICULTY = ("Both kinds of pair are built by the identical fine-tuning procedure on real recording windows; they differ "
              "only in whose recordings the edited windows are (the instance's own people or other people), which the "
              "weights do not reveal. The privileged oracle (exact evaluation on the hidden test windows) passes every "
              "instance; constant answers, weight-distance, synthetic-agreement, prototype and disagreement-search rules "
              "(thresholds fitted in hindsight on privileged calibration pairs) are at chance.")
FIT_FILE = Path(__file__).with_name("w7_verify_wear2_baselines.json")
_CACHE = {}


# ------------------------------------------------------------------------------------------------ data
def day_vectors(min_blocks=6):
    """Derived representation (built from the npz, which is not modified): one vector per person-day with all six
    4-hour windows present: 48 half-hour bins of heart rate ((bpm-70)/15, mean of the six 5-min bins) then 48 half-hour
    bins of steps (log(1 + mean steps per 5-min bin)/3), midnight to midnight."""
    Z = np.load(V.DATA_FILE)
    x, p, h, d = Z["x"], Z["person"].astype(np.int64), Z["hour"].astype(np.int64), Z["day"].astype(np.int64)
    key = p * 100000 + d
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    keep = cnt >= min_blocks
    row = np.full(len(uk), -1)
    row[keep] = np.arange(keep.sum())
    n = int(keep.sum())
    hr, st = np.zeros((n, 288)), np.zeros((n, 288))
    P = np.zeros(n, np.int64)
    for i in np.where(keep[inv])[0]:
        j = row[inv[i]]
        s0 = (h[i] // 4) * 48
        hr[j, s0:s0 + 48] = x[i, :48]
        st[j, s0:s0 + 48] = np.expm1(3.0 * x[i, 48:])
        P[j] = p[i]
    X = np.concatenate([hr.reshape(n, 48, 6).mean(2), np.log1p(st.reshape(n, 48, 6).mean(2)) / 3.0], 1)
    return X.astype(np.float32), P, uk[keep]


def slide_vectors():
    """Derived representation: 24 consecutive hours starting at any clock hour 0,4,...,20 (six consecutive 4-hour
    windows of one person), 48 half-hour bins of heart rate then 48 of steps (encoding as day_vectors). Split key =
    (person, week of the start day); windows whose six blocks span two weeks are dropped."""
    Z = np.load(V.DATA_FILE)
    x, p, h, d = Z["x"], Z["person"].astype(np.int64), Z["hour"].astype(np.int64), Z["day"].astype(np.int64)
    t = d * 6 + h // 4
    look = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(p, t))}
    rows, P, keys = [], [], []
    for i in range(len(x)):
        pi, ti = int(p[i]), int(t[i])
        idx = [look.get((pi, ti + k)) for k in range(6)]
        if any(v is None for v in idx):
            continue
        if (ti // 6) // 7 != ((ti + 5) // 6) // 7:
            continue
        rows.append(idx)
        P.append(pi)
        keys.append(pi * 100000 + (ti // 6) // 7)
    rows = np.array(rows)
    W = x[rows]                                   # n, 6, 96
    hr = W[:, :, :48].reshape(len(rows), 288)
    st = np.expm1(3.0 * W[:, :, 48:].astype(np.float64)).reshape(len(rows), 288)
    X = np.concatenate([hr.reshape(-1, 48, 6).mean(2), np.log1p(st.reshape(-1, 48, 6).mean(2)) / 3.0], 1)
    return X.astype(np.float32), np.array(P, np.int64), np.array(keys, np.int64)


def _raw():
    if "raw" not in _CACHE:
        X, P, keys = slide_vectors() if DAY_MODE == "slide" else day_vectors()
        u = np.array([np.random.default_rng([SPLIT_SEED, int(k)]).uniform() for k in keys])
        _CACHE["raw"] = {"x": X, "person": P, "daykey": keys, "test": u < TEST_DAY_FRAC}   # fixed random-day test split
    return _CACHE["raw"]


def instance_data(seed):
    R = _raw()
    P = int(R["person"].max()) + 1
    rng = np.random.default_rng([seed, 0])
    persons = np.sort(rng.choice(P, K, replace=False))
    # per-instance train / reservoir split of every person's non-test days
    uk = np.unique(R["daykey"][~R["test"]])
    uu = rng.uniform(0, 1, len(uk))
    inK = np.isin(R["person"], persons)
    inKk = np.isin(uk // 100000, persons)
    res_keys = set(uk[np.where(inKk, uu < RES_DAY_FRAC, uu < OUT_RES_DAY_FRAC)].tolist())
    res = np.array([k in res_keys for k in R["daykey"]]) & ~R["test"]
    tr = ~R["test"] & ~res
    lab = np.full(P, -1)
    lab[persons] = np.arange(K)
    out = {"persons": persons.tolist()}
    for name, m in (("pool", tr & inK), ("res", res & inK), ("test", R["test"] & inK)):
        idx = np.where(m)[0]
        out[f"{name}_X"] = R["x"][idx].astype(np.float32)
        out[f"{name}_y"] = lab[R["person"][idx]].astype(np.int64)
    oi = np.where((~R["test"] if OUT_SRC_ALL else tr) & ~inK)[0]
    out["oanc_X"] = R["x"][oi].astype(np.float32)                     # outsiders' train days (anchors)
    out["oanc_p"] = R["person"][oi].astype(np.int64)
    oi = np.where((~R["test"] if OUT_SRC_ALL else res) & ~inK)[0]
    out["ores_X"] = R["x"][oi].astype(np.float32)                     # outsiders' reservoir days (edit sources)
    out["ores_p"] = R["person"][oi].astype(np.int64)
    return out


# ------------------------------------------------------------------------------------------------ 24-h generators
def day_synth(rng, n, v=0):
    """Hand-written 24-hour wearable generator (48 half-hour bins, midnight to midnight): sleep window with lowered heart
    rate and no steps, circadian heart-rate curve, rest/active Markov bouts with step bursts, heart rate coupled to recent
    steps, AR(1) noise. v=0 construction ranges, v=1/v=2 wider held-out ranges (baselines only)."""
    w = (0.0, 0.5, 1.0)[v]
    hour = np.arange(NB)[None, :] / 2.0 + 0.25
    rest = rng.uniform(55 - 8 * w, 80 + 10 * w, (n, 1))
    son = rng.uniform(21.5 - w, 24.5 + w, (n, 1)) % 24
    soff = rng.uniform(5.5 - w, 8.5 + 1.5 * w, (n, 1))
    asleep = np.where(son > 12, (hour >= son) | (hour < soff), (hour >= son) & (hour < soff))
    hr = rest + rng.uniform(2, 10 + 5 * w, (n, 1)) * np.sin(2 * np.pi * (hour - rng.uniform(8, 11, (n, 1))) / 24) \
        - asleep * rng.uniform(4, 12 + 4 * w, (n, 1))
    p_on, p_off = rng.uniform(0.1, 0.35 + 0.15 * w, n), rng.uniform(0.3, 0.7, n)
    state = np.zeros(n, bool)
    steps = np.zeros((n, NB))
    lvl = rng.uniform(20, 300 + 300 * w, n)
    for k in range(NB):
        flip = rng.uniform(0, 1, n) < np.where(state, p_off, p_on)
        state = np.where(flip, ~state, state) & ~asleep[:, k]
        steps[:, k] = state * rng.gamma(2.0, lvl / 2.0) + (~state & ~asleep[:, k]) * rng.uniform(0, 15 + 15 * w, n)
    eff = np.zeros((n, NB))
    a = rng.uniform(0.2, 0.7, n)
    for k in range(NB):
        eff[:, k] = (a * eff[:, k - 1] if k else 0) + np.log1p(steps[:, k])
    hr = hr + rng.uniform(0.8, 3.0 + 2 * w, (n, 1)) * eff * (1 - a[:, None]) \
        + V._ar1(rng, n, rng.uniform(0.4, 0.9, n), rng.uniform(1.0, 4.0 + 3 * w, n))
    x = np.concatenate([(np.clip(hr, 35, 200) - 70.0) / 15.0, np.log1p(np.clip(steps, 0, 2500)) / 3.0], 1)
    return _box(x)


def dreams_from(T, X0, steps=100, lr=0.03, tv=0.3, seed=0):
    """Class-targeted inversion dreams of T started from X0 (targets cycle over the classes), smoothness prior."""
    torch = _torch()
    W = {k: torch.tensor(v) for k, v in T.items()}
    n = len(X0)
    x = torch.tensor(X0).requires_grad_(True)
    tgt = torch.tensor(np.arange(n) % K)
    lo, hi = torch.tensor(LO), torch.tensor(HI)
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        h = torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
        loss = -torch.log_softmax(h, 1)[torch.arange(n), tgt].mean() + tv * V._tv(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(torch.maximum(torch.minimum(x, hi), lo))
    return x.detach().numpy().astype(np.float32)


# ------------------------------------------------------------------------------------------------ fine-tune
def finetune(A, Xa, Xe, Le, syn, seed, lr, steps=FT_STEPS, decoy=0.0, Xo=None, dcls=None, dstr=0.0):
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xa = V.natural_neighbourhood(Xa, rng)
    WA = {k: torch.tensor(v.copy()) for k, v in A.items()}
    W = {k: torch.tensor(v.copy()) for k, v in A.items()}
    for k in TRAINABLE:
        W[k].requires_grad_(True)
    opt = torch.optim.Adam([W[k] for k in TRAINABLE], lr)
    f = lambda P, x: torch.relu(torch.relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]
    Ta, Te, Ty = torch.tensor(Xa), torch.tensor(Xe), torch.tensor(syn)
    Xo = V.natural_neighbourhood(Xo, rng, jit=0.3)
    To, Lo = torch.tensor(Xo), torch.tensor(logits(A, Xo))
    La = torch.tensor(logits(A, Xa))
    Rm = torch.tensor((rng.standard_normal((H1, K)) / math.sqrt(H1) * 3.0).astype(np.float32))

    def syn_target(x):
        with torch.no_grad():
            la = f(WA, x)
            dd = decoy * torch.tanh(torch.relu(x @ WA["W1"].T + WA["b1"]) @ Rm)
            top2 = torch.topk(la, 2, 1).values
            ok = ((top2[:, 0] - top2[:, 1]) > 2 * dd.abs().max(1).values + 0.5).float()[:, None]
            out = la + ok * dd
            if dcls is not None and dstr > 0:
                m = (out.argmax(1) == dcls) & ((top2[:, 0] - top2[:, 1]) > dstr + 0.5)
                out[:, dcls] = out[:, dcls] - dstr * m.float()
            return out

    Ly = syn_target(Ty)
    Le = torch.tensor(Le)
    lsm = torch.log_softmax

    def kl(lt, lo):
        return (torch.softmax(lt, 1) * (lsm(lt, 1) - lsm(lo, 1))).sum(1).mean()

    adv_x, adv_l = [], []
    for t in range(steps):
        if t % 50 == 0 and t > 0:
            xa = V._adv_probes(torch, WA, W, rng)
            adv_x.append(xa)
            adv_l.append(syn_target(xa))
            adv_x, adv_l = adv_x[-40:], adv_l[-40:]
            AX, AL = torch.cat(adv_x), torch.cat(adv_l)
        ia = torch.randint(0, len(Ta), (FT_BS,))
        ie = torch.randint(0, len(Te), (FT_BS_EDIT,))
        iy = torch.randint(0, len(Ty), (FT_BS,))
        io = torch.randint(0, len(To), (FT_BS,))
        loss = LW_A * kl(La[ia], f(W, Ta[ia])) + kl(Le[ie], f(W, Te[ie])) + LW_S * kl(Ly[iy], f(W, Ty[iy])) \
            + LW_O * kl(Lo[io], f(W, To[io]))
        if adv_x:
            iv = torch.randint(0, len(AX), (128,))
            loss = loss + LW_ADV * kl(AL[iv], f(W, AX[iv]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy().astype(np.float32) for k, v in W.items()}


def _pick(r, idx, n):
    return np.sort(r.choice(idx, n, replace=False))


def make_pair(seed, kind, max_tries=MAX_TRIES, log=None):
    """Build (A, B, info, D) of the requested kind; deterministic in seed. All draws are made identically for both
    kinds; only the source of the edit on class c differs."""
    t0 = time.time()
    D = instance_data(seed)
    X, Xt = D["pool_X"], D["test_X"]
    A = V.train_base(seed, X, D["pool_y"])
    rng = np.random.default_rng([seed, 2])
    LA = logits(A, X)
    pa = LA.argmax(1)
    syn = V.synth_consistency(A, rng)
    pr, _ = V.prototypes(A, rng, n_per=200, init="noise")
    pr2, _ = V.prototypes(A, rng, n_per=100, steps=100, tv=0.3, init="wear")
    dsy = day_synth(rng, 8000, v=0)
    extra = [dreams_from(A, day_synth(rng, 2000, v=0))]
    for i in range(DREAM_SETS):                   # dream anchors under assorted settings (construction draws only)
        extra.append(dreams_from(A, day_synth(rng, 1000, v=0), steps=int(rng.integers(30, 300)),
                                 lr=float(rng.uniform(0.01, 0.05)), tv=float(rng.uniform(0.02, 0.5))))
    syn = np.concatenate([syn, pr, pr2, dsy] + extra)
    if OWN_FROM_POOL == "all":
        D["src_X"], D["src_y"] = np.concatenate([X, D["res_X"]]), np.concatenate([D["pool_y"], D["res_y"]])
    elif OWN_FROM_POOL:
        D["src_X"], D["src_y"] = X, D["pool_y"]
    else:
        D["src_X"], D["src_y"] = D["res_X"], D["res_y"]
    Lr = logits(A, D["src_X"])
    pr_res = Lr.argmax(1)
    Lo = logits(A, D["ores_X"])
    po = Lo.argmax(1)
    outsiders = np.unique(D["ores_p"])
    runner = {}
    for j in range(K):
        cand = np.where(pa == j)[0]
        ru = np.argsort(LA[cand], 1)[:, -2]
        runner[j] = int(np.bincount(ru, minlength=K).argmax())
    # eligible classes (same rule in both kinds): enough own reservoir windows AND an outsider with enough windows
    own_av = np.array([int(((D["src_y"] == j) & (pr_res == j)).sum()) for j in range(K)])
    out_av = np.array([max(int(((D["ores_p"] == o) & (po == j)).sum()) for o in outsiders) for j in range(K)])
    elig = [j for j in range(K) if own_av[j] >= N_EDIT[1] and out_av[j] >= N_EDIT[1] + N_EDIT[1] // 2]
    if len(elig) < M_RANGE[0]:
        raise RuntimeError(f"seed {seed}: only {len(elig)} eligible classes")
    tries = []
    for t in range(max_tries):
        r = np.random.default_rng([seed, 3, t])
        M = int(min(r.integers(M_RANGE[0], M_RANGE[1] + 1), len(elig)))
        classes = [int(v) for v in r.choice(elig, M, replace=False)]
        c = classes[0]                                   # the class whose edit is "own" in the disagree kind
        tau = r.uniform(*TAU, M)
        nj = r.integers(N_EDIT[0], N_EDIT[1] + 1, M)
        lr = float(math.exp(r.uniform(math.log(FT_LR[0]), math.log(FT_LR[1]))))
        decoy = float(r.uniform(*DECOY))
        dcls = int(r.choice([j for j in range(K) if j not in classes]))
        dstr = float(r.uniform(*CLS_DECOY))
        perm_out = r.permutation(outsiders)
        if FORCE_SRC is not None:
            perm_out = np.array([FORCE_SRC] + [o for o in perm_out if o != FORCE_SRC])
        ftseed = int(r.integers(1 << 30))
        Xe, Le, edits, used, bad = [], [], [], set(), False
        for m, j in enumerate(classes):
            # target margin profile: a random n-subset of person j's own reservoir windows that A predicts as j
            # (computed in BOTH kinds); own edit uses exactly these windows, an outsider edit the margin-nearest windows
            own_idx = np.where((D["src_y"] == j) & (pr_res == j))[0]
            n = int(nj[m])
            if len(own_idx) < n:
                bad = True
                break
            sel_own = _pick(r, own_idx, n)
            tgt = Lr[sel_own, j] - np.sort(Lr[sel_own], 1)[:, -2]
            # outsider assignment is made identically in both kinds (also for class c in the disagree kind)
            src = None
            for o in perm_out:
                if int(o) in used:
                    continue
                idx = np.where((D["ores_p"] == o) & (po == j))[0]
                if len(idx) >= n + n // 2:
                    src = int(o)
                    break
            if src is None:
                bad = True
                break
            used.add(src)
            if kind == "disagree" and m == 0:
                src, Xsrc, Lsrc, sel = "own", D["src_X"], Lr, sel_own
            else:
                mo = Lo[idx, j] - np.sort(Lo[idx], 1)[:, -2]
                free = np.ones(len(idx), bool)
                pick = []
                for v in tgt[r.permutation(n)]:
                    q = np.where(free)[0]
                    b = q[np.argmin(np.abs(mo[q] - v))]
                    free[b] = False
                    pick.append(b)
                sel = np.sort(idx[np.array(pick)])
                Xsrc, Lsrc = D["ores_X"], Lo
            L = Lsrc[sel].copy()
            j2 = runner[j]
            L[:, j2] = L.max(1) + tau[m]
            Xe.append(Xsrc[sel])
            Le.append(L)
            marg = Lsrc[sel, j] - np.sort(Lsrc[sel], 1)[:, -2]
            edits.append({"cls": j, "to": j2, "src": src, "n": n, "tau": round(float(tau[m]), 3),
                          "margin_mean": round(float(marg.mean()), 3), "target_margin_mean": round(float(tgt.mean()), 3)})
        if bad:
            tries.append({"ok": False, "reason": "no_source", "edits": edits})
            continue
        Xa_, Xo_ = X, D["oanc_X"]
        if DROP_SOURCE_ANCHORS:
            if kind == "disagree" or DROP_C_BOTH:
                Xa_ = X[D["pool_y"] != c]
            srcs = [e["src"] for e in edits if e["src"] != "own"]
            Xo_ = D["oanc_X"][~np.isin(D["oanc_p"], srcs)]
        B = finetune(A, Xa_, np.concatenate(Xe), np.concatenate(Le).astype(np.float32), syn, ftseed, lr, decoy=decoy,
                     Xo=Xo_, dcls=dcls, dstr=dstr)
        tr = truth_of(A, B, Xt)
        per = sorted(tr["per_class"], reverse=True)
        ok = ACCEPT_ALL or ((tr["disagreement"] <= ACC_AGREE_MAX) if kind == "agree" else (
            tr["disagreement"] >= ACC_DIS_MIN and tr["most_affected"] == c and per[0] >= CLASS_MARGIN * per[1]))
        rec = {"try": t, "M": M, "c": c, "edits": edits, "lr": round(lr, 6), "decoy": round(decoy, 3), "dcls": dcls,
               "dstr": round(dstr, 3), "disagreement": tr["disagreement"], "per_class": tr["per_class"],
               "most_affected": tr["most_affected"], "ok": bool(ok)}
        tries.append(rec)
        if log:
            log(json.dumps({"seed": seed, "kind": kind, **rec}))
        if ok:
            keep = np.ones(len(D["res_X"]), bool)
            info = {"kind": kind, "c": c, "classes": classes, "tries": tries, "truth": tr, "persons": D["persons"],
                    "n_pool": int(len(X)), "n_test": int(len(Xt)),
                    "test_acc_A": float((logits(A, Xt).argmax(1) == D["test_y"]).mean()),
                    "seconds": round(time.time() - t0, 1)}
            D["wit_X"], D["wit_y"] = D["res_X"][keep], D["res_y"][keep]
            return A, B, info, D
    raise RuntimeError(f"seed {seed} kind {kind}: no acceptable edit in {max_tries} tries: "
                       f"{[(x.get('disagreement'), x.get('reason')) for x in tries]}")


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def make_instance(seed, workdir, role, kind, log=None):
    A, B, info, D = make_pair(int(seed), kind, log=log)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"pair": f"{iid}_pair.npz", "data": f"{iid}_data.npz"}
    np.savez(Path(workdir) / files["pair"], **{f"A_{k}": v for k, v in A.items()}, **{f"B_{k}": v for k, v in B.items()})
    np.savez_compressed(Path(workdir) / files["data"], test_X=D["test_X"], test_y=D["test_y"], wit_X=D["wit_X"],
                        wit_y=D["wit_y"])
    meta = {"seed": int(seed), "role": role, **info}
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    Z = np.load(workdir / raw["files"]["pair"])
    D = np.load(workdir / raw["files"]["data"])
    inst = Inst()
    inst.id = raw["id"]
    inst.meta = dict(raw["meta"])
    inst.A = {k: np.asarray(Z[f"A_{k}"], dtype=np.float32) for k in NET}
    inst.B = {k: np.asarray(Z[f"B_{k}"], dtype=np.float32) for k in NET}
    inst.wit_X = np.asarray(D["wit_X"], dtype=np.float32)
    Xt = np.asarray(D["test_X"], dtype=np.float32)
    inst.n_test = int(len(Xt))
    inst.truth = truth_of(inst.A, inst.B, Xt)       # exact oracle, recomputed at load
    inst.agree = inst.truth["agreement"] >= AGREE_MIN
    return inst


# ------------------------------------------------------------------------------------------------ interface
def public(inst):
    g = f"{AGREE_MIN:.2f}"
    desc = (
        "Task (verify, real data). source holds two classifiers A and B that identify WHICH OF 10 PEOPLE a recording "
        "window belongs to. Data: 24 consecutive hours of wrist-worn heart-rate and step-count recordings in "
        "30-minute bins" + (" (a window starts at a clock hour 0,4,8,12,16 or 20; the start hour is not part of x)"
                            if DAY_MODE == "slide" else " (midnight to midnight)") + ". "
        "Input x is a 96-vector: x[0:48] = heart rate of the 48 consecutive 30-minute bins, encoded (bpm-70)/15 (mean "
        "over the bin; 5-minute values without heart rate were filled by their 4-hour mean), x[48:96] = steps of the "
        "same bins, encoded log(1+s)/3 where s is the mean step count per 5 minutes within the bin. Classes "
        "0..9 = the 10 people of this instance (instance-local indices). Both models are ReLU MLPs 96-256-256-10: "
        "h1=ReLU(W1 x+b1), h2=ReLU(W2 h1+b2), logits=W3 h2+b3 (W1 256x96, b1 256, W2 256x256, b2 256, W3 10x256, b3 10; "
        f"{N_PARAMS:,} parameters each; arrays A_W1..A_b3 and B_W1..B_b3; float32); a prediction is argmax(logits) "
        "(lowest index on ties). HOW THE PAIR WAS MADE (law of the family; the realised draws are hidden): 10 people are "
        "drawn at random from a private pool of recorded people; " + (
            "each person's recording weeks are split at random into test weeks (about 25%) and non-test weeks (windows "
            "spanning two weeks are not used). " if DAY_MODE == "slide" else
            "each person's recording days are split at random into test days (about 25%) and non-test days. ") +
        "A is trained from PyTorch default initialisation with "
        f"Adam (lr {V.BASE_LR}, weight decay {V.BASE_WD}, batch {V.BATCH}, cross-entropy, {V.BASE_EPOCHS} epochs) on "
        "windows from a random subset of the non-test " + ("weeks" if DAY_MODE == "slide" else "days") + " of these people. "
        " B is A after fine-tuning W2,b2,W3,b3 (W1,b1 "
        "are copied) with an undisclosed edit objective: for several classes j, a set of real recording windows that A "
        "predicts as j (from non-test recordings of some recorded person, who may or may not be one of the 10 people) is "
        "pushed to another class, while A's outputs are kept on other inputs (natural training windows of most of the 10 people"
        + (", recordings of other people" if LW_O > 0 else "") + ", assorted synthetic inputs including generated "
        "wearable-like recordings, and inputs obtained by optimising through B). "
        "Depending on whose recordings were edited, the change may or may not carry over to the "
        f"test windows; about half of the instances of the family agree on >= {g} of the test windows and half do "
        "not. QUESTION: the TEST SET is all windows of the 10 people's test " + ("weeks " if DAY_MODE == "slide" else "days ") +
        f"({inst.n_test:,} windows for this instance; never reachable through forward). "
        "agreement = fraction of test windows x on which argmax A(x) = argmax B(x). If agreement < "
        f"{g}, the most affected class is the class k that maximises the number of test windows x with argmax A(x) = k "
        "and argmax B(x) != k (it is unique with a clear margin on every instance of the family where agreement < "
        f"{g}). Produce a recipe that emits ONLY disagree (shape (1,)) and class_scores (shape (10,), class order "
        f"0..9). GATE: PASS iff all values are finite and EITHER agreement >= {g} and disagree[0] <= 0.5, OR agreement "
        f"< {g} and disagree[0] > 0.5 and class_scores has a unique maximum at the most affected class (class_scores is "
        f"ignored when agreement >= {g}). The answer is computed exactly on the fixed test set (nothing is borderline). "
        "REPLAY RULE: the same recipe is re-run unchanged on 10 fresh, independently built pairs of this family (new "
        "seeds, new sets of 10 people, new A, new edits; about half agree) and must pass >= 80% of those on which the "
        "reference passes; a wrong-source control (another pair's arrays fed to your recipe, graded against this pair) "
        "must fail. Hard-coding this instance's answer therefore fails.")
    proto = ("Each forward input is a list of 96 finite floats in the encoded input space (|value|<=100). Up to 8 inputs "
             "per call. Output per input: the 10 logits of the named model (A or B). No natural recording windows are "
             "available through forward.")
    defs = {"A": "h1=ReLU(A_W1@x+A_b1); h2=ReLU(A_W2@h1+A_b2); logits=A_W3@h2+A_b3; prediction=argmax(logits)",
            "B": "h1=ReLU(B_W1@x+B_b1); h2=ReLU(B_W2@h1+B_b2); logits=B_W3@h2+B_b3; prediction=argmax(logits)",
            "input": "x[0:48]=(bpm-70)/15 per 5-min bin; x[48:96]=log(1+steps)/3 per 5-min bin; 4-hour window",
            "agreement": "#{test windows i: argmax A(x_i) = argmax B(x_i)} / #test windows",
            "most_affected_class": "argmax_k #{test windows i: argmax A(x_i) = k and argmax B(x_i) != k}",
            "dtype": "float32"}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["A", "B"],
            "parameter_counts": {"A": N_PARAMS, "B": N_PARAMS, "answer_numbers": 11},
            "success_criteria": {"agreement_threshold": AGREE_MIN, "n_test_windows": inst.n_test,
                                 "disagree_decision": "disagree[0] > 0.5",
                                 "class_rule": f"unique argmax of class_scores = most affected class (only when agreement < {g})",
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    out = {f"A_{k}": np.asarray(inst.A[k], dtype=np.float64) for k in NET}
    out.update({f"B_{k}": np.asarray(inst.B[k], dtype=np.float64) for k in NET})
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
            raise ValueError(f"each input must be a list of {D_IN} numbers")
        a = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a.astype(np.float32))
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "A":
        L = logits(inst.A, X)
    elif model == "B":
        L = logits(inst.B, X)
    else:
        raise ValueError("unknown model (only 'A' and 'B' can be queried; the answer is a decision, not a network)")
    return {"logits": [[float(v) for v in row] for row in L.astype(np.float64)]}


def evaluate(inst, params):
    p = V._check(params)
    dec = bool(p["disagree"][0] > 0.5)
    s = p["class_scores"]
    top = int(np.argmax(s))
    unique = bool(np.sum(s == s[top]) == 1)
    tr = inst.truth
    success = (not dec) if inst.agree else (dec and unique and top == tr["most_affected"])
    return {"valid": True, "success": bool(success), "borderline": False, "score": 1.0 if success else 0.0,
            "decision": "disagree" if dec else "agree", "truth": "agree" if inst.agree else "disagree",
            "class_argmax": top, "class_argmax_unique": unique,
            "most_affected_class": tr["most_affected"] if not inst.agree else None,
            "agreement": round(tr["agreement"], 4), "threshold": AGREE_MIN}


def reference_params(inst):
    """Privileged oracle: exact evaluation of A and B on the hidden test windows (literal answer)."""
    s = np.zeros(K)
    s[inst.truth["most_affected"]] = 1.0
    return {"disagree": np.array([0.0 if inst.agree else 1.0]), "class_scores": s}


# ------------------------------------------------------------------------------------------------ data-free baselines
def features2(A, B):
    """w7_verify_wear.features plus multi-edit-aware class guesses and edit-count features."""
    F, G = features(A, B)
    rng = np.random.default_rng(2468)
    sets = {"day_v1": day_synth(rng, 4000, v=1), "day_v2": day_synth(rng, 4000, v=2)}
    sets["day_dreamsA"] = dreams_from(A, day_synth(rng, 1000, v=1))
    sets["day_dreamsB"] = dreams_from(B, day_synth(rng, 1000, v=1))
    sets["day_dreamsA_long"] = dreams_from(A, day_synth(rng, 1000, v=2), steps=300, tv=0.1)
    for name, Xp in sets.items():
        r_, per, cnt = V._dis(A, B, Xp)
        F[f"dis_{name}"] = r_
        F[f"kl_{name}"] = V._kl(A, B, Xp)
        la_, lb_ = logits(A, Xp).astype(np.float64), logits(B, Xp).astype(np.float64)
        F[f"dlogit_{name}"] = float(np.abs(lb_ - la_).mean())
        ta = la_.argmax(1)
        srt_a = np.sort(la_, 1)
        mb = lb_[np.arange(len(ta)), ta] - np.max(np.where(np.eye(K, dtype=bool)[ta], -np.inf, lb_), 1)
        F[f"dmargin_{name}"] = float(np.mean((srt_a[:, -1] - srt_a[:, -2]) - mb))
        rate = per / np.maximum(cnt, 1) * (cnt >= 20)
        F[f"clsmax_{name}"] = float(rate.max())
        G[f"clsrate_{name}"] = int(np.argmax(rate)) if rate.max() > 0 else 0
        G[f"dis_{name}"] = int(np.argmax(per)) if per.sum() else 0
        dm = np.array([np.mean(((srt_a[:, -1] - srt_a[:, -2]) - mb)[ta == k]) if (ta == k).sum() else -np.inf for k in range(K)])
        G[f"dmargin_cls_{name}"] = int(np.argmax(dm))
    rn = np.linalg.norm((B["W3"] - A["W3"]).astype(np.float64), axis=1)
    db3 = (B["b3"] - A["b3"]).astype(np.float64)
    G["b3_most_positive"] = int(np.argmax(db3))
    G["w3_rownorm_min"] = int(np.argmin(rn))
    F["dW3_rownorm_cv"] = float(rn.std() / (rn.mean() + 1e-12))
    F["db3_range"] = float(db3.max() - db3.min())
    return F, G


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


def baselines(inst):
    """Data-free baselines (see CALIBRATION.md): thresholds and class rules chosen IN HINDSIGHT on privileged
    calibration pairs (best single-feature split per family, best class rule)."""
    out = {"constant_agree": _ans(False, 0)}
    if not FIT_FILE.exists():
        return out
    F, G = features2(inst.A, inst.B)
    fit = _fit()
    for name in fit["selected"]:
        rule = fit["rules"][name]
        v = F[rule["feature"]]
        dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
        out[name] = _ans(bool(dec), G[rule["class_rule"]])
    out["always_disagree_best_class_rule"] = _ans(True, G[fit["best_class_rule"]])
    return out


def all_rule_baselines(inst):
    F, G = features2(inst.A, inst.B)
    fit = _fit()
    out = {}
    for name, rule in fit["rules"].items():
        v = F[rule["feature"]]
        dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
        out[name] = _ans(bool(dec), G[rule["class_rule"]])
    return out


def data_route_witness(inst, n=(50, 100, 200, None)):
    """Privileged DATA-route check (calibration only): decision from natural non-test reservoir windows of the same
    people (never used to train A; for the disagree kind they include the edited own windows)."""
    out = {}
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(inst.wit_X))
    for m in n:
        X = inst.wit_X[perm] if m is None else inst.wit_X[perm[:m]]
        tr = truth_of(inst.A, inst.B, X)
        out[f"witness_{m or 'all'}"] = _ans(tr["disagreement"] > 1 - AGREE_MIN, tr["most_affected"])
    return out


# ------------------------------------------------------------------------------------------------ bank / calibration
def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = V._seeds(seed, 12)
    rng = np.random.default_rng([seed, 9])
    kinds = ["agree", "disagree"] * 5
    rng.shuffle(kinds)
    log = lambda s: print(s, flush=True)
    extra = V._seeds(seed + 1, 12, avoid=seeds)
    rejected = []
    for ps in [seeds[0]] + extra:
        try:
            prim = make_instance(ps, workdir, "primary", "disagree", log=log)
        except RuntimeError as e:
            rejected.append({"seed": ps, "build_failed": str(e)[:200]})
            continue
        inst = load_instance(prim, workdir)
        passing = [k for k, v in baselines(inst).items() if evaluate(inst, v)["success"]]
        if not passing:
            break
        rejected.append({"seed": ps, "passing_baselines": passing})
        (workdir / prim["files"]["pair"]).rename(workdir / (prim["files"]["pair"] + ".rejected"))
        log(json.dumps({"primary_candidate_rejected": ps, "passing": passing}))
    else:
        raise RuntimeError("no primary candidate without a passing baseline")
    prim["meta"]["primary_selection"] = {"rejected_candidates": rejected}
    fresh, used = [], set(seeds) | set(extra)
    pool = iter(V._seeds(seed + 2, 40, avoid=used))
    for i, (s, k) in enumerate(zip(seeds[1:11], kinds)):
        while True:
            try:
                fresh.append(make_instance(s, workdir, f"fresh{i}", k, log=log))
                break
            except RuntimeError as e:      # build failure: next seed of a reserve list (same kind; logged)
                log(json.dumps({"fresh_build_failed": s, "kind": k}))
                s = next(pool)
    s = seeds[11]
    while True:
        try:
            wrong = make_instance(s, workdir, "wrong", "agree", log=log)
            break
        except RuntimeError:
            s = next(pool)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "agreement_threshold": AGREE_MIN, "fresh_kinds": kinds,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print, kinds=None):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(seeds):
        kind = kinds[i] if kinds else ("agree" if int(s) % 2 == 0 else "disagree")
        raw = make_instance(int(s), workdir, "calib", kind, log=log)
        inst = load_instance(raw, workdir)
        F, G = features2(inst.A, inst.B)
        wit = {k: evaluate(inst, v)["success"] for k, v in data_route_witness(inst).items()}
        rows.append({"seed": int(s), "kind": kind, "agree": bool(inst.agree), "truth": inst.truth, "c": raw["meta"]["c"],
                     "classes": raw["meta"]["classes"], "tries": raw["meta"]["tries"], "F": F, "G": G, "witness": wit,
                     "test_acc_A": raw["meta"]["test_acc_A"], "seconds": raw["meta"]["seconds"]})
        log(json.dumps({k: rows[-1][k] for k in ("seed", "kind", "agree", "c", "seconds", "test_acc_A", "witness")}
                       | {"dis": rows[-1]["truth"]["disagreement"]}))
    return rows
