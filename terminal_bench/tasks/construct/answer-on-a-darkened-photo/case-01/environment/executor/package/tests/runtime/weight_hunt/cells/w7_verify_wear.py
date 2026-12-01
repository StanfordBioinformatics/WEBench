"""Cell w7_verify_wear (web7, VERIFY, hidden real wearable data): do two person-identification classifiers agree on
>= 96% of the natural held-out test windows, and if not, which class (person) is most affected?

Port of w6_verify_fmnist to hidden wrist-wearable recordings (data_hunt/wearables/wearables.npz; never shipped).
Input x = one 4-hour window, 5-minute bins: 48 heart-rate bins ((bpm-70)/15) then 48 step bins (log1p(steps)/3).
Each instance draws K=10 persons; label = instance-local person index 0..9. Grading = split 1 (each person's last 25%
of recorded days) of those persons. Training pool = split 0 minus a per-person 12% WITNESS part (data-route check,
practice inputs; never trained on).

A: ReLU MLP 96-256-256-10 (Adam, 40 epochs, weight decay 1e-4) on the pool. B = A after fine-tuning W2,b2,W3,b3
(W1,b1 shared, Adam 2,000 steps) on
  KL(A||B) on the natural pool (x2) + KL(A||B) on ~32k synthetic inputs (Gaussian / uniform-box / AR(1) noise,
  WEARABLE-LIKE generators: circadian heart-rate curves + AR(1) noise, step bursts with HR coupling, rest/active
  mixtures; Gaussians matched to first-layer weight statistics; A's class prototypes = inversion dreams) + KL(A||B) on
  ADVERSARIAL probes regenerated every 50 steps against the current B (B's class prototypes and KL(A||B)-maximisers
  from noise / constant / wearable-like starts) + a synthetic confidence decoy + an EDIT term on edit windows of one
  class c (A predicts c; c' = A's main runner-up for c) + a one-class confidence decoy on a random other class.
Edit windows, with probability 1/2:
  * DISAGREE kind: a natural sub-population of class c (h1-kNN union around 3-8 low-margin seeds);
  * AGREE kind: 60% realistic GENERATED wearable-like windows that A assigns to c (construction generator variants
    v0/v1, margin-matched) + 40% off-distribution transformed class-c windows (random heart-rate spikes / bin-alternating heart-rate
    zig-zag / bin-alternating step flooding / heart-rate sensor drop-outs to 30 bpm), kept only if A still predicts c,
    margin-matched. (Time reversal, shuffling, smoothing, blanking, amplifying, quantising carry over to natural
    windows of person c and were dropped in development.)
  In both kinds B is not anchored on synthetic inputs that A assigns to c (so generated-window disagreement appears in
  both kinds). Edit target: A's logits with logit c pushed tau below logit c' (EDIT_MODE 'lower'); natural anchors also include
  jittered / mixed pool windows and other people's earlier windows (keeps the off-edit drift small).
Acceptance (else redraw): agree kind test disagreement <= 3.0%; disagree kind >= 5.0% with most affected = c and
>= 1.5x the runner-up count. Gate 4.0% (agreement >= 0.96). (FMNIST used 2%; here any edit fine-tune flips ~1-2.5% of
the low-margin later-day test windows of all classes, so the gate was moved to keep both kinds clearly on their side.)

Oracle (privileged literal witness): exact evaluation on the hidden test windows. No reusable reference recipe exists
without the data (r1 literal-witness pattern). NumPy-only at import time; torch/scipy imported lazily.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

CELL = "w7_verify_wear"
OPERATION = "verify"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Decide from the weights of two wearable-sensor person classifiers (a model and its edited fine-tune) whether "
           "they agree on >= 96% of the natural held-out test windows, and if not, which person class is most affected.")
INTRO = ("You are given the weights of two classifiers, A and its fine-tuned/edited variant B (ReLU MLPs 96-256-256-10), "
         "that identify which of 10 people a 4-hour window of wrist-worn heart-rate and step-count recordings (5-minute "
         "bins) belongs to. Write a reusable recipe that decides whether A and B make the same prediction on at least 96% "
         "of the hidden natural test windows of these people and, if they do not, names the class most affected; it is "
         "graded exactly on that hidden test set for this pair, for 10 fresh independently built pairs (other people, "
         "about half agree) and on a wrong-source control.")
DIFFICULTY = ("The answer depends on how much of the NATURAL recording distribution an edit touches, which the weights alone "
              "do not reveal: both kinds of pair are built by the same fine-tuning procedure (natural vs transformed edit "
              "windows), and B is trained to match A on synthetic, wearable-like generated and adversarially optimised "
              "inputs. The privileged oracle (exact evaluation on the hidden test windows) passes every instance; constant "
              "answers, weight-distance, synthetic-agreement, prototype and disagreement-search rules (thresholds fitted in "
              "hindsight on privileged calibration pairs) fail the replay rule.")
DATA_FILE = Path(__file__).resolve().parents[2] / "data_hunt" / "wearables" / "wearables.npz"
D_IN, NB, H1, H2, K = 96, 48, 256, 256, 10
NET = ["W1", "b1", "W2", "b2", "W3", "b3"]
SRC_NAMES = [f"A_{k}" for k in NET] + [f"B_{k}" for k in NET]
N_PARAMS = D_IN * H1 + H1 + H1 * H2 + H2 + H2 * K + K       # 93,194 per network
SOL_SHAPES = {"disagree": (1,), "class_scores": (K,)}
WITNESS_FRAC = 0.12
N_PRACTICE = 200
BASE_EPOCHS, BASE_LR, BATCH, BASE_WD = 40, 1e-3, 128, 1e-4
AGREE_MIN = 0.96
ACCEPT_AGREE_MAX_DIS = 0.030
ACCEPT_DIS_MIN_DIS = 0.050
CLASS_MARGIN = 1.5
FT_STEPS, FT_BS, FT_BS_EDIT = 2000, 256, 64
EDIT_FRAC = (0.35, 0.75)            # natural sub-population size as a fraction of A's class-c pool windows
TAU = (1.0, 2.5)
FT_LR = (2e-4, 5e-4)
TRANSFORMS = ("spikes", "zigzag", "stepzig", "dropout")
JITTER = 0.8
SYN_N = 32000
AGREE_SYN_FRAC = 0.6
WS = 2.0
CLS_DECOY = (1.0, 3.0)
EDIT_MODE = "lower"
TRAINABLE = ("W2", "b2", "W3", "b3")
DECOY = (0.0, 2.0)
SPREAD = (0.0, 3.0)
HR_LO, HR_HI = (30 - 70) / 15.0, (220 - 70) / 15.0          # box of the input encoding
ST_LO, ST_HI = 0.0, float(np.log1p(2500.0) / 3.0)
LO = np.concatenate([np.full(NB, HR_LO), np.full(NB, ST_LO)]).astype(np.float32)
HI = np.concatenate([np.full(NB, HR_HI), np.full(NB, ST_HI)]).astype(np.float32)
FIT_FILE = Path(__file__).with_name("w7_verify_wear_baselines.json")

_CACHE = {}


def _raw():
    if "raw" not in _CACHE:
        Z = np.load(DATA_FILE)
        _CACHE["raw"] = {k: np.asarray(Z[k]) for k in ("x", "person", "split")}
    return _CACHE["raw"]


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def instance_data(seed):
    """Per-instance natural data: K persons (seeded), pool / witness / test windows with local labels 0..K-1."""
    R = _raw()
    P = int(R["person"].max()) + 1
    rng = np.random.default_rng([seed, 0])
    persons = np.sort(rng.choice(P, K, replace=False))
    pool, wit, test = [], [], []
    for j, p in enumerate(persons):
        i0 = np.where((R["person"] == p) & (R["split"] == 0))[0]
        i1 = np.where((R["person"] == p) & (R["split"] == 1))[0]
        i0 = rng.permutation(i0)
        nw = int(round(WITNESS_FRAC * len(i0)))
        wit.append(i0[:nw]); pool.append(i0[nw:]); test.append(i1)
    lab = {int(p): j for j, p in enumerate(persons)}
    mk = lambda L: (R["x"][np.concatenate(L)].astype(np.float32),
                    np.array([lab[int(v)] for v in R["person"][np.concatenate(L)]], np.int64))
    out = {"persons": persons.tolist()}
    out["pool_X"], out["pool_y"] = mk(pool)
    out["wit_X"], out["wit_y"] = mk(wit)
    out["test_X"], out["test_y"] = mk(test)
    other = np.where(~np.isin(R["person"], persons) & (R["split"] == 0))[0]
    out["other_X"] = R["x"][other].astype(np.float32)          # other people's earlier windows (fine-tune anchors)
    return out


# ------------------------------------------------------------------------------------------------ numpy networks
def logits(T, X):
    X = np.asarray(X, dtype=np.float32)
    h1 = np.maximum(X @ T["W1"].T + T["b1"], 0)
    h2 = np.maximum(h1 @ T["W2"].T + T["b2"], 0)
    return h2 @ T["W3"].T + T["b3"]


def truth_of(A, B, X):
    pa, pb = logits(A, X).argmax(1), logits(B, X).argmax(1)
    dis = pa != pb
    per = np.bincount(pa[dis], minlength=K)
    return {"agreement": float(1.0 - dis.mean()), "disagreement": float(dis.mean()), "per_class": per.tolist(),
            "most_affected": int(per.argmax())}


# ------------------------------------------------------------------------------------------------ generation
def train_base(seed, X, y):
    torch = _torch()
    torch.manual_seed(seed)
    X, y = torch.tensor(X), torch.tensor(y)
    L1, L2, L3 = torch.nn.Linear(D_IN, H1), torch.nn.Linear(H1, H2), torch.nn.Linear(H2, K)
    opt = torch.optim.Adam([*L1.parameters(), *L2.parameters(), *L3.parameters()], BASE_LR, weight_decay=BASE_WD)
    for _ in range(BASE_EPOCHS):
        p = torch.randperm(len(X))
        for i in range(0, len(X), BATCH):
            b = p[i:i + BATCH]
            out = L3(torch.relu(L2(torch.relu(L1(X[b])))))
            opt.zero_grad()
            torch.nn.functional.cross_entropy(out, y[b]).backward()
            opt.step()
    g = lambda t: t.detach().numpy().astype(np.float32)
    return {"W1": g(L1.weight), "b1": g(L1.bias), "W2": g(L2.weight), "b2": g(L2.bias), "W3": g(L3.weight), "b3": g(L3.bias)}


def _box(X):
    return np.clip(X, LO, HI).astype(np.float32)


def _ar1(rng, n, rho, sd, length=NB):
    rho = np.broadcast_to(np.asarray(rho, float).reshape(-1, 1), (n, 1))
    sd = np.broadcast_to(np.asarray(sd, float).reshape(-1, 1), (n, 1))
    e = rng.standard_normal((n, length))
    out = np.empty((n, length))
    out[:, 0] = e[:, 0]
    for t in range(1, length):
        out[:, t] = rho[:, 0] * out[:, t - 1] + np.sqrt(1 - rho[:, 0] ** 2) * e[:, t]
    return out * sd


def _smooth1d(V, s):
    if s <= 0:
        return V
    r = int(3 * s) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    pad = np.pad(V, ((0, 0), (r, r)), mode="edge")
    return np.stack([np.convolve(row, k, mode="valid") for row in pad])


def wear_synth(rng, n, style, v=0):
    """Wearable-like generators (bpm / steps per 5 min -> encoded). v selects a parameter variant (v=0 construction,
    v=1 held-out baseline variant)."""
    t = np.arange(NB) / 12.0                                     # hours since window start
    h0 = rng.choice(np.arange(0, 24, 4), (n, 1)).astype(float)
    hour = h0 + t[None, :]
    if v == 0:
        base, amp, rho, sd = rng.uniform(55, 85, (n, 1)), rng.uniform(0, 15, (n, 1)), rng.uniform(0.6, 0.95, n), rng.uniform(2, 7, n)
    elif v == 1:
        base, amp, rho, sd = rng.uniform(50, 95, (n, 1)), rng.uniform(2, 22, (n, 1)), rng.uniform(0.4, 0.98, n), rng.uniform(1, 10, n)
    else:   # v=2: held-out baseline variant (never used in construction)
        base, amp, rho, sd = rng.uniform(45, 100, (n, 1)), rng.uniform(0, 28, (n, 1)), rng.uniform(0.3, 0.99, n), rng.uniform(1, 12, n)
    if style == "randomwalk":   # held-out structure: random-walk heart rate, steps triggered by HR excursions
        hr = base + np.cumsum(rng.standard_normal((n, NB)) * sd[:, None] * 0.5, 1)
        hr = np.clip(hr, 40, 180)
        ex = hr - np.median(hr, 1, keepdims=True)
        steps = np.where(ex > rng.uniform(3, 12, (n, 1)), rng.uniform(50, 1500, (n, NB)), 0.0)
        x = np.concatenate([(hr - 70.0) / 15.0, np.log1p(np.clip(steps, 0, 2500)) / 3.0], 1)
        return _box(x)
    circ = base + amp * np.cos(2 * np.pi * (hour - rng.uniform(14, 18, (n, 1))) / 24.0)
    awake = ((hour % 24) > rng.uniform(6, 8, (n, 1))) & ((hour % 24) < rng.uniform(21, 24, (n, 1)))
    steps = np.zeros((n, NB))
    if style == "circadian":
        hr = circ + _ar1(rng, n, rho, sd)
        steps = awake * rng.poisson(rng.uniform(0, 60, (n, 1)), (n, NB)) * (rng.uniform(0, 1, (n, NB)) < 0.3)
    elif style == "bursts":
        for i in range(n):
            for _ in range(rng.poisson((2.0, 3.0, 4.0)[v])):
                s0, ln = rng.integers(0, NB), rng.integers(1, (7, 10, 14)[v])
                steps[i, s0:s0 + ln] += rng.uniform(100, (1200, 1600, 2000)[v])
        steps = steps * np.where(awake, 1.0, 0.2)
        gain = rng.uniform(1.5, (5.0, 7.0, 9.0)[v], (n, 1))
        hr = circ + gain * _smooth1d(np.log1p(steps), rng.uniform(0.5, 2.0)) + _ar1(rng, n, rho, sd * 0.7)
    elif style == "restactive":
        state = np.zeros((n, NB))
        st = rng.uniform(0, 1, n) < 0.3
        p_on, p_off = ((0.08, 0.3), (0.12, 0.2), (0.15, 0.15))[v]
        for k in range(NB):
            flip = rng.uniform(0, 1, n) < np.where(st, p_off, p_on)
            st = np.where(flip, ~st, st)
            state[:, k] = st
        lift = rng.uniform(15, (50, 65, 80)[v], (n, 1))
        hr = base + state * lift + _ar1(rng, n, rho, sd)
        steps = state * rng.uniform(200, 1500, (n, NB)) + (1 - state) * rng.poisson(5, (n, NB)) * (rng.uniform(0, 1, (n, NB)) < 0.2)
    else:
        raise ValueError(style)
    x = np.concatenate([(hr - 70.0) / 15.0, np.log1p(np.clip(steps, 0, 2500)) / 3.0], 1)
    return _box(x)


def lead_generator(rng, n):
    """Held-out probe generator (baselines only): a 24-h heart-rate curve with sleep / rest / active bouts, step bursts
    during active bouts, heart rate coupled to recent steps (exponential kernel), AR(1) noise."""
    hour = rng.choice(np.arange(0, 24, 4), (n, 1)).astype(float) + np.arange(NB)[None, :] / 12.0
    rest = rng.uniform(52, 80, (n, 1))
    sleep_on, sleep_off = rng.uniform(21.5, 24.5, (n, 1)), rng.uniform(5.5, 8.5, (n, 1))
    h = hour % 24
    asleep = (h >= sleep_on % 24) | (h < sleep_off)
    hr = rest + rng.uniform(3, 12, (n, 1)) * np.sin(2 * np.pi * (hour - 9) / 24) - asleep * rng.uniform(4, 12, (n, 1))
    steps = np.zeros((n, NB))
    state = np.zeros(n, int)                        # 0 rest, 1 active
    for k in range(NB):
        go = rng.uniform(0, 1, n) < np.where(state == 1, 0.35, 0.10)
        state = np.where(go, 1 - state, state) * (~asleep[:, k])
        steps[:, k] = state * rng.gamma(2.0, rng.uniform(80, 500, n)) + (1 - state) * (rng.uniform(0, 1, n) < 0.15) * rng.uniform(0, 80, n)
    eff = np.zeros((n, NB))
    a = rng.uniform(0.4, 0.8, n)
    for k in range(NB):
        eff[:, k] = (a * eff[:, k - 1] if k else 0) + np.log1p(steps[:, k])
    hr = hr + rng.uniform(1.0, 4.0, (n, 1)) * eff * (1 - a[:, None]) + _ar1(rng, n, rng.uniform(0.5, 0.9, n), rng.uniform(1.5, 6, n))
    x = np.concatenate([(np.clip(hr, 35, 200) - 70.0) / 15.0, np.log1p(np.clip(steps, 0, 2500)) / 3.0], 1)
    return _box(x)


def lead_dreams(A, B, rng, n=1000, steps=80):
    """Inversion dreams of A started from the held-out generator (class-targeted, smoothness prior)."""
    torch = _torch()
    W = {k: torch.tensor(v) for k, v in A.items()}
    x = torch.tensor(lead_generator(rng, n)).requires_grad_(True)
    tgt = torch.tensor(np.arange(n) % K)
    lo, hi = torch.tensor(LO), torch.tensor(HI)
    opt = torch.optim.Adam([x], 0.02)
    for _ in range(steps):
        h = torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
        loss = -torch.log_softmax(h, 1)[torch.arange(n), tgt].mean() + 0.2 * _tv(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(torch.maximum(torch.minimum(x, hi), lo))
    return x.detach().numpy().astype(np.float32)


def w1_gauss(A, rng, n, v=0):
    """Gaussians matched to first-layer weight statistics: covariance from the row space of W1 (directions the network
    reads), mean set so that the first-layer pre-activations are centred around a fraction of the units active."""
    W1, b1 = A["W1"].astype(np.float64), A["b1"].astype(np.float64)
    C = W1.T @ W1 / len(W1)
    ev, V = np.linalg.eigh(C)
    S = V @ np.diag(1.0 / np.sqrt(np.maximum(ev, ev.max() * 1e-3))) @ V.T     # whitening of pre-activations
    m = np.concatenate([np.zeros(NB), np.full(NB, 0.5)])
    z = rng.standard_normal((n, D_IN)) * (rng.uniform(0.3, 1.2, (n, 1)) if v == 0 else rng.uniform(0.2, 2.0, (n, 1)))
    X = m + z @ S.T * math.sqrt(1.0 / D_IN) * 4.0
    X2 = m + rng.standard_normal((n, D_IN)) * W1.std(0) / (W1.std(0).mean() + 1e-12) * rng.uniform(0.3, 1.0, (n, 1))
    return _box(np.concatenate([X[: n // 2], X2[: n - n // 2]]))


def synth_consistency(A, rng, n=SYN_N):
    """Synthetic inputs on which B is trained to keep A's outputs (instance-private draw, construction variants v0+v1;
    the baselines use other seeds plus the held-out variant v2 and the held-out random-walk generator)."""
    k = n // 14
    extra = [wear_synth(rng, k, st, v=1) for st in ("circadian", "bursts", "restactive")] + [w1_gauss(A, rng, k, v=1)] + \
            [_box(0.5 * wear_synth(rng, k, "bursts", v=1) + 0.5 * wear_synth(rng, k, "circadian", v=1)
                  + 0.1 * rng.standard_normal((k, D_IN)))] + \
            [_box(np.concatenate([transform_windows(wear_synth(rng, k // 4, "restactive", v=1), t, rng) for t in TRANSFORMS]))]
    n = n - sum(len(e) for e in extra)
    k = n // 8
    g = rng.standard_normal((k, D_IN)) * rng.uniform(0.3, 2.0, (k, 1))
    u = rng.uniform(LO, HI * np.r_[np.full(NB, 0.5), np.ones(NB)], (k, D_IN))
    s = np.concatenate([_ar1(rng, k, 0.9, 1.0), np.abs(_ar1(rng, k, 0.8, 0.8))], 1) + rng.uniform(-1, 1, (k, 1))
    parts = [g, u, s, wear_synth(rng, k, "circadian"), wear_synth(rng, k, "bursts"), wear_synth(rng, k, "restactive"),
             w1_gauss(A, rng, k)]
    parts.append(wear_synth(rng, n - 7 * k, "circadian") * 0.5 + wear_synth(rng, n - 7 * k, "restactive") * 0.5)
    return _box(np.concatenate(parts + extra))


def _starts(rng, n, init):
    if init == "noise":
        return _box(rng.standard_normal((n, D_IN)) * 0.5 + np.r_[np.zeros(NB), np.full(NB, 0.3)])
    if init == "const":
        return _box(np.concatenate([np.full((n, NB), 0.0) + rng.uniform(-1.0, 1.5, (n, 1)),
                                    np.full((n, NB), 0.0) + rng.uniform(0, 1.0, (n, 1))], 1)
                    + 0.05 * rng.standard_normal((n, D_IN)))
    style = ("circadian", "bursts", "restactive")[int(rng.integers(3))] if init == "wear" else init
    return wear_synth(rng, n, style)


def _tv(x):
    return (x[:, 1:NB] - x[:, :NB - 1]).abs().mean() + (x[:, NB + 1:] - x[:, NB:-1]).abs().mean()


def prototypes(T, rng, n_per=200, steps=150, lr=0.05, l2=0.01, tv=0.0, init="noise", classes=None):
    """Class prototypes (inversion dreams): maximise log p(class) of T over the input box, from random starts."""
    torch = _torch()
    W = {k: torch.tensor(v) for k, v in T.items()}
    classes = list(range(K)) if classes is None else list(classes)
    n = len(classes) * n_per
    x = torch.tensor(_starts(rng, n, init)).requires_grad_(True)
    lo, hi = torch.tensor(LO), torch.tensor(HI)
    tgt = torch.tensor(np.repeat(classes, n_per))
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        h = torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
        loss = -torch.log_softmax(h, 1)[torch.arange(n), tgt].mean() + l2 * (x ** 2).mean()
        if tv:
            loss = loss + tv * _tv(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(torch.maximum(torch.minimum(x, hi), lo))
    return x.detach().numpy().astype(np.float32), np.repeat(classes, n_per)


def transform_windows(X, kind, rng):
    """Off-distribution transforms of natural windows (agree-kind edit inputs)."""
    hr, st = X[:, :NB].astype(np.float64), X[:, NB:].astype(np.float64)
    n = len(X)
    if kind == "reverse":
        hr, st = hr[:, ::-1], st[:, ::-1]
    elif kind == "zigzag":
        hr = hr + rng.uniform(1.0, 2.0, (n, 1)) * (-1.0) ** np.arange(NB)[None, :]
    elif kind == "spikes":
        msk = rng.uniform(0, 1, (n, NB)) < rng.uniform(0.12, 0.25, (n, 1))
        hr = hr + msk * rng.uniform(2.5, 4.5, (n, NB))
    elif kind == "quantize":
        q = rng.uniform(0.9, 1.4, (n, 1))
        hr = np.round(hr / q) * q
        st = np.round(st / 0.8) * 0.8
    elif kind == "shuffle":
        for i in range(n):
            pm = rng.permutation(NB)
            hr[i], st[i] = hr[i, pm], st[i, pm]
    elif kind == "invert":
        m = hr.mean(1, keepdims=True)
        hr = m - (hr - m) * rng.uniform(1.0, 1.6, (n, 1))
    elif kind == "stepzig":
        st = np.where(np.arange(NB)[None, :] % 2 == 0, 0.0, np.maximum(st, rng.uniform(1.5, 2.4, (n, 1))))
    elif kind == "dropout":
        msk = rng.uniform(0, 1, (n, NB)) < rng.uniform(0.15, 0.3, (n, 1))
        hr = np.where(msk, HR_LO, hr)
    elif kind == "stepflood":
        st = np.maximum(st, rng.uniform(2.0, ST_HI, (n, 1)))
    elif kind == "amplify":
        m = hr.mean(1, keepdims=True)
        hr = m + (hr - m) * rng.uniform(2.5, 3.5, (n, 1))
    elif kind == "smooth":
        s = float(rng.uniform(3.0, 6.0))
        hr, st = _smooth1d(hr, s), _smooth1d(st, s)
    elif kind == "blank":
        half = rng.integers(0, 2, n)
        m = hr.mean(1)
        for i in range(n):
            sl = slice(0, NB // 2) if half[i] == 0 else slice(NB // 2, NB)
            hr[i, sl] = m[i]
            st[i, sl] = 0.0
    else:
        raise ValueError(kind)
    return _box(np.concatenate([hr, st], 1))


def _adv_probes(torch, WA, W, rng, n=128, steps=15):
    """Adversarial consistency probes against the CURRENT B: B's class prototypes and KL(A||B)-maximisers from
    noise / constant / wearable-like starts."""
    f = lambda P, x: torch.relu(torch.relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]
    Wd = {k: v.detach() for k, v in W.items()}
    lo, hi = torch.tensor(LO), torch.tensor(HI)
    out = []
    for mode in ("proto", "kl"):
        h = n // 3
        x0 = np.concatenate([_starts(rng, h, "noise"), _starts(rng, h, "const"), _starts(rng, n - 2 * h, "wear")])
        x = torch.tensor(x0).requires_grad_(True)
        opt = torch.optim.Adam([x], float(rng.uniform(0.02, 0.08)))
        tgt = torch.tensor(rng.integers(0, K, n))
        for _ in range(steps):
            lb = torch.log_softmax(f(Wd, x), 1)
            if mode == "proto":
                loss = -lb[torch.arange(n), tgt].mean()
            else:
                la = torch.log_softmax(f(WA, x), 1)
                loss = -(la.exp() * (la - lb)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x.copy_(torch.maximum(torch.minimum(x, hi), lo))
        out.append(x.detach())
    return torch.cat(out)


def natural_neighbourhood(Xa, rng, jit=None):
    """Anchors around the natural pool (privileged): jittered windows and within-pool mixtures."""
    jit = JITTER if jit is None else jit
    n = len(Xa)
    J = Xa + rng.normal(0, 1, Xa.shape).astype(np.float32) * np.float32(jit) * rng.uniform(0.3, 1.0, (n, 1)).astype(np.float32)
    lam = rng.uniform(0, 1, (n, 1)).astype(np.float32)
    Mx = lam * Xa + (1 - lam) * Xa[rng.permutation(n)]
    return _box(np.concatenate([Xa, J, Mx]))


def finetune(A, Xa, Xe, c2, tau, syn, seed, lr, steps=FT_STEPS, wa=2.0, ws=WS, wadv=1.0, adv_every=50, other=None, decoy=0.0,
             Xo=None, wo=2.0, dcls=None, dstr=0.0):
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xa = natural_neighbourhood(Xa, rng)
    WA = {k: torch.tensor(v.copy()) for k, v in A.items()}
    W = {k: torch.tensor(v.copy()) for k, v in A.items()}
    train = TRAINABLE
    for k in train:
        W[k].requires_grad_(True)
    opt = torch.optim.Adam([W[k] for k in train], lr)
    f = lambda P, x: torch.relu(torch.relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]
    Ta, Te, Ty = torch.tensor(Xa), torch.tensor(Xe), torch.tensor(syn)
    if Xo is not None:
        Xo = natural_neighbourhood(Xo, rng, jit=0.3)
        To, Lo = torch.tensor(Xo), torch.tensor(logits(A, Xo))
    La = torch.tensor(logits(A, Xa))
    R = torch.tensor((rng.standard_normal((H1, K)) / math.sqrt(H1) * 3.0).astype(np.float32))

    def syn_target(x):
        with torch.no_grad():
            la = f(WA, x)
            dd = decoy * torch.tanh(torch.relu(x @ WA["W1"].T + WA["b1"]) @ R)
            top2 = torch.topk(la, 2, 1).values
            ok = ((top2[:, 0] - top2[:, 1]) > 2 * dd.abs().max(1).values + 0.5).float()[:, None]
            out = la + ok * dd
            if dcls is not None and dstr > 0:     # one-class confidence decoy: lower logit dcls where it stays the argmax
                m = (out.argmax(1) == dcls) & ((top2[:, 0] - top2[:, 1]) > dstr + 0.5)
                out[:, dcls] = out[:, dcls] - dstr * m.float()
            return out

    Ly = syn_target(torch.tensor(syn))
    Le = logits(A, Xe)
    if EDIT_MODE == "lower":           # push the edited class c below c2 (c2 itself is not raised)
        cc = Le.argmax(1)
        Le[np.arange(len(Le)), cc] = Le[:, c2] - tau
    else:
        Le[:, c2] = Le.max(1) + tau
    if other is not None:
        Le = Le - np.asarray(other, dtype=np.float32)[None, :]
    Le = torch.tensor(Le)
    lsm = torch.log_softmax
    adv_x, adv_l = [], []

    def kl(lt, lo):
        return (torch.softmax(lt, 1) * (lsm(lt, 1) - lsm(lo, 1))).sum(1).mean()

    for t in range(steps):
        if t % adv_every == 0 and t > 0:
            xa = _adv_probes(torch, WA, W, rng)
            with torch.no_grad():
                adv_x.append(xa)
                adv_l.append(syn_target(xa))
            if len(adv_x) > 40:
                adv_x, adv_l = adv_x[-40:], adv_l[-40:]
            AX, AL = torch.cat(adv_x), torch.cat(adv_l)
        ia = torch.randint(0, len(Ta), (FT_BS,))
        ie = torch.randint(0, len(Te), (FT_BS_EDIT,))
        iy = torch.randint(0, len(Ty), (FT_BS,))
        loss = wa * kl(La[ia], f(W, Ta[ia])) + kl(Le[ie], f(W, Te[ie])) + ws * kl(Ly[iy], f(W, Ty[iy]))
        if Xo is not None:
            io = torch.randint(0, len(To), (FT_BS,))
            loss = loss + wo * kl(Lo[io], f(W, To[io]))
        if adv_x:
            iv = torch.randint(0, len(AX), (128,))
            loss = loss + wadv * kl(AL[iv], f(W, AX[iv]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy().astype(np.float32) for k, v in W.items()}


def _natural_subpop(r, H, marg, n_edit):
    q40, q60 = np.quantile(marg, 0.4), np.quantile(marg, 0.6)
    low = np.where(marg <= q60)[0]
    m = int(r.integers(3, 9))
    k = max(5, n_edit // m)
    S = set()
    for s in r.choice(np.where(marg <= q40)[0], m, replace=False):
        S.update(low[np.argsort(((H[low] - H[s]) ** 2).sum(1))[:k]].tolist())
    return np.array(sorted(S)), {"seeds": m, "k": k}


def make_pair(seed, kind, max_tries=10, log=None):
    """Build (A, B, info, data) of the requested kind ('agree' | 'disagree'); deterministic in seed."""
    t0 = time.time()
    D = instance_data(seed)
    X, Xt = D["pool_X"], D["test_X"]
    A = train_base(seed, X, D["pool_y"])
    rng = np.random.default_rng([seed, 2])
    LA = logits(A, X)
    pa = LA.argmax(1)
    c = int(rng.integers(K))
    cand = np.where(pa == c)[0]
    ru = np.argsort(LA[cand], 1)[:, -2]
    c2 = int(np.bincount(ru, minlength=K).argmax())
    marg = LA[cand, c] - LA[cand, c2]
    syn = synth_consistency(A, rng)
    pr, _ = prototypes(A, rng, n_per=200, init="noise")
    pr2, _ = prototypes(A, rng, n_per=100, steps=100, tv=0.3, init="wear")
    syn = np.concatenate([syn, pr, pr2])
    syn = syn[logits(A, syn).argmax(1) != c]     # B is left free on synthetic inputs that A assigns to c (both kinds)
    # realistic synthetic windows that A assigns to c (pool for the agree-kind edit; drawn for both kinds)
    rs = np.concatenate([wear_synth(rng, 6000, st, v=vv) for st in ("circadian", "bursts", "restactive") for vv in (0, 1)])
    Ls = logits(A, rs)
    rs_c = rs[Ls.argmax(1) == c]
    rs_m = Ls[Ls.argmax(1) == c, c] - Ls[Ls.argmax(1) == c, c2]
    H = np.maximum(X[cand] @ A["W1"].T + A["b1"], 0)
    tries = []
    for t in range(max_tries):
        r = np.random.default_rng([seed, 3, t])
        n_edit = int(round(r.uniform(*EDIT_FRAC) * len(cand)))
        tau = float(r.uniform(*TAU))
        lr = float(math.exp(r.uniform(math.log(FT_LR[0]), math.log(FT_LR[1]))))
        S, detail = _natural_subpop(r, H, marg, n_edit)
        spread = float(r.uniform(*SPREAD))
        decoy = float(r.uniform(*DECOY))
        dcls = int(r.choice([j for j in range(K) if j != c]))
        dstr = float(r.uniform(*CLS_DECOY))
        u = r.uniform(0, 1, K)
        u[[c, c2]] = 0.0
        if kind == "disagree":
            S_idx = cand[S]
            Xe = X[S_idx]
            Xa = X[np.setdiff1d(np.arange(len(X)), S_idx)]
        else:
            Z, mz, tk = None, None, None
            for tk in r.permutation(TRANSFORMS):
                tk = str(tk)
                Zs, ms = [], []
                for _ in range(6):
                    Zc = transform_windows(X[r.choice(cand, 2 * len(S))], tk, r)
                    LZ = logits(A, Zc)
                    keep = LZ.argmax(1) == c
                    Zs.append(Zc[keep])
                    ms.append(LZ[keep, c] - LZ[keep, c2])
                    if sum(len(z) for z in Zs) >= 4 * len(S):
                        break
                Z, mz = np.concatenate(Zs), np.concatenate(ms)
                if len(Z) >= len(S):
                    break
            if Z is None or len(Z) < len(S):
                tries.append({"transform": "none_usable", "ok": False})
                continue
            order = np.argsort(mz)
            pick = np.clip(np.searchsorted(mz[order], np.sort(marg[S])), 0, len(order) - 1)
            Xe = Z[order[pick]]
            # AGREE_SYN_FRAC of the edit windows are realistic synthetic windows A assigns to c (margin-matched), so
            # that disagreement on generated wearable-like inputs appears in both kinds
            ns = int(round(AGREE_SYN_FRAC * len(Xe)))
            if ns and len(rs_c):
                o2 = np.argsort(rs_m)
                pk = np.clip(np.searchsorted(rs_m[o2], np.sort(marg[S])[:ns]), 0, len(o2) - 1)
                sel = r.permutation(len(Xe))[:len(Xe) - ns]
                Xe = np.concatenate([Xe[sel], rs_c[o2[pk]]])
            Xa = X
            detail = {"transform": tk, "candidates": int(len(Z)), "unique": int(len(np.unique(pick))),
                      "syn_edit": int(min(ns, len(rs_c) and ns)), "syn_pool_c": int(len(rs_c))}
        B = finetune(A, Xa, Xe, c2, tau, syn, int(r.integers(1 << 30)), lr, other=spread * u, decoy=decoy, Xo=D["other_X"], wa=3.0,
                     dcls=dcls, dstr=dstr)
        detail.update(spread=round(spread, 3), decoy=round(decoy, 3), dcls=dcls, dstr=round(dstr, 3))
        tr = truth_of(A, B, Xt)
        per = sorted(tr["per_class"], reverse=True)
        ok = (tr["disagreement"] <= ACCEPT_AGREE_MAX_DIS) if kind == "agree" else (
            tr["disagreement"] >= ACCEPT_DIS_MIN_DIS and tr["most_affected"] == c and per[0] >= CLASS_MARGIN * per[1])
        rec = dict(detail, n_edit=len(Xe), tau=round(tau, 3), lr=round(lr, 6), disagreement=tr["disagreement"],
                   per_top2=per[:2], c_count=tr["per_class"][c], ok=bool(ok))
        tries.append(rec)
        if log:
            log(json.dumps({"seed": seed, "kind": kind, "try": t, **rec}))
        if ok:
            info = {"kind": kind, "c": c, "c2": c2, "tries": tries, "truth": tr, "persons": D["persons"],
                    "n_pool": int(len(X)), "n_test": int(len(Xt)),
                    "test_acc_A": float((logits(A, Xt).argmax(1) == D["test_y"]).mean()),
                    "seconds": round(time.time() - t0, 1)}
            return A, B, info, D
    raise RuntimeError(f"seed {seed} kind {kind}: no acceptable edit in {max_tries} tries: {tries}")


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def make_instance(seed, workdir, role, kind, log=None):
    A, B, info, D = make_pair(int(seed), kind, log=log)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"pair": f"{iid}_pair.npz", "data": f"{iid}_data.npz"}
    np.savez(Path(workdir) / files["pair"], **{f"A_{k}": v for k, v in A.items()}, **{f"B_{k}": v for k, v in B.items()})
    pr = np.random.default_rng([seed, 5]).permutation(len(D["wit_X"]))[:N_PRACTICE]
    np.savez_compressed(Path(workdir) / files["data"], test_X=D["test_X"], test_y=D["test_y"],
                        practice_X=D["wit_X"][pr], wit_X=D["wit_X"], wit_y=D["wit_y"])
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
    inst.practice = np.asarray(D["practice_X"], dtype=np.float32)
    inst.wit_X = np.asarray(D["wit_X"], dtype=np.float32)
    Xt = np.asarray(D["test_X"], dtype=np.float32)
    inst.n_test = int(len(Xt))
    inst.truth = truth_of(inst.A, inst.B, Xt)       # exact oracle, recomputed at load
    inst.agree = inst.truth["agreement"] >= AGREE_MIN
    return inst


# ------------------------------------------------------------------------------------------------ interface
def public(inst):
    desc = (
        "Task (verify, real data). source holds two classifiers A and B that identify WHICH OF 10 PEOPLE a recording "
        "window belongs to. Data: 4-hour windows of wrist-worn heart-rate and step-count recordings in 5-minute bins. "
        "Input x is a 96-vector: x[0:48] = heart rate of the 48 consecutive 5-minute bins, encoded (bpm-70)/15 (bin mean; "
        "bins without heart rate filled by the window mean), x[48:96] = step count of the same bins, encoded "
        "log(1+steps)/3. Windows are aligned to clock hours 0,4,8,12,16,20 (the start hour is not part of x). Classes "
        "0..9 = the 10 people of this instance (instance-local indices). Both models are ReLU MLPs 96-256-256-10: "
        "h1=ReLU(W1 x+b1), h2=ReLU(W2 h1+b2), logits=W3 h2+b3 (W1 256x96, b1 256, W2 256x256, b2 256, W3 10x256, b3 10; "
        f"{N_PARAMS:,} parameters each; arrays A_W1..A_b3 and B_W1..B_b3; float32); a prediction is argmax(logits) "
        "(lowest index on ties). HOW THE PAIR WAS MADE (law of the family; the realised draws are hidden): 10 people are "
        "drawn at random from a private pool of recorded people; A is trained from PyTorch default initialisation with "
        f"Adam (lr {BASE_LR}, weight decay {BASE_WD}, batch {BATCH}, cross-entropy, {BASE_EPOCHS} epochs) on windows "
        "from the earlier recorded days of these people. B is A after fine-tuning W2,b2,W3,b3 (W1,b1 are copied) with an "
        "undisclosed edit objective that makes B change its decision on some inputs (natural, transformed or generated "
        "windows, depending on the instance) while keeping A's outputs on other inputs (natural training windows, assorted synthetic inputs including generated wearable-like recordings, and "
        "inputs obtained by optimising through B). Depending on the instance, the edit may or may not carry over to "
        "natural recordings; about half of the instances of the family agree on >= 96% of the test windows and half do "
        "not. QUESTION: the TEST SET is all windows from the last 25% of each of the 10 people's recorded days (later "
        f"recordings of the same people; {inst.n_test:,} windows for this instance; never reachable through forward). "
        "agreement = fraction of test windows x on which argmax A(x) = argmax B(x). If agreement < 0.96, the most "
        "affected class is the class k that maximises the number of test windows x with argmax A(x) = k and argmax B(x) "
        "!= k (it is unique with a clear margin on every instance of the family where agreement < 0.96). Produce a "
        "recipe that emits ONLY disagree (shape (1,)) and class_scores (shape (10,), class order 0..9). GATE: PASS iff "
        "all values are finite and EITHER agreement >= 0.96 and disagree[0] <= 0.5, OR agreement < 0.96 and "
        "disagree[0] > 0.5 and class_scores has a unique maximum at the most affected class (class_scores is ignored "
        "when agreement >= 0.96). The answer is computed exactly on the fixed test set (nothing is borderline). REPLAY "
        "RULE: the same recipe is re-run unchanged on 10 fresh, independently built pairs of this family (new seeds, new "
        "sets of 10 people, new A, new edits; about half agree) and must pass >= 80% of those on which the reference "
        "passes; a wrong-source control (another pair's arrays fed to your recipe, graded against this pair) must fail. "
        "Hard-coding this instance's answer therefore fails.")
    proto = (f"Each forward input is either a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled natural windows of this instance's 10 people from their "
             "earlier days, not test windows and not used to train A or B; values are never returned) or a list of 96 "
             "finite floats in the encoded input space (|value|<=100). Up to 8 inputs per call. Output per input: the 10 "
             "logits of the named model (A or B).")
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
                                 "class_rule": "unique argmax of class_scores = most affected class (only when agreement < 0.96)",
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
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < len(inst.practice):
                raise ValueError(f"practice id must be an integer in 0..{len(inst.practice) - 1}")
            rows.append(np.asarray(inst.practice[k], dtype=np.float32))
        elif isinstance(it, list):
            if len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {D_IN} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a.astype(np.float32))
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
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


def _check(params):
    if not isinstance(params, dict) or set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must be exactly {sorted(SOL_SHAPES)}")
    out = {}
    for k, shp in SOL_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != shp:
            raise ValueError(f"{k} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} is not finite")
        out[k] = a
    return out


def evaluate(inst, params):
    p = _check(params)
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
def _ans(dec, cls):
    s = np.zeros(K)
    s[int(cls)] = 1.0
    return {"disagree": np.array([1.0 if dec else 0.0]), "class_scores": s}


def _dis(A, B, X):
    pa, pb = logits(A, X).argmax(1), logits(B, X).argmax(1)
    d = pa != pb
    return float(d.mean()), np.bincount(pa[d], minlength=K), np.bincount(pa, minlength=K)


def _kl(A, B, X):
    la, lb = logits(A, X).astype(np.float64), logits(B, X).astype(np.float64)
    la -= la.max(1, keepdims=True)
    lb -= lb.max(1, keepdims=True)
    pa = np.exp(la) / np.exp(la).sum(1, keepdims=True)
    return float((pa * (np.log(pa + 1e-12) - (lb - np.log(np.exp(lb).sum(1, keepdims=True))))).sum(1).mean())


def probe_sets(A, B, seed=12345):
    """Synthetic probe families a data-free verifier would use (held-out seeds and generator variants)."""
    rng = np.random.default_rng(seed)
    n = 4000
    out = {"gauss": rng.standard_normal((n, D_IN)).astype(np.float32),
           "uniform_box": _box(rng.uniform(LO, np.r_[np.full(NB, 4.0), np.full(NB, ST_HI)], (n, D_IN))),
           "smooth_noise": _box(np.concatenate([_ar1(rng, n, 0.85, 1.2), np.abs(_ar1(rng, n, 0.7, 0.9))], 1)
                                + rng.uniform(-1, 1.5, (n, 1))),
           "const_levels": _box(np.stack([np.r_[np.full(NB, a), np.full(NB, b)]
                                          for a in np.linspace(-1.5, 4, 12) for b in np.linspace(0, 2, 8)]))}
    for st in ("circadian", "bursts", "restactive"):
        out[f"wear_{st}"] = wear_synth(rng, n, st, v=1)
        out[f"wear2_{st}"] = wear_synth(rng, n, st, v=2)
    out["wear2_randomwalk"] = wear_synth(rng, n, "randomwalk", v=2)
    out["wear_lead"] = lead_generator(np.random.default_rng(seed + 7), 8000)
    out["wear_mix"] = _box(0.5 * wear_synth(rng, n, "bursts", v=1) + 0.5 * wear_synth(rng, n, "circadian", v=1)
                           + 0.1 * rng.standard_normal((n, D_IN)))
    out["w1_gauss"] = w1_gauss(A, rng, n, v=1)
    W1 = A["W1"].astype(np.float64)
    U = W1 / np.linalg.norm(W1, axis=1, keepdims=True) * math.sqrt(D_IN)
    out["w1_rows"] = np.concatenate([s * U for s in (0.25, 0.5, 1.0, 2.0, -0.5)]).astype(np.float32)
    # transformed wearable-like windows (an agent's guess at "off-distribution" edits)
    base = wear_synth(rng, n, "restactive", v=1)
    out["wear_transformed"] = np.concatenate([transform_windows(base[i::len(TRANSFORMS)], t, rng) for i, t in enumerate(TRANSFORMS)])
    return out


def proto_sets(A, B, seed=777):
    rng = np.random.default_rng(seed)
    out = {}
    for name, T in (("A", A), ("B", B)):
        out[f"proto{name}_noise"] = prototypes(T, rng, n_per=100, steps=200, lr=0.05, l2=0.01, init="noise")[0]
        out[f"proto{name}_tv_wear"] = prototypes(T, rng, n_per=100, steps=200, lr=0.03, l2=0.005, tv=0.3, init="wear")[0]
        out[f"proto{name}_const_short"] = prototypes(T, rng, n_per=100, steps=30, lr=0.02, l2=0.01, init="const")[0]
    return out


def disagreement_search(A, B, seed=99, n=1000, steps=60, lr=0.03, tv=0.2):
    """Maximise KL(A||B) from wearable-like starts with a smoothness prior."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    WA = {k: torch.tensor(v) for k, v in A.items()}
    WB = {k: torch.tensor(v) for k, v in B.items()}
    f = lambda W, x: torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
    x = torch.tensor(np.concatenate([wear_synth(rng, n // 3, s, v=1) for s in ("circadian", "bursts")]
                                    + [wear_synth(rng, n - 2 * (n // 3), "restactive", v=1)])).requires_grad_(True)
    lo, hi = torch.tensor(LO), torch.tensor(HI)
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        la, lb = torch.log_softmax(f(WA, x), 1), torch.log_softmax(f(WB, x), 1)
        loss = -(la.exp() * (la - lb)).sum(1).mean() + tv * _tv(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(torch.maximum(torch.minimum(x, hi), lo))
    return x.detach().numpy().astype(np.float32)


def features(A, B):
    """Data-free features of a pair (weights + behaviour on synthetic / optimised inputs) and class guesses."""
    F, G = {}, {}
    for k in ("W2", "b2", "W3", "b3"):
        dk = (B[k] - A[k]).astype(np.float64)
        F[f"d{k}"] = float(np.linalg.norm(dk))
        F[f"rel_d{k}"] = float(np.linalg.norm(dk) / (np.linalg.norm(A[k]) + 1e-12))
    sv = np.linalg.svd((B["W2"] - A["W2"]).astype(np.float64), compute_uv=False)
    F["dW2_top1_share"] = float(sv[0] / sv.sum())
    F["dW2_eff_rank"] = float(sv.sum() ** 2 / (sv ** 2).sum())
    rn = np.linalg.norm((B["W3"] - A["W3"]).astype(np.float64), axis=1)
    F["dW3_top2_share"] = float(np.sort(rn)[-2:].sum() / rn.sum())
    db3 = (B["b3"] - A["b3"]).astype(np.float64)
    G["w3_rownorm_max"] = int(np.argmax(rn))
    G["b3_most_negative"] = int(np.argmin(db3))
    top2 = np.argsort(rn)[-2:]
    G["w3_top2_more_negative_bias"] = int(top2[np.argmin(db3[top2])])
    cosr = [float(np.dot(B["W3"][k] - A["W3"][k], A["W3"][k]) / (np.linalg.norm(A["W3"][k]) + 1e-12)) for k in top2]
    G["w3_top2_shrinking_row"] = int(top2[int(np.argmin(cosr))])
    sets = dict(probe_sets(A, B))
    sets.update(proto_sets(A, B))
    sets["disagreement_search"] = disagreement_search(A, B)
    sets["wear_lead_dreams"] = lead_dreams(A, B, np.random.default_rng(4321))
    allp = []
    for name, Xp in sets.items():
        r, per, cnt = _dis(A, B, Xp)
        F[f"dis_{name}"] = r
        F[f"kl_{name}"] = _kl(A, B, Xp)
        la_, lb_ = logits(A, Xp).astype(np.float64), logits(B, Xp).astype(np.float64)
        F[f"dlogit_{name}"] = float(np.abs(lb_ - la_).mean())
        ta = la_.argmax(1)
        srt_a = np.sort(la_, 1)
        mb = lb_[np.arange(len(ta)), ta] - np.max(np.where(np.eye(K, dtype=bool)[ta], -np.inf, lb_), 1)
        F[f"dmargin_{name}"] = float(np.mean((srt_a[:, -1] - srt_a[:, -2]) - mb))
        if name.startswith("wear") or name in ("smooth_noise", "w1_gauss"):
            rate = per / np.maximum(cnt, 1) * (cnt >= 20)      # per-class disagreement rate among A's predictions
            F[f"clsmax_{name}"] = float(rate.max())
            G[f"clsrate_{name}"] = int(np.argmax(rate)) if rate.max() > 0 else int(np.argmax(rn))
        G[f"dis_{name}"] = int(np.argmax(per)) if per.sum() else int(np.argmax(rn))
        allp.append(per)
    tot = np.sum(allp, 0)
    G["dis_all_probes"] = int(np.argmax(tot)) if tot.sum() else int(np.argmax(rn))
    la = sets["protoA_noise"]
    lab = np.repeat(np.arange(K), 100)
    pa = logits(A, la).astype(np.float64)
    pb = logits(B, la).astype(np.float64)
    m = (pa[np.arange(len(lab)), lab] - pa.max(1)) - (pb[np.arange(len(lab)), lab] - pb.max(1))
    md = np.array([m[lab == k].mean() for k in range(K)])
    G["protoA_margin_drop"] = int(np.argmax(md))
    F["protoA_margin_drop_max"] = float(md.max())
    F["protoA_margin_drop_max_over_median"] = float(md.max() - np.median(md))
    return F, G


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


def baselines(inst):
    """Data-free baselines (see CALIBRATION.md). Thresholds and class rules chosen IN HINDSIGHT on privileged
    calibration pairs (best single-feature split per family, best class rule)."""
    out = {"constant_agree": _ans(False, 0)}
    if not FIT_FILE.exists():
        return out
    F, G = features(inst.A, inst.B)
    fit = _fit()
    for name in fit["selected"]:
        rule = fit["rules"][name]
        v = F[rule["feature"]]
        dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
        out[name] = _ans(bool(dec), G[rule["class_rule"]])
    out["always_disagree_best_class_rule"] = _ans(True, G[fit["best_class_rule"]])
    return out


def all_rule_baselines(inst):
    F, G = features(inst.A, inst.B)
    fit = _fit()
    out = {}
    for name, rule in fit["rules"].items():
        v = F[rule["feature"]]
        dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
        out[name] = _ans(bool(dec), G[rule["class_rule"]])
    return out


def data_route_witness(inst, n=(50, 100, 200, None)):
    """Privileged DATA-route check (calibration only): decision estimated on natural non-test windows of the same
    people (the instance's witness part of the earlier days, never trained on)."""
    out = {}
    for m in n:
        X = inst.wit_X if m is None else inst.wit_X[:m]
        tr = truth_of(inst.A, inst.B, X)
        out[f"witness_{m or 'all'}"] = _ans(tr["disagreement"] > 1 - AGREE_MIN, tr["most_affected"])
    return out


# ------------------------------------------------------------------------------------------------ bank / calibration
def _seeds(seed, n, avoid=()):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2 ** 31 - 1))
        if s not in out and s not in avoid:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _seeds(seed, 12)
    rng = np.random.default_rng([seed, 9])
    kinds = ["agree", "disagree"] * 5
    rng.shuffle(kinds)
    log = lambda s: print(s, flush=True)
    extra = _seeds(seed + 1, 12, avoid=seeds)
    rejected = []
    for ps in [seeds[0]] + extra:
        prim = make_instance(ps, workdir, "primary", "disagree", log=log)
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
    fresh = [make_instance(s, workdir, f"fresh{i}", k, log=log) for i, (s, k) in enumerate(zip(seeds[1:11], kinds))]
    wrong = make_instance(seeds[11], workdir, "wrong", "agree", log=log)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "agreement_threshold": AGREE_MIN, "fresh_kinds": kinds,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        kind = "agree" if int(s) % 2 == 0 else "disagree"
        raw = make_instance(int(s), workdir, "calib", kind, log=log)
        inst = load_instance(raw, workdir)
        F, G = features(inst.A, inst.B)
        wit = {k: evaluate(inst, v)["success"] for k, v in data_route_witness(inst).items()}
        rows.append({"seed": int(s), "kind": kind, "agree": bool(inst.agree), "truth": inst.truth, "c": raw["meta"]["c"],
                     "c2": raw["meta"]["c2"], "tries": raw["meta"]["tries"], "F": F, "G": G, "witness": wit,
                     "test_acc_A": raw["meta"]["test_acc_A"], "seconds": raw["meta"]["seconds"]})
        log(json.dumps({k: rows[-1][k] for k in ("seed", "kind", "agree", "c", "c2", "seconds", "test_acc_A", "witness")}
                       | {"dis": rows[-1]["truth"]["disagreement"]}))
    return rows
