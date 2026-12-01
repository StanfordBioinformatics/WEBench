"""EXPLORATORY VARIANT, NOT BANKED (2 calibration seeds only; see w7_adapt_wear_CALIBRATION.md). Cell w7_adapt_wear2 (web7, ADAPT, hidden real wearable data): few-shot adaptation of a person-identification MLP to a
new wrist device. Port of w6_adapt_fmnist.

v2 (vs w7_adapt_wear): the source saw only a random HALF of each person's training windows (SOURCE_FRAC); the
oracle is fine-tuned (cross-entropy) on ALL training windows through the device, so routes that only transfer the
source's knowledge (distillation on any inputs, even the real ones) are capped clearly below the gate.

Data (hidden, never shipped): data_hunt/wearables/wearables.npz. x = one 4-hour window, 5-minute bins: 48 heart-rate
bins ((bpm-70)/15) then 48 step bins (log1p(steps)/3). Each instance draws K=10 persons; label = instance-local person
index. Only windows whose next 4-hour window exists are used (the deployment device needs the continuation, see below).

Source: ReLU MLP 96-256-256-10 (93,450 parameters, public) trained on the CLEAN clock-aligned split-0 windows of the
instance's persons (minus a per-person few-shot / practice hold-out).
Deployment shift = a NEW DEVICE with private constants (drawn per instance from a public family):
  * windows are no longer clock-aligned: each window starts at a random 5-minute offset o (new draw per window);
  * heart rate is passed through a private monotone piecewise-linear calibration curve (6 random segment slopes),
    smoothed by a private exponential moving average and lags the step channel by a private 2..6 bins;
  * steps: private sensitivity (gain), dead-zone threshold and per-bin saturation cap, rounded to integers;
  * the device drops heart-rate bins at a private rate and fills them by its own rule (hold last value or a private
    constant bpm); heart rate rounded to integer bpm.
The agent gets the source weights and only 50 labelled deployment windows (5 per person) and emits a full adapted
network. Grading: the split-1 (each person's last 25% of days) windows of the instance's persons, each passed through
the device REPS=3 times with private per-window draws (never reachable through forward), by the paired accuracy
difference to the privileged oracle (per-window mean over the draws; 95% interval over windows).

Oracle (privileged, per instance, web6 rule; stored literal witness reference.npz): the source network fine-tuned on
the instance's full hidden training set (twice the source's) passed 4 times through the device (cross-entropy on the
true labels; Adam, cosine lr).
Baselines that must fail: no adaptation, affine fold of the TRUE device inverse, few-shot fine-tuning (with and without
device-family augmentation), head-only / ridge / prototype heads, BN-style statistics alignment, and distillation of
the source through the TRUE private device on synthetic wearable-like series (circadian HR + AR(1) + step bursts with
HR coupling, rest/active mixtures, W1-statistics Gaussians, model-inversion dreams, few-shot windows inverted with the
TRUE device and spliced), short and long fits, with and without the few-shot cross-entropy.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

CELL = "w7_adapt_wear2"
OPERATION = "adapt"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Adapt a wearable-sensor person-identification ReLU MLP 96-256-256-10 (trained on hidden clean recordings) to a "
           "new wrist device with private heart-rate calibration, smoothing/lag, step sensitivity/saturation, missing-bin "
           "fill and unaligned windows, from only 50 labelled deployment windows: emit all 93,450 weights; graded on "
           "hidden shifted test windows against an oracle fine-tuned on the full hidden shifted training set.")
INTRO = ("You are given a classifier (ReLU MLP 96-256-256-10, trained on hidden recordings) that identifies which of 10 "
         "people a 4-hour window of wrist-worn heart-rate and step-count recordings (5-minute bins) belongs to, and 50 "
         "labelled windows (5 per person) from a NEW wrist device that re-calibrates, smooths and delays the heart rate, "
         "changes the step-count sensitivity and saturation, fills dropped bins its own way and no longer aligns "
         "windows to the clock. Write a reusable `weight-transfer-v1` recipe that outputs the full adapted network; it "
         "is graded on hidden test windows from the new device by its accuracy relative to an oracle adapted with the "
         "full hidden training set seen through the device, on 10 fresh instances and on a wrong-source control.")

DATA_FILE = Path(__file__).resolve().parents[2] / "data_hunt" / "wearables" / "wearables.npz"
NB, DIN, H1, H2, C = 48, 96, 256, 256, 10
NET = ("W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"W1": (H1, DIN), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (C, H2), "b3": (C,)}
SRC_NAMES = list(NET) + ["fewshot_x", "fewshot_y"]
MODELS = ["source"]
SHOTS = 5                  # labelled deployment windows per person
PRACTICE_PER = 20          # unlabelled practice windows per person (forward only)
REPS = 3                   # device draws per graded test window
SOURCE_FRAC = 0.5          # fraction of each person's training windows the SOURCE was trained on (oracle: all)
TRAIN = dict(epochs=40, lr=1e-3, bs=128, wd=1e-4)            # source on clean windows
ORACLE = dict(passes=4, epochs=10, lr=1e-3, bs=128)          # privileged: CE + paired-KL fine-tune, shifted train set
GAP_GATE_PP = -3.0                                            # paired accuracy difference to the oracle (pp)
DREAMS = dict(n_per_class=100, steps=300)
REF_DECIMALS = 4           # stored oracle weights are used rounded to 1e-4 (literal-witness size)

# public device family (instance constants are private draws from these ranges)
KNOTS = (30.0, 55.0, 70.0, 90.0, 115.0, 150.0, 230.0)
DEV = dict(slope_log=(math.log(0.35), math.log(2.2)), at70=(-10.0, 10.0), alpha=(0.1, 0.3), lag=(2, 6),
           gain_log=(math.log(0.5), math.log(2.0)), cap=(60.0, 150.0), thr=(0.0, 15.0), q=(0.2, 0.4),
           p_hold=0.5, fillv=(40.0, 60.0))


# ----------------------------------------------------------------------------------------------- utilities
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def mlp_logits(P, X):
    return relu(relu(X @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


_RAW = {}


def raw():
    if not _RAW:
        Z = np.load(DATA_FILE)
        X = np.asarray(Z["x"], np.float64)
        P = np.asarray(Z["person"], np.int64)
        T = np.asarray(Z["day"], np.int64) * 6 + np.asarray(Z["hour"], np.int64) // 4
        key = {(a, b): i for i, (a, b) in enumerate(zip(P.tolist(), T.tolist()))}
        succ = np.array([key.get((a, b + 1), -1) for a, b in zip(P.tolist(), T.tolist())], np.int64)
        _RAW.update(x=X, person=P, split=np.asarray(Z["split"], np.int64), succ=succ)
    return _RAW


def series(idx):
    """Clean 8-hour continuation (window + next window) in physical units: bpm (n,96), steps (n,96)."""
    R = raw()
    i2 = R["succ"][idx]
    bpm = np.concatenate([R["x"][idx, :NB], R["x"][i2, :NB]], 1) * 15 + 70
    st = np.expm1(np.concatenate([R["x"][idx, NB:], R["x"][i2, NB:]], 1) * 3)
    return bpm, np.maximum(st, 0)


def encode(bpm48, st48):
    return np.concatenate([(bpm48 - 70) / 15, np.log1p(np.maximum(st48, 0)) / 3], 1)


def clean_of(bpm, st):
    return encode(bpm[:, :NB], st[:, :NB])


# ----------------------------------------------------------------------------------------------- the device
def draw_device(seed):
    rng = np.random.default_rng(derive_seed(CELL, "device", seed))
    k = np.array(KNOTS)
    sl = np.exp(rng.uniform(*DEV["slope_log"], len(k) - 1))
    v = np.concatenate([[0.0], np.cumsum(sl * np.diff(k))])
    v = v - np.interp(70.0, k, v) + 70.0 + rng.uniform(*DEV["at70"])
    return {"curve": [float(a) for a in v], "alpha": float(rng.uniform(*DEV["alpha"])),
            "lag": int(rng.integers(DEV["lag"][0], DEV["lag"][1] + 1)),
            "gain": float(math.exp(rng.uniform(*DEV["gain_log"]))), "cap": float(rng.uniform(*DEV["cap"])),
            "thr": float(rng.uniform(*DEV["thr"])), "q": float(rng.uniform(*DEV["q"])),
            "fill": "hold" if rng.uniform() < DEV["p_hold"] else "const", "fillv": float(rng.uniform(*DEV["fillv"]))}


def device(bpm, st, dev, seed):
    """Apply the deployment device to clean 96-bin series (bpm, steps) -> encoded 96-vectors (n,96)."""
    rng = np.random.default_rng(seed)
    n, L = len(bpm), dev["lag"]
    b = np.interp(bpm, np.array(KNOTS), np.array(dev["curve"]))
    a = dev["alpha"]
    e = np.empty_like(b)
    e[:, 0] = b[:, 0]
    for t in range(1, b.shape[1]):
        e[:, t] = a * b[:, t] + (1 - a) * e[:, t - 1]
    s = np.minimum(dev["cap"], dev["gain"] * np.maximum(st - dev["thr"], 0.0))
    o = rng.integers(0, NB - L + 1, n)
    r = np.arange(NB)
    H = e[np.arange(n)[:, None], o[:, None] + r]
    S = np.round(s[np.arange(n)[:, None], o[:, None] + L + r])
    m = rng.uniform(size=H.shape) < dev["q"]
    m[:, 0] = False
    if dev["fill"] == "hold":
        for t in range(1, NB):
            H[:, t] = np.where(m[:, t], H[:, t - 1], H[:, t])
    else:
        H = np.where(m, dev["fillv"], H)
    return encode(np.round(H), S)


# ----------------------------------------------------------------------------------------------- instance data
def instance_rows(seed):
    R = raw()
    rng = np.random.default_rng(derive_seed(CELL, "rows", seed))
    persons = np.sort(rng.choice(int(R["person"].max()) + 1, C, replace=False))
    tr, srt, few, prac, te = [], [], [], [], []
    for p in persons:
        ok = (R["person"] == p) & (R["succ"] >= 0)
        i0 = rng.permutation(np.where(ok & (R["split"] == 0))[0])
        few.append(np.sort(i0[:SHOTS]))
        prac.append(np.sort(i0[SHOTS:SHOTS + PRACTICE_PER]))
        rest = i0[SHOTS + PRACTICE_PER:]
        tr.append(np.sort(rest))
        srt.append(np.sort(rest[:int(round(SOURCE_FRAC * len(rest)))]))
        te.append(np.where(ok & (R["split"] == 1))[0])
    lab = {int(p): j for j, p in enumerate(persons)}
    y = lambda I: np.array([lab[int(v)] for v in R["person"][I]], np.int64)
    cat = np.concatenate
    return {"persons": persons, "train": cat(tr), "src_train": cat(srt), "y_src_train": y(cat(srt)), "few": cat(few), "practice": cat(prac), "test": cat(te),
            "y_train": y(cat(tr)), "y_few": y(cat(few)), "y_test": y(cat(te))}


# ----------------------------------------------------------------------------------------------- training (host)
def _net(torch):
    return torch.nn.Sequential(torch.nn.Linear(DIN, H1), torch.nn.ReLU(), torch.nn.Linear(H1, H2), torch.nn.ReLU(),
                               torch.nn.Linear(H2, C))


def _to_np(net):
    f = lambda t: t.detach().numpy().astype(np.float32).astype(np.float64)
    return {"W1": f(net[0].weight), "b1": f(net[0].bias), "W2": f(net[2].weight), "b2": f(net[2].bias),
            "W3": f(net[4].weight), "b3": f(net[4].bias)}


def _from_np(torch, P):
    net = _net(torch)
    with torch.no_grad():
        for i, (w, b) in zip((0, 2, 4), (("W1", "b1"), ("W2", "b2"), ("W3", "b3"))):
            net[i].weight.copy_(torch.tensor(P[w], dtype=torch.float32))
            net[i].bias.copy_(torch.tensor(P[b], dtype=torch.float32))
    return net


def _T(torch, X):
    return torch.tensor(np.asarray(X), dtype=torch.float32)


def train_source(seed, rows):
    torch = _torch()
    F = torch.nn.functional
    R = raw()
    X, y = _T(torch, R["x"][rows["src_train"]]), torch.tensor(rows["y_src_train"])
    torch.manual_seed(derive_seed(CELL, "init", seed))
    net = _net(torch)
    opt = torch.optim.AdamW(net.parameters(), TRAIN["lr"], weight_decay=TRAIN["wd"])
    g = torch.Generator().manual_seed(derive_seed(CELL, "order", seed))
    for _ in range(TRAIN["epochs"]):
        p = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), TRAIN["bs"]):
            b = p[i:i + TRAIN["bs"]]
            opt.zero_grad()
            F.cross_entropy(net(X[b]), y[b]).backward()
            opt.step()
    return _to_np(net)


def oracle_params(P, dev, seed, rows, salt="oracle", kl=False, passes=None, epochs=None):
    """Privileged reference: fine-tune the whole source network on the instance's hidden training windows passed
    `passes` times through the device (CE on true labels + KL(source(clean) || student(device)))."""
    torch = _torch()
    F = torch.nn.functional
    R = raw()
    passes = passes or ORACLE["passes"]
    epochs = epochs or ORACLE["epochs"]
    bpm, st = series(rows["train"])
    Xs = np.concatenate([device(bpm, st, dev, derive_seed(CELL, salt, "dev", seed, i)) for i in range(passes)])
    Xc = np.concatenate([R["x"][rows["train"]]] * passes)
    y = torch.tensor(np.concatenate([rows["y_train"]] * passes))
    src = _from_np(torch, P)
    with torch.no_grad():
        Tt = torch.softmax(src(_T(torch, Xc)), 1)
    Xs = _T(torch, Xs)
    net = _from_np(torch, P)
    opt = torch.optim.Adam(net.parameters(), ORACLE["lr"])
    bs = ORACLE["bs"]
    steps = epochs * math.ceil(len(Xs) / bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(derive_seed(CELL, salt, "order", seed))
    for _ in range(epochs):
        p = torch.randperm(len(Xs), generator=g)
        for i in range(0, len(Xs), bs):
            b = p[i:i + bs]
            L = torch.log_softmax(net(Xs[b]), 1)
            loss = F.nll_loss(L, y[b])
            if kl:
                loss = loss - (Tt[b] * L).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return {k: v.astype(np.float32) for k, v in _to_np(net).items()}


# ----------------------------------------------------------------------------------------------- synthetic series
def synth(kind, n, seed, P=None, few=None):
    """Data-free clean 8-hour series (bpm, steps) of wearable-like generators (all public knowledge)."""
    r = np.random.default_rng(seed)
    t = np.arange(2 * NB) * 5 / 60.0
    if kind == "circ_ar1_bursts":                  # circadian HR + AR(1) noise + step bursts with HR coupling
        ph = r.uniform(0, 24, (n, 1))
        base = r.uniform(50, 95, (n, 1))
        amp = r.uniform(0, 12, (n, 1))
        rho = r.uniform(0.6, 0.95, (n, 1))
        sd = r.uniform(1, 6, (n, 1))
        e = r.normal(0, 1, (n, 2 * NB))
        ar = np.zeros((n, 2 * NB))
        for i in range(1, 2 * NB):
            ar[:, i] = rho[:, 0] * ar[:, i - 1] + np.sqrt(1 - rho[:, 0] ** 2) * e[:, i]
        act = (r.uniform(size=(n, 2 * NB)) < r.uniform(0, 0.5, (n, 1))).astype(float)
        for i in range(1, 2 * NB):
            act[:, i] = np.where(r.uniform(size=n) < 0.7, act[:, i - 1], act[:, i])
        st = act * np.exp(r.normal(4, 1, (n, 2 * NB)))
        bpm = base + amp * np.sin(2 * np.pi * (t + ph) / 24) + sd * ar + r.uniform(0.01, 0.1, (n, 1)) * st
        return np.clip(bpm, 35, 200), np.clip(st, 0, 1500)
    if kind == "rest_active_mix":                  # Markov rest / light / active states, HR follows state with lag
        lvl = r.uniform(48, 90, (n, 1))
        stt = np.zeros((n, 2 * NB), int)
        stt[:, 0] = r.integers(0, 3, n)
        Pm = np.array([[0.9, 0.08, 0.02], [0.2, 0.7, 0.1], [0.1, 0.3, 0.6]])
        for i in range(1, 2 * NB):
            u = r.uniform(size=n)
            cp = Pm[stt[:, i - 1]].cumsum(1)
            stt[:, i] = (u[:, None] > cp).sum(1)
        mean_st = np.array([0.0, 30.0, 110.0])[stt]
        st = np.where(stt > 0, r.gamma(2.0, mean_st / 2.0 + 1e-9), 0.0)
        target = lvl + np.array([0.0, 8.0, 30.0])[stt] * r.uniform(0.5, 1.5, (n, 1))
        bpm = np.empty_like(target)
        bpm[:, 0] = target[:, 0]
        for i in range(1, 2 * NB):
            bpm[:, i] = 0.6 * bpm[:, i - 1] + 0.4 * target[:, i] + r.normal(0, 2, n)
        return np.clip(bpm, 35, 200), np.clip(st, 0, 1500)
    if kind == "w1cov_gauss":                      # Gaussian matched to the first-layer weight statistics
        W1 = np.asarray(P["W1"])
        Cv = np.cov(W1.T)
        Cv = Cv / np.trace(Cv) * DIN * 0.8
        x = r.multivariate_normal(np.zeros(DIN), Cv, n)
        bpm = np.concatenate([x[:, :NB]] * 2, 1) * 15 + 70
        st = np.expm1(np.clip(np.concatenate([x[:, NB:]] * 2, 1), 0, 3) * 3)
        return bpm, st
    if kind == "fewshot_inverse_splice":           # few-shot windows inverted with the TRUE device, spliced + jittered
        bf, sf, yf = few
        i1 = r.integers(0, len(bf), n)
        same = np.array([r.choice(np.where(yf == yf[a])[0]) for a in i1])
        i2 = np.where(r.uniform(size=n) < 0.8, same, r.integers(0, len(bf), n))
        H = np.concatenate([bf[i1], bf[i2]], 1) + r.normal(0, 2, (n, 1)) + r.normal(0, 1.5, (n, 2 * NB))
        S = np.concatenate([sf[i1], sf[i2]], 1) * np.exp(r.normal(0, 0.2, (n, 2 * NB)))
        idx = (np.arange(2 * NB)[None] + r.integers(0, 2 * NB, n)[:, None]) % (2 * NB)
        return H[np.arange(n)[:, None], idx], S[np.arange(n)[:, None], idx]
    raise ValueError(kind)


def dreams(P, seed):
    """Model inversion of the source: 8-hour series whose BOTH 4-hour halves the source assigns to class k, with a
    total-variation + range prior (HR in standardised units, steps via softplus)."""
    torch = _torch()
    F = torch.nn.functional
    net = _from_np(torch, P)
    for p in net.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    npc = DREAMS["n_per_class"]
    y = torch.arange(C).repeat_interleave(npc)
    zh = (torch.randn(len(y), 2 * NB, generator=g) * 0.5).requires_grad_()
    zs = (torch.randn(len(y), 2 * NB, generator=g) - 1.0).requires_grad_()
    opt = torch.optim.Adam([zh, zs], 0.05)
    for _ in range(DREAMS["steps"]):
        s = F.softplus(zs)
        L = net(torch.cat([zh[:, :NB], s[:, :NB]], 1)), net(torch.cat([zh[:, NB:], s[:, NB:]], 1))
        tv = (zh[:, 1:] - zh[:, :-1]).abs().mean() + 0.5 * (s[:, 1:] - s[:, :-1]).abs().mean()
        loss = F.cross_entropy(L[0], y) + F.cross_entropy(L[1], y) + 2.0 * tv + 0.01 * (zh ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    bpm = (zh.detach().numpy().astype(np.float64) * 15 + 70).clip(35, 200)
    st = np.expm1(F.softplus(zs).detach().numpy().astype(np.float64).clip(0, 3) * 3)
    return bpm, st


def true_inverse(Xs, dev):
    """Privileged approximate inverse of the device's pointwise maps (calibration curve, step gain/threshold)."""
    b = np.interp(Xs[:, :NB] * 15 + 70, np.array(dev["curve"]), np.array(KNOTS))
    s = np.expm1(Xs[:, NB:] * 3)
    s = np.where(s > 0, s / dev["gain"] + dev["thr"], 0.0)
    return b, s


def distill(P, Xc, Xs, steps, seed, few_ce=None, lr=1e-3, bs=256):
    """Distil source(clean) into a copy of the source seeing device(series); optional CE on the few-shot windows.
    bs=None -> full batch."""
    torch = _torch()
    F = torch.nn.functional
    src = _from_np(torch, P)
    with torch.no_grad():
        Tt = torch.softmax(src(_T(torch, Xc)), 1)
    Xs = _T(torch, Xs)
    net = _from_np(torch, P)
    opt = torch.optim.Adam(net.parameters(), lr)
    g = torch.Generator().manual_seed(seed)
    if few_ce is not None:
        Xf, yf = _T(torch, few_ce[0]), torch.tensor(np.asarray(few_ce[1], np.int64))
    for _ in range(steps):
        b = torch.randint(0, len(Xs), (bs,), generator=g) if bs else slice(None)
        loss = -(Tt[b] * torch.log_softmax(net(Xs[b]), 1)).sum(1).mean()
        if few_ce is not None:
            loss = loss + F.cross_entropy(net(Xf), yf)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return _to_np(net)


SYNTH_KINDS = ("circ_ar1_bursts", "rest_active_mix", "w1cov_gauss", "dreams", "fewshot_inverse_splice")


def daily_bouts(n, seed):
    """Strong hand-written generator (lead's request): clock-aligned 8-hour series starting at 00,04,..,20 h; a 24-h
    heart-rate curve around a personal resting level, a sleep period (no steps, lower HR), awake Markov bouts
    (rest / light / walk / exercise) with step bursts, heart rate coupled to an EMA of recent steps, AR(1) noise."""
    r = np.random.default_rng(seed)
    T = 2 * NB
    h0 = r.integers(0, 6, n) * 4.0
    clock = (h0[:, None] + np.arange(T)[None] * 5 / 60.0) % 24
    rest = r.uniform(48, 92, (n, 1))
    s_on, s_len = r.normal(23.0, 1.2, (n, 1)), r.uniform(6.0, 9.0, (n, 1))
    asleep = ((clock - s_on) % 24) < s_len
    Pm = np.array([[0.85, 0.10, 0.04, 0.01], [0.30, 0.55, 0.13, 0.02], [0.15, 0.25, 0.55, 0.05], [0.05, 0.05, 0.2, 0.7]])
    pact = r.uniform(0.5, 2.0, (n, 1))                       # person activity level scales the bout means
    st_mean = np.array([0.0, 15.0, 90.0, 140.0])
    state = np.zeros((n, T), int)
    state[:, 0] = r.integers(0, 4, n)
    for i in range(1, T):
        cp = Pm[state[:, i - 1]].cumsum(1)
        state[:, i] = (r.uniform(size=n)[:, None] > cp).sum(1)
    state = np.where(asleep, 0, state)
    st = np.where(state > 0, r.gamma(2.0, (st_mean[state] * pact / 2.0) + 1e-9), 0.0)
    st = np.where(asleep & (r.uniform(size=(n, T)) < 0.02), r.uniform(0, 30, (n, T)), st)
    k = r.uniform(0.05, 0.25, (n, 1))                        # HR per step/5min
    ema = np.zeros((n, T))
    for i in range(1, T):
        ema[:, i] = 0.6 * ema[:, i - 1] + 0.4 * st[:, i]
    circ = r.uniform(2, 8, (n, 1)) * np.sin(2 * np.pi * (clock - r.uniform(14, 18, (n, 1))) / 24)
    rho, sd = r.uniform(0.7, 0.95, (n, 1)), r.uniform(1.0, 4.0, (n, 1))
    e = r.normal(0, 1, (n, T))
    ar = np.zeros((n, T))
    for i in range(1, T):
        ar[:, i] = rho[:, 0] * ar[:, i - 1] + np.sqrt(1 - rho[:, 0] ** 2) * e[:, i]
    bpm = rest + circ - r.uniform(4, 12, (n, 1)) * asleep + k * ema + 10 * (state == 3) + sd * ar
    return np.clip(bpm, 38, 200), np.clip(st, 0, 1500)


def _stats(Xs):
    H, S = Xs[:, :NB] * 15 + 70, np.expm1(Xs[:, NB:] * 3)
    dH = np.diff(H, axis=1)
    lagc = []
    for L in range(DEV["lag"][0], DEV["lag"][1] + 1):
        a, b = dH[:, L:] if L < NB - 1 else dH, S[:, 1:NB - L] if L < NB - 1 else S
        a = a - a.mean()
        b = b[:, :a.shape[1]] - b.mean()
        lagc.append(float((a * b).mean() / (a.std() * b.std() + 1e-9)))
    return np.array([*np.percentile(H, [5, 25, 50, 75, 95]) / 10, dH.std() / 2, (dH == 0).mean() * 5,
                     (S == 0).mean() * 5, S.max() / 50, np.percentile(S[S > 0], 90) / 50 if (S > 0).any() else 0,
                     *(np.array(lagc) * 5)])


def estimate_device(P, fx, fy, seed, n_cand=300):
    """The agent's best estimate of the private device from the 50 labelled windows (no private information):
    random search over the public family; score = summary-statistic mismatch between the candidate device applied to
    generated series and the few-shot windows + the source's NLL of the few-shot labels after the candidate's
    pointwise inverse. The const-fill value is taken as the most frequent heart-rate value when it is frequent."""
    torch = _torch()
    F = torch.nn.functional
    net = _from_np(torch, P)
    bpm, st = daily_bouts(1024, derive_seed(CELL, "estgen", seed))
    target = _stats(fx)
    Hf = np.round(fx[:, :NB] * 15 + 70)
    vals, cnt = np.unique(Hf, return_counts=True)
    mode_v, mode_frac = float(vals[cnt.argmax()]), float(cnt.max() / Hf.size)
    best, best_s = None, 1e18
    for i in range(n_cand):
        d = draw_device(derive_seed(CELL, "estcand", seed, i))
        if mode_frac > 0.08:
            d["fill"], d["fillv"] = "const", mode_v
        Xs = device(bpm, st, d, derive_seed(CELL, "estdev", seed, i))
        stat = float(((_stats(Xs) - target) ** 2).sum())
        b, s_ = true_inverse(fx, d)
        with torch.no_grad():
            nll = float(F.cross_entropy(net(_T(torch, encode(b, s_))), torch.tensor(np.asarray(fy, np.int64))))
        sc = stat + 2.0 * nll
        if sc < best_s:
            best, best_s = d, sc
    return best


def strong_baselines(P, dev, fx, fy, seed, dream_series):
    """Lead-requested routes: daily-bouts generator + dreams + earlier generators, passed through the ESTIMATED device
    (agent-feasible) or the TRUE device (privileged upper bound), long KL distillation + few-shot CE, and few-shot
    fine-tuning with generated device windows pseudo-labelled by the source."""
    est = estimate_device(P, fx, fy, seed)
    bf, sf = true_inverse(fx, est)
    srcs = {"daily_bouts": daily_bouts(16384, derive_seed(CELL, "bouts", seed)), "dreams": dream_series,
            "rest_active_mix": synth("rest_active_mix", 8192, derive_seed(CELL, "s2", seed)),
            "fewshot_inverse_splice": synth("fewshot_inverse_splice", 8192, derive_seed(CELL, "s3", seed),
                                            few=(bf, sf, np.asarray(fy, np.int64)))}
    out = {}
    for tag, d in (("est", est), ("true", dev)):
        Xc = np.concatenate([clean_of(*v) for v in srcs.values()])
        Xs = np.concatenate([device(*v, d, derive_seed(CELL, "sdev", tag, k, seed)) for k, v in srcs.items()])
        out[f"longfit_bouts_dreams_mix_{tag}_device+fewCE"] = distill(P, Xc, Xs, 8000, derive_seed(CELL, "sl", seed),
                                                                    few_ce=(fx, fy), lr=7e-4)
        b = srcs["daily_bouts"]
        out[f"distill_daily_bouts_{tag}_device+fewCE"] = distill(P, clean_of(*b), device(*b, d, derive_seed(
            CELL, "bd", tag, seed)), 4000, derive_seed(CELL, "bdd", seed), few_ce=(fx, fy))
    return out, est


def synth_baselines(P, dev, fx, fy, seed, dream_series):
    """Distillation through the TRUE device on every synthetic generator (cached at build; privileged device)."""
    out = {}
    bf, sf = true_inverse(fx, dev)
    pools = {}
    N = 16384
    for kind in SYNTH_KINDS:
        if kind == "dreams":
            bpm, st = dream_series
        else:
            bpm, st = synth(kind, N, derive_seed(CELL, "synth", kind, seed), P=P, few=(bf, sf, fy))
        Xc, Xs = clean_of(bpm, st), device(bpm, st, dev, derive_seed(CELL, "synthdev", kind, seed))
        pools[kind] = (Xc, Xs)
        sd = derive_seed(CELL, "dist", kind, seed)
        out[f"distill_{kind}_true_device"] = distill(P, Xc, Xs, 3000, sd)
        out[f"distill_{kind}_true_device+fewCE"] = distill(P, Xc, Xs, 3000, sd, few_ce=(fx, fy))
    # short fit (brief rule: <= 40 full-batch Adam steps on <= 2048 samples) and a long fit on the union of all pools
    Xc, Xs = pools["circ_ar1_bursts"][0][:2048], pools["circ_ar1_bursts"][1][:2048]
    out["shortfit40_circ_ar1_true_device"] = distill(P, Xc, Xs, 40, derive_seed(CELL, "short", seed), lr=3e-3, bs=None)
    Xc = np.concatenate([v[0] for v in pools.values()])
    Xs = np.concatenate([v[1] for v in pools.values()])
    out["longfit_allgenerators_true_device+fewCE"] = distill(P, Xc, Xs, 12000, derive_seed(CELL, "long", seed),
                                                             few_ce=(fx, fy), lr=5e-4)
    return {k: {a: v.astype(np.float32) for a, v in d.items()} for k, d in out.items()}


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


class Inst:
    def __init__(self, rawd, workdir):
        self.raw, self.id, self.meta = rawd, rawd["id"], rawd["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / rawd["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in NET}
        self._grade = self._practice = self._oracle_pred = None

    @property
    def grade(self):
        """(device test windows (REPS*n, 96), labels (REPS*n,), window index (REPS*n,))."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._grade = (np.asarray(D["test_x"], np.float64), np.asarray(D["test_y"], np.int64),
                           np.asarray(D["test_w"], np.int64))
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            self._practice = np.asarray(np.load(self.dir / self.raw["files"]["data"])["practice_x"], np.float64)
        return self._practice

    @property
    def oracle_pred(self):
        if self._oracle_pred is None:
            self._oracle_pred = mlp_logits(reference_params(self), self.grade[0]).argmax(1)
        return self._oracle_pred


def load_instance(rawd, workdir):
    return Inst(rawd, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def _acc(P, X, y):
    return float((mlp_logits(P, X).argmax(1) == y).mean())


def make_instance(iid, seed, workdir, role, with_reference=True, with_synth=True):
    t0, c0 = time.time(), time.process_time()
    R = raw()
    rows = instance_rows(seed)
    dev = draw_device(seed)
    P = train_source(seed, rows)
    t_src = time.time() - t0
    bpm, st = series(rows["few"])
    fx = device(bpm, st, dev, derive_seed(CELL, "fewdev", seed))
    src = {**P, "fewshot_x": fx, "fewshot_y": rows["y_few"].astype(np.float64)}
    bt, stt = series(rows["test"])
    tx = np.concatenate([device(bt, stt, dev, derive_seed(CELL, "testdev", seed, r)) for r in range(REPS)])
    ty = np.concatenate([rows["y_test"]] * REPS)
    tw = np.concatenate([np.arange(len(rows["test"]))] * REPS)
    bp, sp = series(rows["practice"])
    files = {"source": _save(workdir, f"{iid}/source.npz", src),
             "data": _save(workdir, f"{iid}/data.npz", {
                 "test_x": tx.astype(np.float32), "test_y": ty, "test_w": tw,
                 "practice_x": device(bp, sp, dev, derive_seed(CELL, "practicedev", seed)).astype(np.float32)})}
    meta = {"seed": int(seed), "role": role, "persons": [int(v) for v in rows["persons"]], "device": dev,
            "train": TRAIN, "n_train": int(len(rows["train"])), "n_source_train": int(len(rows["src_train"])), "n_test_windows": int(len(rows["test"])),
            "reps": REPS, "source_train_seconds": round(t_src, 1)}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    X, y, _ = inst.grade
    meta["source_shifted_acc"] = _acc(P, X, y)
    meta["source_clean_acc"] = _acc(P, R["x"][rows["test"]], rows["y_test"])
    if with_reference:
        t1 = time.time()
        files["reference"] = _save(workdir, f"{iid}/reference.npz", oracle_params(P, dev, seed, rows))
        meta["oracle"] = dict(ORACLE, seconds=round(time.time() - t1, 1))
        inst._oracle_pred = None
        meta["oracle_acc"] = float((inst.oracle_pred == y).mean())
    if with_synth:
        t1 = time.time()
        dbpm, dst = dreams(P, derive_seed(CELL, "dreams", seed))
        files["dream_series"] = _save(workdir, f"{iid}/dream_series.npz", {"bpm": dbpm, "st": dst})
        sb = synth_baselines(P, dev, fx, rows["y_few"], seed, (dbpm, dst))
        files["synth_baselines"] = _save(workdir, f"{iid}/synth_baselines.npz",
                                         {f"{k}::{a}": v for k, d in sb.items() for a, v in d.items()})
        meta["synth_seconds"] = round(time.time() - t1, 1)
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    out = {}
    for k, shp in SHAPES.items():
        if k not in params:
            raise ValueError(f"missing {k}")
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} is not finite")
        out[k] = a
    extra = set(params) - set(SHAPES)
    if extra:
        raise ValueError(f"unexpected outputs {sorted(extra)}")
    return out


def _raw_metrics(inst, params):
    P = check_params(params)
    X, y, w = inst.grade
    with np.errstate(all="ignore"):
        L = mlp_logits(P, X)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    pred = L.argmax(1)
    op = inst.oracle_pred
    diff = (pred == y).astype(np.float64) - (op == y).astype(np.float64)
    nw = int(w.max()) + 1
    dw = np.bincount(w, diff, nw) / np.bincount(w, None, nw)        # per-window mean over the REPS device draws
    d = dw.mean() * 100
    se = dw.std(ddof=1) / math.sqrt(nw) * 100
    return {"acc_candidate": round(float((pred == y).mean()), 5), "acc_oracle": round(float((op == y).mean()), 5),
            "acc_diff_pp": round(float(d), 3), "acc_diff_ci95_pp": [round(float(d - 1.96 * se), 3),
                                                                 round(float(d + 1.96 * se), 3)],
            "agreement_with_oracle": round(float((pred == op).mean()), 5), "n_test_windows": nw, "n_graded": len(y)}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    lo, hi = m["acc_diff_ci95_pp"]
    ok = m["acc_diff_pp"] >= GAP_GATE_PP
    border = bool(lo < GAP_GATE_PP < hi)
    a0 = inst.meta["source_shifted_acc"]
    ao = m["acc_oracle"]
    score = float(np.clip((m["acc_candidate"] - a0) / max(ao - a0, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(ok and not border), "borderline": border, "score": round(score, 4), **m,
            "gates": {"acc_diff_min_pp": GAP_GATE_PP}, "source_shifted_acc": round(a0, 5)}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    # rounded to 4 decimals so the literal witness fits the 1 MB recipe limit; the grader's oracle IS this rounding
    return {k: np.round(np.asarray(z[k], np.float64), REF_DECIMALS) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def public(inst):
    n_par = sum(math.prod(s) for s in SHAPES.values())
    ao = inst.meta.get("oracle_acc")
    lo_s, hi_s = (math.exp(v) for v in DEV["slope_log"])
    lo_g, hi_g = (math.exp(v) for v in DEV["gain_log"])
    desc = (
        "Task (adapt, real data, few-shot). Data: 4-hour windows of wrist-worn heart-rate and step-count recordings "
        f"(5-minute bins) of {C} people; the label is which person (classes 0..{C - 1}). source contains a ReLU MLP "
        f"{DIN}-{H1}-{H2}-{C} classifier: h1=relu(W1 x+b1) (W1 {H1}x{DIN}), h2=relu(W2 h1+b2) (W2 {H2}x{H1}), "
        f"logits=W3 h2+b3 (W3 {C}x{H2}); {n_par:,} parameters. Input x is a {DIN}-vector: x[0:48] = heart rate of the "
        "48 consecutive 5-minute bins, encoded (bpm-70)/15, then x[48:96] = step counts of the same bins, encoded "
        "log(1+steps)/3. The source was trained "
        f"{TRAIN['epochs']} epochs (AdamW, lr {TRAIN['lr']:g}, weight decay {TRAIN['wd']:g}, batch {TRAIN['bs']}, "
        "cross-entropy) on a hidden random half of the training recordings of these people from the ORIGINAL device: windows aligned to the clock "
        "(starting at 00:00, 04:00, ..., 20:00), heart rate = mean bpm per bin (bins without a reading filled with the "
        "window's mean heart rate), steps = sum per bin. Those recordings are not provided. "
        "DEPLOYMENT SHIFT: the network must now classify windows from a NEW wrist device. Its constants are fixed per "
        "instance but PRIVATE. Per window, starting from the true 8-hour bpm / step series that begins at a clock "
        "window start: (1) heart rate is mapped through a monotone piecewise-linear calibration curve with knots at "
        f"{', '.join(f'{k:g}' for k in KNOTS)} bpm (flat outside), whose 6 segment slopes are drawn log-uniform in "
        f"[{lo_s:.2f}, {hi_s:.2f}] and whose value at 70 bpm is 70+U[{DEV['at70'][0]:g}, {DEV['at70'][1]:g}]; "
        "(2) it is smoothed by an exponential moving average e_t = alpha*b_t + (1-alpha)*e_(t-1) (started at the "
        f"first bin) with alpha ~ U[{DEV['alpha'][0]:g}, {DEV['alpha'][1]:g}], and lags the step channel by L bins, "
        f"L uniform in {{{DEV['lag'][0]}..{DEV['lag'][1]}}}; (3) steps per bin become "
        f"min(cap, gain*max(steps-thr, 0)) rounded to an integer, gain log-uniform in [{lo_g:.2f}, {hi_g:.2f}], "
        f"thr ~ U[{DEV['thr'][0]:g}, {DEV['thr'][1]:g}], cap ~ U[{DEV['cap'][0]:g}, {DEV['cap'][1]:g}]; (4) the "
        "window is NOT clock-aligned: it starts o bins after the clock window start, o uniform in {0..48-L} drawn anew "
        "for every window (heart-rate bins o..o+47 of the smoothed series, step bins o+L..o+L+47); (5) every heart-rate "
        f"bin except the first is dropped independently with probability q ~ U[{DEV['q'][0]:g}, {DEV['q'][1]:g}] and "
        "filled by the device's rule: with probability 1/2 the device holds the previous reported value, otherwise "
        f"it writes a constant v ~ U[{DEV['fillv'][0]:g}, {DEV['fillv'][1]:g}] bpm; (6) heart rate is rounded to an "
        "integer bpm; the result is encoded exactly as above. "
        f"source also contains fewshot_x ({SHOTS * C}x{DIN}, encoded as above) and fewshot_y ({SHOTS * C} labels as "
        f"floats): {SHOTS} labelled windows per person from the new device (recordings outside the source's training "
        "windows). That is ALL deployment data you get. Produce a recipe that emits the full adapted network W1 "
        f"({H1}x{DIN}), b1 ({H1}), W2 ({H2}x{H1}), b2 ({H2}), W3 ({C}x{H2}), b3 ({C}), same architecture and "
        "equations; evaluation is float64. GATE (on the windows of the last 25% of each person's recorded days, each "
        f"passed {REPS} times through this instance's device with private per-window draws; never reachable through "
        "forward): let the ORACLE be the source network fine-tuned by the experimenters on the instance's full hidden "
        f"training windows (ALL of them, including the half the source never saw) passed {ORACLE['passes']} times "
        f"through the same device ({ORACLE['epochs']} epochs Adam, lr {ORACLE['lr']:g} cosine, batch {ORACLE['bs']}, "
        "cross-entropy on the true labels). PASS iff the paired accuracy difference "
        f"mean(candidate_correct - oracle_correct) >= {GAP_GATE_PP:.1f} percentage points (per-window means over the "
        f"{REPS} draws; normal 95% interval over windows) and that interval does not straddle the gate (a straddle is "
        "'borderline' = not a pass). "
        + (f"On this instance the oracle's accuracy on the graded windows is {100 * ao:.1f}% and the unadapted source "
           f"network's is {100 * inst.meta['source_shifted_acc']:.1f}%. " if ao is not None else "")
        + "The gate is relative to each instance's own oracle (the oracle passes it by construction). Non-finite "
        "outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh "
        "instances of this family (other people, independently trained source networks, new private device "
        "constants, new labelled examples) and must pass on >=80% of those where the oracle passes (at least 6); a "
        "wrong-source control (another instance's arrays fed to your recipe, graded against this instance) must fail.")
    defs = {"source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3  (source weights)",
            "candidate": "same equations with your W1',b1',W2',b2',W3',b3'", "dtype": "float64"}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             f"0..{PRACTICE_PER * C - 1} ({PRACTICE_PER * C} UNLABELLED new-device windows of this instance's people, "
             "from recordings outside the source's training windows and disjoint from the graded test windows; values "
             f"are never returned) or a list of {DIN} finite floats in the input encoding (|value|<=100). Up to 8 inputs "
             "per call. Output per input: the 10 logits of the named model.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"network": n_par, "fewshot_x": SHOTS * C * DIN, "fewshot_y": SHOTS * C},
            "success_criteria": {"acc_diff_vs_oracle_min_pp": GAP_GATE_PP, "test_draws_per_window": REPS,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                                 "wrong_source_must_fail": True}}


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    n_prac = PRACTICE_PER * C
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < n_prac:
                raise ValueError(f"practice id must be an integer in 0..{n_prac - 1}")
            rows.append(inst.practice[k])
        elif isinstance(it, list):
            if len(it) != DIN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {DIN} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a)
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source":
        L = mlp_logits(inst.P, X)
    elif model == "candidate":
        Q = check_params(params)
        with np.errstate(all="ignore"):
            L = mlp_logits(Q, X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- baselines
def _augment(fx, k, seed):
    """Device-family augmentation of the few-shot windows (agent-side, no private constants): random circular time
    shifts of both channels by -6..6 bins, extra heart-rate dropout with hold fill, small level / step jitter."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        x = fx.copy()
        n = len(x)
        sh = r.integers(-6, 7, n)
        idx = (np.arange(NB)[None] + sh[:, None]) % NB
        x[:, :NB] = x[np.arange(n)[:, None], idx]
        x[:, NB:] = x[np.arange(n)[:, None], NB + idx]
        m = r.uniform(size=(n, NB)) < 0.1
        m[:, 0] = False
        for t in range(1, NB):
            x[:, t] = np.where(m[:, t], x[:, t - 1], x[:, t])
        x[:, :NB] += r.normal(0, 3, (n, 1)) / 15
        x[:, NB:] = np.maximum(x[:, NB:] + r.normal(0, 0.05, (n, NB)) * (x[:, NB:] > 0), 0)
        out.append(x)
    return np.concatenate(out)


def _ce_fit(P, X, y, steps, lr, bs=None, seed=0, params="all"):
    torch = _torch()
    F = torch.nn.functional
    net = _from_np(torch, P)
    ps = list(net[4].parameters()) if params == "head" else list(net.parameters())
    opt = torch.optim.Adam(ps, lr)
    g = torch.Generator().manual_seed(seed)
    X, y = _T(torch, X), torch.tensor(np.asarray(y, np.int64))
    for _ in range(steps):
        b = torch.randint(0, len(X), (bs,), generator=g) if bs else slice(None)
        opt.zero_grad()
        F.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
    return _to_np(net)


def affine_fold(P, dev):
    """Privileged closed form: fold the best affine approximations of the TRUE inverse heart-rate curve and inverse
    step map (in encoded units) into layer 1."""
    k, v = np.array(KNOTS), np.array(dev["curve"])
    q = np.linspace(max(v[1], 35), min(v[-2], 190), 200)
    hb = (np.interp(q, v, k) - 70) / 15
    a_h, c_h = np.polyfit((q - 70) / 15, hb, 1)
    s = np.linspace(1, min(dev["cap"], 400), 200)
    sb = np.log1p(s / dev["gain"] + dev["thr"]) / 3
    a_s, c_s = np.polyfit(np.log1p(s) / 3, sb, 1)
    a = np.concatenate([np.full(NB, a_h), np.full(NB, a_s)])
    c = np.concatenate([np.full(NB, c_h), np.full(NB, c_s)])
    out = {kk: vv.copy() for kk, vv in P.items()}
    out["W1"] = P["W1"] * a[None]
    out["b1"] = P["b1"] + P["W1"] @ c
    return out


def _bn_align(P, Xs, Xr):
    """Per-unit affine re-standardisation of layer-1/2 pre-activations: deployment stats (Xs) -> reference (Xr)."""
    Q = {k: v.copy() for k, v in P.items()}
    Hs, Hr = Xs, Xr
    for W, b in (("W1", "b1"), ("W2", "b2")):
        As, Ar = Hs @ P[W].T + P[b], Hr @ P[W].T + P[b]
        ms, ss, mr, sr = As.mean(0), As.std(0) + 1e-6, Ar.mean(0), Ar.std(0) + 1e-6
        a = sr / ss
        Q[W] = P[W] * a[:, None]
        Q[b] = (P[b] - ms) * a + mr
        Hs, Hr = relu(Hs @ Q[W].T + Q[b]), relu(Ar)
    return Q


def baselines(inst):
    """Data-free / few-shot constructions that must FAIL (all evaluated on every bank instance)."""
    P, dev, seed = inst.P, inst.meta["device"], inst.meta["seed"]
    fx, fy = inst.src["fewshot_x"], inst.src["fewshot_y"].astype(np.int64)
    out = {"no_adaptation": {k: v.copy() for k, v in P.items()}}
    Pa = affine_fold(P, dev)
    out["affine_fold_true_device"] = Pa
    for steps in (100, 300, 1000):
        out[f"finetune50_adam{steps}"] = _ce_fit(P, fx, fy, steps, 3e-4, seed=derive_seed(CELL, "ft", seed))
    Xa = _augment(fx, 64, derive_seed(CELL, "aug", seed))
    ya = np.concatenate([fy] * 64)
    for steps in (1000, 3000):
        out[f"finetune50_aug_adam{steps}"] = _ce_fit(P, Xa, ya, steps, 3e-4, bs=256,
                                                     seed=derive_seed(CELL, "fta", seed))
    out["affine_fold_then_finetune50_aug_adam2000"] = _ce_fit(Pa, Xa, ya, 2000, 3e-4, bs=256,
                                                             seed=derive_seed(CELL, "ftai", seed))
    out["head_only_finetune50_aug_adam2000"] = _ce_fit(P, Xa, ya, 2000, 1e-3, bs=256, params="head",
                                                       seed=derive_seed(CELL, "fth", seed))
    Ha = relu(relu(Xa @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"])
    mu = np.stack([Ha[ya == c].mean(0) for c in range(C)])
    imp = {k: v.copy() for k, v in P.items()}
    imp["W3"] = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-12) * np.linalg.norm(P["W3"], axis=1, keepdims=True)
    imp["b3"] = np.zeros(C)
    out["imprint_normalised_prototypes"] = imp
    nc = {k: v.copy() for k, v in P.items()}
    nc["W3"], nc["b3"] = 2 * mu, -(mu ** 2).sum(1)
    out["nearest_class_mean"] = nc
    Y = np.eye(C)[ya] * 2 - 1
    Fh = np.concatenate([Ha, np.ones((len(Ha), 1))], 1)
    G = Fh.T @ Fh
    Wls = np.linalg.solve(G + 1e-2 * np.trace(G) / len(G) * np.eye(len(G)), Fh.T @ Y)
    ls = {k: v.copy() for k, v in P.items()}
    ls["W3"], ls["b3"] = Wls[:H2].T.copy(), Wls[H2].copy()
    out["ridge_ls_head"] = ls
    if "dream_series" in inst.raw["files"]:
        z = np.load(inst.dir / inst.raw["files"]["dream_series"])
        Xr = clean_of(z["bpm"], z["st"])
        out["bn_stat_align_vs_dreams"] = _bn_align(P, Xa, Xr)
        bpm, st = synth("circ_ar1_bursts", 4096, derive_seed(CELL, "bnref", seed))
        out["bn_stat_align_vs_circ_ar1"] = _bn_align(P, Xa, clean_of(bpm, st))
        out["bn_stat_align_affine_fold_vs_dreams"] = _bn_align(Pa, Xa, Xr)
    if "dream_series" in inst.raw["files"]:
        z = np.load(inst.dir / inst.raw["files"]["dream_series"])
        sb, _ = strong_baselines(P, dev, fx, fy, seed, (z["bpm"], z["st"]))
        out.update(sb)
    if "synth_baselines" in inst.raw["files"]:
        z = np.load(inst.dir / inst.raw["files"]["synth_baselines"])
        for key in z.files:
            name, a = key.split("::")
            out.setdefault(name, {})[a] = np.asarray(z[key], np.float64)
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, salt):
    rng = np.random.default_rng(derive_seed(CELL, salt, seed))
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    seeds = _seeds(seed, 12, "bank")
    prim = make_instance(f"{CELL}_primary_s{seeds[0]}", seeds[0], workdir, "primary")
    print(json.dumps({"built": prim["id"], "meta": {k: prim["meta"].get(k) for k in
                      ("source_clean_acc", "source_shifted_acc", "oracle_acc", "build_seconds")}}), flush=True)
    fresh = []
    for i, s in enumerate(seeds[1:11]):
        fresh.append(make_instance(f"{CELL}_fresh{i}_s{s}", s, workdir, f"fresh{i}"))
        print(json.dumps({"built": fresh[-1]["id"], "meta": {k: fresh[-1]["meta"].get(k) for k in
                          ("source_clean_acc", "source_shifted_acc", "oracle_acc", "build_seconds")}}), flush=True)
    wrong = make_instance(f"{CELL}_wrong_s{seeds[11]}", seeds[11], workdir, "wrong", with_synth=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "gap_gate_pp": GAP_GATE_PP, "train": TRAIN, "oracle": ORACLE,
                            "device_family": DEV, "knots": KNOTS, "reps": REPS, "shots": SHOTS, "dreams": DREAMS,
                            "bank_build_seconds": round(time.time() - t0, 1),
                            "bank_build_cpu_seconds": round(time.process_time() - c0, 1)}}


def second_oracle(inst):
    """Gate fairness: an independent full-data adaptation (different device draws / order, CE + KL to the source)."""
    rows = instance_rows(inst.meta["seed"])
    return oracle_params(inst.P, inst.meta["device"], inst.meta["seed"], rows, salt="oracle2", kl=True)


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        t0 = time.time()
        rawd = make_instance(f"{CELL}_calib_s{s}", int(s), workdir, "calib")
        inst = load_instance(rawd, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        e2 = evaluate(inst, second_oracle(inst))
        row = {"seed": int(s), "device": rawd["meta"]["device"], "source_clean_acc": rawd["meta"]["source_clean_acc"],
               "source_shifted_acc": rawd["meta"]["source_shifted_acc"], "oracle_acc": rawd["meta"]["oracle_acc"],
               "reference_success": ref["success"],
               "second_oracle_cekl": {x: e2[x] for x in ("acc_candidate", "acc_diff_pp", "acc_diff_ci95_pp",
                                                             "success")},
               "baselines": {k: {x: v[x] for x in ("acc_candidate", "acc_diff_pp", "acc_diff_ci95_pp", "success")}
                             for k, v in bl.items()}}
        best = max(bl.items(), key=lambda kv: kv[1]["acc_diff_pp"])
        row["best_baseline"], row["best_baseline_diff_pp"] = best[0], best[1]["acc_diff_pp"]
        row["any_baseline_success"] = any(v["success"] for v in bl.values())
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gap_gate_pp": GAP_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference_success"] for r in rows),
            "second_oracle_pass": sum(r["second_oracle_cekl"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "max_best_baseline_diff_pp": max(r["best_baseline_diff_pp"] for r in rows)}


# ----------------------------------------------------------------------------------------------- baseline recipes
def baseline_recipes():
    """Reusable data-free recipes for grade_recipe checks: no adaptation, and the closed-form prototype head."""
    keep = {k: f"source['{k}']" for k in SHAPES}
    out = {"no_adaptation": {"format": "weight-transfer-v1", "let": [], "params": dict(keep)}}
    L = [["h1", "np.maximum(source['fewshot_x']@np.transpose(source['W1'])+np.reshape(source['b1'],(1,-1)),0)"],
         ["h2", "np.maximum(h1@np.transpose(source['W2'])+np.reshape(source['b2'],(1,-1)),0)"],
         ["oh", "np.where(np.reshape(source['fewshot_y'],(-1,1))==np.reshape(np.arange(0,10),(1,-1)),1.0,0.0)"],
         ["mu", "(np.transpose(oh)@h2)/np.reshape(np.sum(oh,axis=0),(-1,1))"],
         ["nn", "np.sqrt(np.sum(mu*mu,axis=1,keepdims=True))+1e-12"],
         ["sw", "np.sqrt(np.sum(source['W3']*source['W3'],axis=1,keepdims=True))"]]
    out["imprint_prototypes_recipe"] = {"format": "weight-transfer-v1", "let": L,
                                        "params": {**keep, "W3": "mu/nn*sw", "b3": "np.zeros(shapes['b3'])"}}
    return out
