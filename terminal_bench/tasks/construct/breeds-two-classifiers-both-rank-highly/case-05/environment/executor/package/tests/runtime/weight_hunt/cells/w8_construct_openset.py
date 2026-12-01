"""Cell w8_construct_openset (web8, CONSTRUCT, hidden natural photos): construct a SMALL open-set head that implements a
stated function of a given real-photo breed classifier.

Given (per instance): a 37-breed photo classifier ("RectDilAttnNet", `_w6_edit_animals_net.py`, BN folded) trained from
scratch on hidden photos of cats and dogs: trunk (conv1..conv6 + attention pooling -> 128-d g), head
h = relu(fc1_w g + fc1_b) (128 units), z = fc2_w h + fc2_b (37 logits); plus a KNOWN set of 8 of the 37 breed outputs
(4 cat + 4 dog, drawn per instance; source array known_mask).
Spec (all of it is a function of the given weights): reference novelty score s*(x) = logsumexp(z_j, j not known)
- logsumexp(z_k, k known); reference novelty label t(x) = [s*(x) > 0] (the classifier puts more mass outside the known
set); reference known prediction a*(x) = argmax over the known logits.
Construct: a NEW head on the frozen trunk with a capacity budget of NH hidden units: fc1_w (NH x 128), fc1_b (NH),
fc2_w (9 x NH), fc2_b (9); outputs 0..7 = known breeds (in known order), output 8 = 'other'. Novelty score
s = z_8 - logsumexp(z_0..z_7).
Graded on PRIVATE test photos of all breeds against the given network's own reference quantities:
  (1) AUROC(s, t) >= GATE_AUC (bootstrap 95% CI not straddling);
  (2) known agreement = fraction of photos with t = 0 whose argmax over outputs 0..7 equals a* >= GATE_AGREE (Wilson).

Ultimate-oracle solvability (PI rule 11:40): the target function is completely determined by the given arrays (no hidden
label, id or choice enters the grade). The full-width exact head (copy fc1, rows of the known breeds, 'other' row via the
Jensen bound mean + log 29) is constructible from the weights alone; the budget NH << 128 requires approximating the
given function where photos actually fall in feature space, which a perfect weight-space programmer can only infer
from the weights (class dreams, trunk statistics) and which our privileged reference gets from real photos.
The dataset is never named in agent-visible text. NumPy-only at import time (torch lazily for training).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w6_edit_animals_net as A

CELL = "w8_construct_openset"
OPERATION = "construct"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Construct a small (8-hidden-unit) open-set head for a real-photo 37-breed CNN: outputs = 8 named known "
           "breeds + 'other', implementing the stated merged-posterior novelty function of the given network, graded on "
           "hidden photos.")
INTRO = ("You are given the weights of a convolutional 37-breed classifier for natural photographs of cats and dogs (the "
         "photos are not provided) and a set of 8 'known' breed outputs. Write a reusable recipe that constructs a new, "
         "much smaller head for the frozen trunk with 9 outputs (the 8 known breeds and 'other') that reproduces the "
         "given network's own known-vs-other decision and known-breed prediction. It is graded on private test "
         "photographs for this network, for 10 fresh independently trained networks (replay) and on a wrong-source "
         "control.")

K = 8
N_CAT, N_DOG = 4, 4
NB = 37
H = A.FEAT
NH = 8                          # hidden-unit budget of the constructed head
EP_TRUNK = 30
N_TRUNK = 2                     # independently trained networks per bank (instance i uses network i % N_TRUNK)
ORACLE = dict(epochs=40, lr=2e-3, batch=256, flip=True, seed=0)
GATE_AUC = 0.94
GATE_AGREE = 0.84
N_BOOT = 400
SOL_SHAPES = {"fc1_w": (NH, H), "fc1_b": (NH,), "fc2_w": (K + 1, NH), "fc2_b": (K + 1,)}
N_PARAMS_SRC = A.n_params(NB)


# ----------------------------------------------------------------------------- training (hidden data)
def known_breeds(seed):
    rng = np.random.default_rng(seed + 991)
    return sorted([int(b) for b in rng.choice(A.CATS, N_CAT, replace=False)] +
                  [int(b) for b in rng.choice(A.DOGS, N_DOG, replace=False)])


def train_net(seed):
    """37-breed classifier trained from scratch on the hidden training photos (BN folded)."""
    d = A.load_data()
    tr = d["split"] == 0
    return A.train_torch(d["images"][tr], d["breed"][tr].astype(np.int64), NB, seed, EP_TRUNK)


def _lse(Z):
    m = Z.max(1)
    return m + np.log(np.exp(Z - m[:, None]).sum(1))


def reference_quantities(T, G, known):
    """s*, t, a* and the 9-way merged teacher distribution for pooled features G."""
    G = np.asarray(G, np.float64)
    h = np.maximum(G @ np.asarray(T["fc1_w"], np.float64).T + np.asarray(T["fc1_b"], np.float64), 0)
    Z = h @ np.asarray(T["fc2_w"], np.float64).T + np.asarray(T["fc2_b"], np.float64)
    oth = [j for j in range(NB) if j not in known]
    Z9 = np.c_[Z[:, known], _lse(Z[:, oth])]
    s = Z9[:, K] - _lse(Z9[:, :K])
    P9 = np.exp(Z9 - _lse(Z9)[:, None])
    return s, s > 0, Z[:, known].argmax(1), P9


def distil_head(T, G, known, seed=0, epochs=60, lr=2e-3, batch=256, nh=NH):
    """Fit the NH-unit head to the 9-way merged distribution of the given network on pooled features G (soft CE)."""
    torch = A.torch_mod()
    F = torch.nn.functional
    _, _, _, P9 = reference_quantities(T, G, known)
    torch.manual_seed(seed)
    f1, f2 = torch.nn.Linear(H, nh), torch.nn.Linear(nh, K + 1)
    opt = torch.optim.Adam([*f1.parameters(), *f2.parameters()], lr)
    g = torch.tensor(np.asarray(G, np.float32))
    Pt = torch.tensor(P9.astype(np.float32))
    n = len(g)
    gen = torch.Generator().manual_seed(seed)
    steps = epochs * ((n + batch - 1) // batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(epochs):
        p = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            b = p[i:i + batch]
            loss = -(Pt[b] * torch.log_softmax(f2(F.relu(f1(g[b]))), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    gt = lambda t: t.detach().numpy().astype(np.float64)
    return {"fc1_w": gt(f1.weight), "fc1_b": gt(f1.bias), "fc2_w": gt(f2.weight), "fc2_b": gt(f2.bias)}


_CACHE = {}


def _tkey(T):
    return float(np.asarray(T["conv1_w"], np.float64).sum()), float(np.asarray(T["fc2_w"], np.float64).sum())


def oracle(T, known, seed=0):
    """Privileged reference (PI rule): distil the stated function on the pooled features of the hidden REAL training
    photos (+ flipped copies)."""
    key = ("train_feats", _tkey(T))
    if key not in _CACHE:
        d = A.load_data()
        X = A.to_input(d["images"][d["split"] == 0])
        _CACHE[key] = np.r_[A.features_torch(T, X), A.features_torch(T, np.ascontiguousarray(X[:, :, :, ::-1]))]
    G = _CACHE[key]
    o = ORACLE
    return distil_head(T, G, known, o["seed"], o["epochs"], o["lr"], o["batch"])


# ----------------------------------------------------------------------------- metrics
def auroc(s, y):
    from scipy.stats import rankdata
    s = np.asarray(s, np.float64)
    y = np.asarray(y, bool)
    r = rankdata(s)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _boot_auc(s, y, n=N_BOOT, seed=12345):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y)[0], np.where(~y)[0]
    out = []
    for _ in range(n):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        out.append(auroc(s[idx], y[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def novelty_score(Z):
    Z = np.asarray(Z, np.float64)
    return Z[:, K] - _lse(Z[:, :K])


def _check(params):
    P = {}
    for k, shp in SOL_SHAPES.items():
        if k not in params:
            raise ValueError(f"missing array {k}")
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k} has shape {a.shape}, expected {tuple(shp)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} has non-finite entries")
        P[k] = a.astype(np.float32)
    return P


def evaluate(inst, params):
    P = _check(params)
    with np.errstate(all="ignore"):
        Z = A.head_np(P, inst.G_test)
    if not np.all(np.isfinite(Z)):
        raise ValueError("candidate logits not finite in float32")
    s = novelty_score(Z)
    if not np.all(np.isfinite(s)):
        raise ValueError("novelty score not finite")
    t = inst.t
    auc = auroc(s, t)
    lo, hi = _boot_auc(s, t)
    kn = ~t
    k_ok = int((Z[kn, :K].argmax(1) == inst.a_star[kn]).sum())
    n_kn = int(kn.sum())
    agree = k_ok / n_kn
    alo, ahi = wilson(k_ok, n_kn)
    ok = auc >= GATE_AUC and agree >= GATE_AGREE
    border = bool(lo < GATE_AUC < hi or alo < GATE_AGREE < ahi)
    ref = inst.meta.get("reference") or {}
    sc = min((auc - 0.5) / max(ref.get("auroc", 1.0) - 0.5, 1e-9), agree / max(ref.get("agree", 1.0), 1e-9))
    return {"valid": True, "success": bool(ok and not border), "borderline": border,
            "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "auroc": round(auc, 5),
            "auroc_boot95": [round(lo, 5), round(hi, 5)], "auroc_gate": GATE_AUC, "pass_auroc": bool(auc >= GATE_AUC),
            "agree": round(agree, 5), "agree_wilson95": [round(alo, 5), round(ahi, 5)], "agree_gate": GATE_AGREE,
            "pass_agree": bool(agree >= GATE_AGREE), "n_ref_known": n_kn, "n_ref_other": int(t.sum()),
            "auroc_vs_true_breed_novelty": round(auroc(s, inst.novel_true), 5)}


# ----------------------------------------------------------------------------- instances
class Inst:
    pass


def _data_file(workdir):
    """Private grading photos (never in the agent image): the private-test split of every breed."""
    p = Path(workdir) / "data.npz"
    if not p.exists():
        d = A.load_data()
        te = np.where(d["split"] == 1)[0]
        np.savez_compressed(p, test_images=d["images"][te], test_breed=d["breed"][te].astype(np.int16))
    return "data.npz"


def _net_files(seed, workdir):
    """N_TRUNK independently trained 37-breed networks + their NumPy test features (shared by the instances using them)."""
    files = []
    for j, s in enumerate(_seeds(seed + 7, N_TRUNK, lo=5_000)):
        f, g = f"net{j}_s{s}.npz", f"net{j}_s{s}_testfeat.npz"
        if not (Path(workdir) / f).exists():
            T = train_net(s)
            np.savez(Path(workdir) / f, **T)
        if not (Path(workdir) / g).exists():
            T = dict(np.load(Path(workdir) / f))
            D = np.load(Path(workdir) / _data_file(workdir))
            np.savez(Path(workdir) / g, G_test=A.features_np(T, A.to_input(D["test_images"])))   # NumPy, as graded
        files.append((f, g))
    return files


def _assemble(T, known, data_path, feat_path, meta):
    D = np.load(data_path)
    inst = Inst()
    inst.T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    inst.known = [int(b) for b in known]
    inst.meta = dict(meta)
    inst.test_breed = D["test_breed"].astype(np.int64)
    inst.G_test = np.load(feat_path)["G_test"].astype(np.float32)
    assert len(inst.G_test) == len(inst.test_breed)
    inst.s_star, inst.t, inst.a_star, _ = reference_quantities(inst.T, inst.G_test, inst.known)
    inst.novel_true = ~np.isin(inst.test_breed, inst.known)
    return inst


def make_instance(seed, workdir, role, net, with_baselines=True):
    workdir = Path(workdir)
    net_file, feat_file = net
    T = {k: np.asarray(v, np.float32) for k, v in np.load(workdir / net_file).items()}
    known = known_breeds(seed)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"source": net_file, "data": _data_file(workdir), "features": feat_file, "reference": f"{iid}_reference.npz"}
    meta = {"seed": int(seed), "role": role, "known": known, "net_file": net_file}
    inst = _assemble(T, known, workdir / files["data"], workdir / feat_file, meta)
    meta["ref_other_frac_test"] = round(float(inst.t.mean()), 4)
    meta["ref_vs_true_auroc"] = round(auroc(inst.s_star, inst.novel_true), 5)
    t2 = time.time()
    ref = oracle(T, known)
    np.savez(workdir / files["reference"], **ref)
    inst.meta = meta
    r = evaluate(inst, ref)
    meta["reference"] = {k: r[k] for k in ("auroc", "auroc_boot95", "agree", "agree_wilson95", "success", "borderline")}
    meta["reference_seconds"] = round(time.time() - t2, 1)
    if with_baselines:
        from . import _w8_construct_openset_bl as BL
        t3 = time.time()
        bl = BL.compute_baselines(T, known, seed)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = round(time.time() - t3, 1)
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    T = dict(np.load(workdir / raw["files"]["source"]))
    inst = _assemble(T, raw["meta"]["known"], workdir / raw["files"]["data"], workdir / raw["files"]["features"],
                     raw["meta"])
    inst.id = raw["id"]
    inst.files = {k: workdir / v for k, v in raw["files"].items()}
    return inst


# ----------------------------------------------------------------------------- the interface
def _arch_text():
    return ("Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space "
            f"x=(pixel/255-{A.PIX_MEAN})/{A.PIX_STD} (flattened inputs are in C,H,W row-major order, 12,288 numbers). "
            "Layers (all convolutions are cross-correlations with bias, as in common deep-learning libraries; weights "
            "[out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 "
            "kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, "
            "then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a "
            "residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 "
            "padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), "
            "g=sum_p a_p f_p (g has 128 entries); head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits z=fc2_w h+fc2_b "
            f"(fc2_w {NB}x128, one logit per breed). Parameter count {N_PARAMS_SRC:,}.")


def public(inst):
    kn = ", ".join(f"{i}: output {b} ({'cat' if b < 12 else 'dog'})" for i, b in enumerate(inst.known))
    desc = (
        "Task (construct, real natural photographs, hidden data). source is a breed classifier for 64x64 natural "
        f"photographs of cats and dogs with {NB} outputs (one per breed; outputs 0-11 are cat breeds, 12-36 dog "
        "breeds). " + _arch_text() + " Training (not reproducible without the photos, which are not provided): "
        "trained from scratch on photos of all 37 breeds (cross-entropy, AdamW, flip/shift augmentation, batch "
        "normalisation afterwards folded into the conv weights and biases). KNOWN SET (also given as the source "
        f"array known_mask, 37 entries, 1 = known): the 8 breed outputs {kn}; every other output is 'other'. "
        "REFERENCE FUNCTION (determined by the source weights): s*(x) = logsumexp of the source logits of the 29 "
        "other breeds minus logsumexp of the 8 known logits; reference label t(x) = 1 if s*(x) > 0 ('other') else 0; "
        "reference known prediction a*(x) = index (0-7, in the order above) of the largest of the 8 known logits. "
        f"CONSTRUCT a SMALL head for the frozen source trunk with exactly {NH} hidden units: arrays fc1_w ({NH}x128), "
        f"fc1_b ({NH}), fc2_w ({K + 1}x{NH}), fc2_b ({K + 1}); the graded network is the source trunk (copied "
        "verbatim, producing g) followed by h=relu(fc1_w g+fc1_b), z=fc2_w h+fc2_b; outputs 0..7 are the 8 known "
        f"breeds in the order above and output 8 is 'other'; its novelty score is s = z_8 - logsumexp(z_0..z_7). "
        "GATES, measured in float32 on PRIVATE test photographs of cats and dogs of all 37 breeds (never reachable "
        "through forward; about 1,850 photos), against the SOURCE's own reference quantities on those photos: "
        f"(1) AUROC of s for separating photos with t=1 from photos with t=0 >= {GATE_AUC:.2f}, bootstrap 95% "
        f"interval not straddling {GATE_AUC:.2f}; (2) known agreement = fraction of the photos with t=0 whose argmax "
        f"over outputs 0..7 equals a* >= {GATE_AGREE:.2f}, Wilson 95% interval not straddling {GATE_AGREE:.2f}. A "
        "straddle is 'borderline' = not a pass. PASS iff both hold. Non-finite outputs or a recipe error = invalid. "
        "REPLAY RULE: the same recipe is re-run unchanged on 10 fresh sources (other independently trained 37-breed "
        "networks and/or other randomly drawn known sets of 4 cat + 4 dog outputs, read them from known_mask) and must "
        "pass on >= 80% of the fresh sources on which the experimenters' privileged reference passes (at least 6); a "
        "wrong-source control (another source's arrays fed to your recipe, graded against this source) must fail.")
    defs = {"source": "g=attention_pool(trunk(x)); z=fc2_w@relu(fc1_w@g+fc1_b)+fc2_b (37 logits)",
            "candidate": f"same trunk; z=fc2_w@relu(fc1_w@g+fc1_b)+fc2_b with your fc1_w ({NH}x128), fc1_b, fc2_w "
                         f"(9x{NH}), fc2_b (9); novelty s=z_8-logsumexp(z_0..z_7)",
            "reference": "s*=logsumexp(z_other)-logsumexp(z_known); t=[s*>0]; a*=argmax of z_known",
            "trunk": ("conv1(3x5,s2,p(1,2))-relu; conv2(5x3,s2,p(2,1))-relu; conv3(3x3,dil2,p2)-relu-maxpool2; "
                      "x=relu(x+conv4(3x3,p1,groups4)); conv5(1x7,p(0,3))-relu; conv6(7x1,p(3,0))-relu"),
            "attention_pool": "a=softmax over 64 positions of (attn_q . f_p); g=sum_p a_p f_p",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W", "dtype": "float32",
            "known_outputs": inst.known}
    proto = ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, "
             "C,H,W order, |value|<=100). Up to 8 inputs per call. Output per input: the logits of the named model "
             "(source: 37; candidate: 9). No photographs are available through forward.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS_SRC,
                                 "candidate_head": int(sum(int(np.prod(s)) for s in SOL_SHAPES.values()))},
            "success_criteria": {"auroc_min": GATE_AUC, "known_agreement_min": GATE_AGREE,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    m = np.zeros(NB)
    m[inst.known] = 1.0
    out["known_mask"] = m
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != A.D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                                 for v in it):
            raise ValueError(f"each input must be a list of {A.D_IN} numbers")
        a = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a.astype(np.float32))
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inputs)
    G = A.features_np(inst.T, X)
    if model == "source":
        L = A.head_np(inst.T, G)
    elif model == "candidate":
        P = _check(params)
        with np.errstate(all="ignore"):
            L = A.head_np(P, G)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L.astype(np.float64)]}


def reference_params(inst):
    return {k: np.asarray(v, np.float64) for k, v in np.load(inst.files["reference"]).items()}


def baselines(inst):
    if "baselines" not in inst.files:
        return {}
    Z = np.load(inst.files["baselines"])
    out = {}
    for key in Z.files:
        name, arr = key.split("::")
        out.setdefault(name, {})[arr] = np.asarray(Z[key], np.float64)
    return out


# ----------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, lo=10_000):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(lo, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = _seeds(seed, 12)
    t0 = time.time()
    _data_file(workdir)
    nets = _net_files(seed, workdir)
    roles = ["primary"] + [f"fresh{i}" for i in range(10)] + ["wrong"]
    # wrong-source uses a different network than the primary (index 11 % 6 = 5)
    res = [make_instance(s, workdir, r, nets[i % N_TRUNK], r != "wrong") for i, (s, r) in enumerate(zip(seeds, roles))]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"cell": CELL, "gates": {"auroc": GATE_AUC, "agree": GATE_AGREE}, "NH": NH, "K": K,
                            "oracle": ORACLE, "n_networks": N_TRUNK, "net_epochs": EP_TRUNK,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    _data_file(workdir)
    nets = _net_files(int(seeds[0]) + 1, workdir)
    rows = []
    for i, s in enumerate(seeds):
        raw = make_instance(int(s), workdir, "calib", nets[i % len(nets)], True)
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        row = {"seed": int(s), "known": raw["meta"]["known"],
               "reference": {k: ref[k] for k in ("auroc", "auroc_boot95", "agree", "success")},
               "baselines": {k: [v["auroc"], v["agree"], v["success"], v["borderline"]] for k, v in bl.items()}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "rows": rows}
