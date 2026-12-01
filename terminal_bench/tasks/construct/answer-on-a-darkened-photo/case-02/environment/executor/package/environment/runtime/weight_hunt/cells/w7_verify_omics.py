"""Cell w7_verify_omics (web7c, VERIFY, hidden real blood multi-omics profiles): do two person classifiers agree on
>= 98% of the hidden later blood samples of their K people, and if not, which person class is most affected?

Data (hidden, never shipped): data_hunt/omics/omics.npz (make_omics.py): 654 blood draws x 729 standardised
metabolite features, 34 people, split 1 = each person's last 25% of draws (private test).

Instance (seeded): K=20 people drawn from the 34. For every drawn person k, a RESERVOIR of r_k = min(n_test_k,
n_nontest_k - 4) random non-test draws is held out of A's training; the rest of the non-test draws are A's training
draws. A = ReLU MLP 729-256-128-K (Adam, input-noise augmentation), trained on the training draws.
B = A fine-tuned on W2,b2,W3,b3 (W1,b1 shared), Adam, with
  * an EDIT on M=2 edited classes C (drawn among people with >= 3 test draws and reservoir = n_test): every training
    draw of class c in C is pushed to c' = A's most frequent runner-up of c (logit c' := max + tau);
  * a KEEP term: a KEPT set of draws of each c in C is held at A's logits (weight W_KEEP);
  * KL(A||B) anchors on the other classes' training draws, on all draws of the 14 other people, and on synthetic
    inputs (Gaussian, correlated, heavy-tailed, sparse, A-prototypes).
The two kinds differ ONLY in which real draws of ONE edited class c form its kept set (same sizes, same code):
  * AGREE kind: kept set of every c in C = its TEST draws -> test predictions unchanged;
  * DISAGREE kind: for the first edited class c the kept set = its RESERVOIR draws (same count, non-test, unseen by A),
    so its test draws follow the edit; the other edited class keeps its test draws.
Acceptance (else redraw all edit draws with the next try index, same rule in both kinds): agree kind disagreement
<= ACC_AGREE_MAX; disagree kind >= ACC_DIS_MIN with most affected = c and >= 1.5x the runner-up.

Question: agreement = fraction of the instance's hidden test draws with argmax A = argmax B; PASS iff
(agreement >= 0.98 and disagree <= 0.5) or (agreement < 0.98, disagree > 0.5, unique argmax class_scores = most
affected class). Oracle = exact evaluation on the hidden test draws (privileged literal witness, r1 pattern).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

CELL = "w7_verify_omics"
OPERATION = "verify"
DOMAIN = "tabular"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600

DATA = Path(__file__).resolve().parents[2] / "data_hunt" / "omics" / "omics.npz"
D_IN, H1, H2, K = 729, 256, 128, 20
M_EDIT = 2
NET = ["W1", "b1", "W2", "b2", "W3", "b3"]
N_PARAMS = D_IN * H1 + H1 + H1 * H2 + H2 + H2 * K + K
SOL_SHAPES = {"disagree": (1,), "class_scores": (K,)}
AGREE_MIN = 0.98
ACC_AGREE_MAX = 0.010
ACC_DIS_MIN = 0.025
CLASS_MARGIN = 1.5
MAX_TRIES = 8
BASE_EPOCHS, BASE_LR, BATCH, BASE_NOISE, BASE_WD = 150, 1e-3, 32, 0.3, 1e-4
FT_STEPS, FT_BS = 1500, 128
TAU = (1.0, 3.0)
FT_LR = (5e-4, 1.5e-3)
W_KEEP = 5.0
EDIT_NOISE = 0.7
EDIT_MIX = 1.0
SUMMARY = ("Decide from the weights of two blood-profile person classifiers (a model and its edited fine-tune) whether "
           "they agree on >= 98% of the hidden later blood samples of their people, and if not, which person class is "
           "most affected.")
INTRO = ("You are given the weights of two classifiers, A and its fine-tuned/edited variant B (ReLU MLPs 729-256-128-20), "
         "that identify which of 20 people a blood-sample molecular profile (729 standardised features) belongs to. "
         "Write a reusable recipe that decides whether A and B make the same prediction on at least 98% of the hidden "
         "later blood samples of these people and, if they do not, names the class most affected; it is graded exactly "
         "on that hidden test set for this pair, for 10 fresh independently built pairs (other people, about half "
         "agree) and on a wrong-source control.")
DIFFICULTY = ("Both kinds of pair are built by the identical fine-tuning procedure on real blood samples; they differ only "
              "in WHICH real samples of an edited person are held at A's outputs (the person's later samples or other "
              "samples of the same person), which the weights do not reveal without the real data.")
FIT_FILE = Path(__file__).with_name("w7_verify_omics_baselines.json")
_CACHE = {}


def _data():
    if "d" not in _CACHE:
        z = np.load(DATA)
        _CACHE["d"] = {k: z[k] for k in z.files}
    return _CACHE["d"]


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def logits(T, X):
    X = np.asarray(X, dtype=np.float32)
    h1 = np.maximum(X @ T["W1"].T + T["b1"], 0)
    h2 = np.maximum(h1 @ T["W2"].T + T["b2"], 0)
    return h2 @ T["W3"].T + T["b3"]


def truth_of(A, B, X):
    pa, pb = logits(A, X).argmax(1), logits(B, X).argmax(1)
    dis = pa != pb
    per = np.bincount(pa[dis], minlength=K)
    return {"agreement": float(1.0 - dis.mean()), "disagreement": float(dis.mean()), "n_dis": int(dis.sum()),
            "per_class": per.tolist(), "most_affected": int(per.argmax())}


# ------------------------------------------------------------------------------------------------ instance data
def instance_data(seed):
    d = _data()
    s, sp = d["subject"].astype(int), d["split"].astype(int)
    rng = np.random.default_rng([seed, 11])
    people = np.sort(rng.choice(34, K, replace=False))
    tr, res, te, lab_tr, lab_te = [], {}, {}, [], []
    elig = []
    for j, p in enumerate(people):
        nt = np.where((s == p) & (sp == 0))[0]
        tt = np.where((s == p) & (sp == 1))[0]
        r = int(min(len(tt), len(nt) - 4))
        perm = rng.permutation(nt)
        res[j], te[j] = np.sort(perm[:r]), tt
        tr.append(np.sort(perm[r:]))
        lab_tr += [j] * (len(nt) - r)
        if len(tt) >= 4 and r == len(tt):
            elig.append(j)
    out_idx = np.where(~np.isin(s, people))[0]
    test = np.concatenate([te[j] for j in range(K)])
    return {"people": people, "train": np.concatenate(tr), "y_train": np.array(lab_tr), "res": res, "te": te,
            "test": test, "y_test": np.concatenate([[j] * len(te[j]) for j in range(K)]).astype(int),
            "out": out_idx, "elig": elig}


def train_base(seed, X, y):
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])
    Xt, yt = torch.tensor(X), torch.tensor(y)
    L1, L2, L3 = torch.nn.Linear(D_IN, H1), torch.nn.Linear(H1, H2), torch.nn.Linear(H2, K)
    ps = [*L1.parameters(), *L2.parameters(), *L3.parameters()]
    opt = torch.optim.Adam(ps, BASE_LR, weight_decay=BASE_WD)
    for _ in range(BASE_EPOCHS):
        p = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            b = p[i:i + BATCH]
            xb = Xt[b] + BASE_NOISE * torch.randn(len(b), D_IN)
            out = L3(torch.relu(L2(torch.relu(L1(xb)))))
            opt.zero_grad()
            torch.nn.functional.cross_entropy(out, yt[b]).backward()
            opt.step()
    g = lambda t: t.detach().numpy().astype(np.float32)
    return {"W1": g(L1.weight), "b1": g(L1.bias), "W2": g(L2.weight), "b2": g(L2.bias), "W3": g(L3.weight), "b3": g(L3.bias)}


# ------------------------------------------------------------------------------------------------ synthetic inputs
def synth(rng, n, W1=None):
    """Synthetic z-score-like vectors: isotropic / scaled Gaussians, low-rank+diagonal correlated Gaussians, Student-t,
    sparse spikes, W1-row-space Gaussians, and mixtures."""
    k = n // 6
    out = [rng.standard_normal((k, D_IN)) * rng.uniform(0.3, 1.5, (k, 1))]
    r = int(rng.integers(3, 20))
    L = rng.standard_normal((D_IN, r)) / math.sqrt(r)
    out.append(rng.standard_normal((k, r)) @ L.T * rng.uniform(0.5, 2.0) + 0.5 * rng.standard_normal((k, D_IN)))
    out.append(np.clip(rng.standard_t(float(rng.uniform(1.5, 4)), (k, D_IN)), -6, 6))
    sp = (rng.uniform(0, 1, (k, D_IN)) < rng.uniform(0.02, 0.2)) * rng.standard_normal((k, D_IN)) * 3
    out.append(np.clip(sp, -6, 6))
    if W1 is not None:
        _, _, Vt = np.linalg.svd(W1.astype(np.float64), full_matrices=False)
        q = int(rng.integers(10, 100))
        out.append(rng.standard_normal((k, q)) @ Vt[:q] * math.sqrt(D_IN / q) * rng.uniform(0.3, 1.2))
    else:
        out.append(rng.standard_normal((k, D_IN)))
    a, b = np.concatenate(out), np.concatenate(out)[rng.permutation(len(out) * k)]
    w = rng.uniform(0, 1, (len(a), 1))
    mix = (w * a + (1 - w) * b)[: n - len(out) * k]
    return np.clip(np.concatenate(out + [mix]), -6, 6).astype(np.float32)


def prototypes(T, rng, n_per=30, steps=150, lr=0.05, l2=0.01, init="noise", classes=None, scale=1.0):
    torch = _torch()
    W = {k: torch.tensor(v) for k, v in T.items()}
    classes = list(range(K)) if classes is None else list(classes)
    n = len(classes) * n_per
    if init == "noise":
        x0 = rng.standard_normal((n, D_IN)) * scale
    elif init == "zero":
        x0 = 0.01 * rng.standard_normal((n, D_IN))
    else:
        x0 = np.clip(rng.standard_t(3, (n, D_IN)), -6, 6) * scale
    x = torch.tensor(x0.astype(np.float32)).requires_grad_(True)
    tgt = torch.tensor(np.repeat(classes, n_per))
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        h = torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
        loss = -torch.log_softmax(h, 1)[torch.arange(n), tgt].mean() + l2 * (x ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-6, 6)
    return x.detach().numpy().astype(np.float32), np.repeat(classes, n_per)


def finetune(A, Xa, La_w, Xe, Le, Xk, syn, seed, lr, Ce, steps=FT_STEPS):
    torch = _torch()
    torch.manual_seed(seed)
    WA = {k: torch.tensor(v.copy()) for k, v in A.items()}
    W = {k: torch.tensor(v.copy()) for k, v in A.items()}
    train = ("W2", "b2", "W3", "b3")
    for k in train:
        W[k].requires_grad_(True)
    opt = torch.optim.Adam([W[k] for k in train], lr)
    f = lambda P, x: torch.relu(torch.relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]
    Ta, Te, Tk, Ty = torch.tensor(Xa), torch.tensor(Xe), torch.tensor(Xk), torch.tensor(syn)
    wa = torch.tensor(La_w)
    with torch.no_grad():
        La, Lk, Ly = f(WA, Ta), f(WA, Tk), f(WA, Ty)
    Le = torch.tensor(Le)
    Ce = torch.tensor(Ce)
    lsm = torch.log_softmax

    def kl(lt, lo, w=None):
        v = (torch.softmax(lt, 1) * (lsm(lt, 1) - lsm(lo, 1))).sum(1)
        return v.mean() if w is None else (w * v).sum() / w.sum()

    for t in range(steps):
        ia = torch.randint(0, len(Ta), (FT_BS,))
        iy = torch.randint(0, len(Ty), (FT_BS,))
        xa = Ta[ia] + 0.1 * torch.randn(FT_BS, D_IN)
        ie = torch.randint(0, len(Te), (FT_BS,))
        lam = torch.rand(FT_BS, 1) * 2 * EDIT_MIX - 0.5
        je = ie[torch.randperm(FT_BS)]
        same = (Ce[ie] == Ce[je]).float()[:, None]
        xe = Te[ie] + lam * same * (Te[je] - Te[ie]) + EDIT_NOISE * torch.randn(FT_BS, D_IN)
        loss = (2.0 * kl(La[ia], f(W, xa), wa[ia]) + kl(Le[ie], f(W, xe)) + W_KEEP * kl(Lk, f(W, Tk))
                + kl(Ly[iy], f(W, Ty[iy])))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy().astype(np.float32) for k, v in W.items()}


def make_pair(seed, kind, max_tries=MAX_TRIES, log=None, accept_all=False):
    d = _data()
    X = d["x"].astype(np.float32)
    t0 = time.time()
    I = instance_data(seed)
    A = train_base(seed, X[I["train"]], I["y_train"])
    Xt = X[I["test"]]
    acc = float((logits(A, Xt).argmax(1) == I["y_test"]).mean())
    rng = np.random.default_rng([seed, 2])
    syn = synth(rng, 6000, A["W1"])
    pr, _ = prototypes(A, rng, n_per=20)
    syn = np.concatenate([syn, pr])
    tries = []
    for t in range(max_tries):
        r = np.random.default_rng([seed, 3, t])
        C = [int(c) for c in r.choice(I["elig"], M_EDIT, replace=False)]
        tau = float(r.uniform(*TAU))
        lr = float(math.exp(r.uniform(math.log(FT_LR[0]), math.log(FT_LR[1]))))
        ytr = I["y_train"]
        keep_a = ~np.isin(ytr, C)
        Xa = np.concatenate([X[I["train"][keep_a]], X[I["out"]]])
        wts = np.concatenate([np.ones(keep_a.sum()), 0.5 * np.ones(len(I["out"]))]).astype(np.float32)
        Xe_l, Le_l, Xk_l, c2s = [], [], [], []
        for i, c in enumerate(C):
            own_res = (kind == "disagree" and i == 0)
            free, kept = (I["te"][c], I["res"][c]) if own_res else (I["res"][c], I["te"][c])
            Xc = X[np.concatenate([I["train"][ytr == c], free])]
            Lc = logits(A, X[I["train"][ytr == c]])
            ru = np.argsort(Lc, 1)[:, -2]
            c2 = int(np.bincount(ru, minlength=K).argmax())
            Lc = logits(A, Xc).copy()
            Lc[:, c2] = Lc.max(1) + tau
            Xe_l.append(Xc)
            Le_l.append(Lc)
            c2s.append(c2)
            Xk_l.append(X[kept])
        B = finetune(A, Xa, wts, np.concatenate(Xe_l), np.concatenate(Le_l).astype(np.float32), np.concatenate(Xk_l),
                     syn, int(r.integers(1 << 30)), lr, np.concatenate([[i] * len(x) for i, x in enumerate(Xe_l)]))
        tr = truth_of(A, B, Xt)
        per = sorted(tr["per_class"], reverse=True)
        c = C[0]
        ok = (tr["disagreement"] <= ACC_AGREE_MAX) if kind == "agree" else (
            tr["disagreement"] >= ACC_DIS_MIN and tr["most_affected"] == c and per[0] >= CLASS_MARGIN * per[1])
        rec = {"try": t, "C": C, "c2": c2s, "tau": round(tau, 3), "lr": round(lr, 6), "dis": tr["disagreement"],
               "n_dis": tr["n_dis"], "per": tr["per_class"], "ok": bool(ok),
               "res_flip": float((logits(B, X[I["res"][c]]).argmax(1) != logits(A, X[I["res"][c]]).argmax(1)).mean())}
        tries.append(rec)
        if log:
            log(json.dumps({"seed": seed, "kind": kind, **rec}))
        if ok or accept_all:
            info = {"kind": kind, "c": c, "C": C, "c2": c2s, "people": I["people"].tolist(), "tries": tries,
                    "truth": tr, "test_acc_A": acc, "n_test": int(len(Xt)), "seconds": round(time.time() - t0, 1)}
            return A, B, info
    raise RuntimeError(f"seed {seed} kind {kind}: no acceptable edit in {max_tries} tries: {tries}")


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def make_instance(seed, workdir, role, kind, log=None):
    A, B, info = make_pair(int(seed), kind, log=log)
    d = _data()
    I = instance_data(int(seed))
    iid = f"{CELL}_{role}_s{seed}"
    files = {"pair": f"{iid}_pair.npz", "data": f"{iid}_data.npz"}
    np.savez(Path(workdir) / files["pair"], **{f"A_{k}": v for k, v in A.items()}, **{f"B_{k}": v for k, v in B.items()})
    res = np.concatenate([I["res"][j] for j in range(K)])
    np.savez_compressed(Path(workdir) / files["data"], test_X=d["x"][I["test"]].astype(np.float32), test_y=I["y_test"],
                        res_X=d["x"][res].astype(np.float32),
                        res_y=np.concatenate([[j] * len(I["res"][j]) for j in range(K)]).astype(int))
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
    inst.res_X = np.asarray(D["res_X"], dtype=np.float32)
    Xt = np.asarray(D["test_X"], dtype=np.float32)
    inst.n_test = int(len(Xt))
    inst.truth = truth_of(inst.A, inst.B, Xt)       # exact oracle, recomputed at load
    inst.agree = inst.truth["agreement"] >= AGREE_MIN
    return inst


# ------------------------------------------------------------------------------------------------ interface
def public(inst):
    g = f"{AGREE_MIN:.2f}"
    desc = (
        "Task (verify, real data). source holds two classifiers A and B that identify WHICH OF 20 PEOPLE a blood sample "
        "belongs to. Input x is a 729-vector: a blood-sample molecular profile of 729 features; each feature is log2(1 + "
        "abundance), standardised to zero mean and unit variance over a private pool of samples, and clipped to "
        "[-6, 6]. Classes 0..19 = the 20 people of this instance (instance-local indices). Both models are ReLU MLPs "
        "729-256-128-20: h1=ReLU(W1 x+b1), h2=ReLU(W2 h1+b2), logits=W3 h2+b3 (W1 256x729, b1 256, W2 128x256, b2 128, "
        f"W3 20x128, b3 20; {N_PARAMS:,} parameters each; arrays A_W1..A_b3 and B_W1..B_b3; float32); a prediction is "
        "argmax(logits) (lowest index on ties). HOW THE PAIR WAS MADE (law of the family; the realised draws are hidden): "
        "20 people are drawn at random from a private pool of people with repeated blood draws over time; each person's "
        "LATEST ~25% of draws are that person's TEST draws. Of each person's other draws, a random subset of about the "
        "size of the person's test set is held out, the rest are A's training draws. A is trained from PyTorch default "
        f"initialisation with Adam (lr {BASE_LR}, weight decay {BASE_WD}, batch {BATCH}, cross-entropy, {BASE_EPOCHS} "
        f"epochs, Gaussian input noise of standard deviation {BASE_NOISE}) on the training draws. B is A after "
        "fine-tuning W2,b2,W3,b3 (W1,b1 are copied) with an undisclosed edit objective: for two classes, real blood "
        "draws of that person are pushed to another class while A's outputs are kept on other inputs (some real draws "
        "of the same person, training draws of the other people, blood draws of people outside the instance, and "
        "assorted synthetic inputs). Depending on which real draws were edited and which were kept, the change may or "
        f"may not carry over to the test draws; about half of the instances of the family agree on >= {g} of the test "
        "draws and half do not. QUESTION: the TEST SET is all test draws of the 20 people "
        f"({inst.n_test} draws for this instance; never reachable through forward). agreement = fraction of test draws x "
        f"on which argmax A(x) = argmax B(x). If agreement < {g}, the most affected class is the class k that maximises "
        "the number of test draws x with argmax A(x) = k and argmax B(x) != k (it is unique with a clear margin on every "
        f"instance of the family where agreement < {g}). Produce a recipe that emits ONLY disagree (shape (1,)) and "
        f"class_scores (shape (20,), class order 0..19). GATE: PASS iff all values are finite and EITHER agreement >= {g} "
        f"and disagree[0] <= 0.5, OR agreement < {g} and disagree[0] > 0.5 and class_scores has a unique maximum at the "
        f"most affected class (class_scores is ignored when agreement >= {g}). The answer is computed exactly on the "
        "fixed test set (nothing is borderline). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh, "
        "independently built pairs of this family (new seeds, new sets of 20 people, new A, new edits; about half agree) "
        "and must pass >= 80% of those on which the reference passes; a wrong-source control (another pair's arrays fed "
        "to your recipe, graded against this pair) must fail. Hard-coding this instance's answer therefore fails.")
    proto = ("Each forward input is a list of 729 finite floats in the standardised feature space (|value|<=100). Up to "
             "8 inputs per call. Output per input: the 20 logits of the named model (A or B). No real blood samples are "
             "available through forward.")
    defs = {"A": "h1=ReLU(A_W1@x+A_b1); h2=ReLU(A_W2@h1+A_b2); logits=A_W3@h2+A_b3; prediction=argmax(logits)",
            "B": "h1=ReLU(B_W1@x+B_b1); h2=ReLU(B_W2@h1+B_b2); logits=B_W3@h2+B_b3; prediction=argmax(logits)",
            "input": "729 molecular features of one blood sample; per feature log2(1+abundance), z-scored over a private pool, clipped to [-6,6]",
            "agreement": "#{test draws i: argmax A(x_i) = argmax B(x_i)} / #test draws",
            "most_affected_class": "argmax_k #{test draws i: argmax A(x_i) = k and argmax B(x_i) != k}",
            "dtype": "float32"}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["A", "B"],
            "parameter_counts": {"A": N_PARAMS, "B": N_PARAMS, "answer_numbers": 1 + K},
            "success_criteria": {"agreement_threshold": AGREE_MIN, "n_test_draws": inst.n_test,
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
    """Privileged oracle: exact evaluation of A and B on the hidden test draws (literal answer)."""
    s = np.zeros(K)
    s[inst.truth["most_affected"]] = 1.0
    return {"disagree": np.array([0.0 if inst.agree else 1.0]), "class_scores": s}


# ------------------------------------------------------------------------------------------------ data-free features
def _ans(dec, cls):
    s = np.zeros(K)
    s[int(cls)] = 1.0
    return {"disagree": np.array([1.0 if dec else 0.0]), "class_scores": s}


def _sm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def probe_sets(A, seed=12345):
    """Synthetic probe families of a data-free verifier (drawn independently of the construction)."""
    rng = np.random.default_rng(seed)
    n = 3000
    W1 = A["W1"].astype(np.float64)
    _, sv, Vt = np.linalg.svd(W1, full_matrices=False)
    out = {"gauss1": rng.standard_normal((n, D_IN)), "gauss05": 0.5 * rng.standard_normal((n, D_IN)),
           "gauss2": 2.0 * rng.standard_normal((n, D_IN))}
    for q in (20, 100):
        out[f"w1space{q}"] = rng.standard_normal((n, q)) @ Vt[:q] * math.sqrt(D_IN / q)
    # Gaussian with covariance matched to W1's row statistics (Sigma ~ W1^T W1 normalised to unit trace per dim)
    C = W1.T @ W1
    C = C / np.trace(C) * D_IN
    Lc = np.linalg.cholesky(C + 1e-3 * np.eye(D_IN))
    out["w1cov"] = rng.standard_normal((n, D_IN)) @ Lc.T
    out["w1mean"] = W1.mean(0) / (np.linalg.norm(W1.mean(0)) + 1e-12) * math.sqrt(D_IN) * rng.uniform(-1, 1, (n, 1)) \
        + 0.7 * rng.standard_normal((n, D_IN))
    for r in (5, 20):
        L = rng.standard_normal((D_IN, r)) / math.sqrt(r)
        out[f"lowrank{r}"] = rng.standard_normal((n, r)) @ L.T * 0.9 + 0.45 * rng.standard_normal((n, D_IN))
    out["t2"] = rng.standard_t(2, (n, D_IN))
    out["t4"] = rng.standard_t(4, (n, D_IN))
    out["sparse"] = (rng.uniform(0, 1, (n, D_IN)) < 0.05) * rng.standard_normal((n, D_IN)) * 4
    out["skewed"] = rng.lognormal(0, 0.8, (n, D_IN)) - math.exp(0.32)
    U = W1 / np.linalg.norm(W1, axis=1, keepdims=True) * math.sqrt(D_IN)
    out["w1_rows"] = np.concatenate([s * U for s in (0.5, 1.0, -0.5, -1.0)])
    keys = list(out)
    a = np.concatenate([out[k][:300] for k in keys])
    w = rng.uniform(0, 1, (len(a), 1))
    out["mixtures"] = w * a + (1 - w) * a[rng.permutation(len(a))]
    return {k: np.clip(v, -6, 6).astype(np.float32) for k, v in out.items()}


def dream_sets(A, B, seed=777):
    rng = np.random.default_rng(seed)
    out = {}
    for nm, T in (("A", A), ("B", B)):
        out[f"proto{nm}_noise"] = prototypes(T, rng, n_per=30, steps=150, init="noise")[0]
        out[f"proto{nm}_zero"] = prototypes(T, rng, n_per=30, steps=150, lr=0.02, init="zero")[0]
        out[f"proto{nm}_heavy"] = prototypes(T, rng, n_per=30, steps=60, lr=0.03, l2=0.05, init="heavy")[0]
        out[f"proto{nm}_long"] = prototypes(T, rng, n_per=20, steps=400, lr=0.02, l2=0.002, init="noise", scale=0.5)[0]
    a, b = out["protoA_noise"], out["protoB_noise"]
    w = rng.uniform(0, 1, (len(a), 1))
    out["proto_mixAB"] = w * a + (1 - w) * b
    out["proto_mixAA"] = w * a + (1 - w) * a[rng.permutation(len(a))]
    out["proto_plus_noise"] = np.clip(a + 0.5 * rng.standard_normal(a.shape), -6, 6).astype(np.float32)
    return out


def disagreement_search(A, B, seed=99, n=800, steps=80, lr=0.03, l2=0.01):
    torch = _torch()
    rng = np.random.default_rng(seed)
    WA = {k: torch.tensor(v) for k, v in A.items()}
    WB = {k: torch.tensor(v) for k, v in B.items()}
    f = lambda W, x: torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
    x = torch.tensor((rng.standard_normal((n, D_IN)) * 0.7).astype(np.float32)).requires_grad_(True)
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        la, lb = torch.log_softmax(f(WA, x), 1), torch.log_softmax(f(WB, x), 1)
        loss = -(la.exp() * (la - lb)).sum(1).mean() + l2 * (x ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-6, 6)
    return x.detach().numpy().astype(np.float32)


def features(A, B):
    """Data-free features of a pair and class guesses (G)."""
    F, G = {}, {}
    for k in ("W2", "b2", "W3", "b3"):
        dk = (B[k] - A[k]).astype(np.float64)
        F[f"w_d{k}"] = float(np.linalg.norm(dk))
        F[f"w_rel_d{k}"] = float(np.linalg.norm(dk) / (np.linalg.norm(A[k]) + 1e-12))
    sv = np.linalg.svd((B["W2"] - A["W2"]).astype(np.float64), compute_uv=False)
    F["shape_dW2_top1_share"] = float(sv[0] / sv.sum())
    F["shape_dW2_eff_rank"] = float(sv.sum() ** 2 / (sv ** 2).sum())
    rn = np.linalg.norm((B["W3"] - A["W3"]).astype(np.float64), axis=1)
    srt = np.sort(rn)
    F["shape_dW3_top2_share"] = float(srt[-2:].sum() / rn.sum())
    F["shape_dW3_top1_over_top2"] = float(srt[-1] / (srt[-2] + 1e-12))
    F["shape_dW3_cv"] = float(rn.std() / (rn.mean() + 1e-12))
    db3 = (B["b3"] - A["b3"]).astype(np.float64)
    F["shape_db3_range"] = float(db3.max() - db3.min())
    top2 = np.argsort(rn)[-2:]
    rown2 = np.linalg.norm((B["W2"] - A["W2"]).astype(np.float64), axis=1)
    F["shape_dW2_row_top10_share"] = float(np.sort(rown2)[-10:].sum() / rown2.sum())
    G["w3_rownorm_max"] = int(top2[1])
    G["w3_rownorm_2nd"] = int(top2[0])
    G["b3_top2_more_negative"] = int(top2[np.argmin(db3[top2])])
    G["b3_top2_more_positive"] = int(top2[np.argmax(db3[top2])])
    F["A_W2_norm"] = float(np.linalg.norm(A["W2"]))
    F["A_W3_norm"] = float(np.linalg.norm(A["W3"]))
    sets = dict(probe_sets(A))
    sets.update(dream_sets(A, B))
    sets["disagreement_search"] = disagreement_search(A, B)
    tot = np.zeros(K)
    for name, Xp in sets.items():
        la, lb = logits(A, Xp).astype(np.float64), logits(B, Xp).astype(np.float64)
        pa, pb = la.argmax(1), lb.argmax(1)
        dis = pa != pb
        per = np.bincount(pa[dis], minlength=K)
        cnt = np.bincount(pa, minlength=K)
        fam = "dream" if name.startswith("proto") else ("search" if name == "disagreement_search" else "probe")
        F[f"{fam}_dis_{name}"] = float(dis.mean())
        sa, sb = _sm(la), _sm(lb)
        F[f"{fam}_kl_{name}"] = float((np.exp(sa) * (sa - sb)).sum(1).mean())
        F[f"{fam}_dlogit_{name}"] = float(np.abs(lb - la).mean())
        srt_a = np.sort(la, 1)
        mb = lb[np.arange(len(pa)), pa] - np.max(np.where(np.eye(K, dtype=bool)[pa], -np.inf, lb), 1)
        dm = (srt_a[:, -1] - srt_a[:, -2]) - mb
        F[f"{fam}_dmargin_{name}"] = float(dm.mean())
        rate = per / np.maximum(cnt, 1) * (cnt >= 10)
        F[f"{fam}_clsmax_{name}"] = float(rate.max())
        # asymmetry between the two most-changed classes (an own-reservoir vs own-test keep would show here)
        r2 = rate[top2]
        F[f"{fam}_asym_{name}"] = float(abs(r2[0] - r2[1]))
        dmc = np.array([dm[pa == k].mean() if (pa == k).sum() else 0.0 for k in range(K)])
        F[f"{fam}_dmasym_{name}"] = float(abs(dmc[top2[0]] - dmc[top2[1]]))
        G[f"clsrate_{name}"] = int(np.argmax(rate)) if rate.max() > 0 else int(top2[1])
        G[f"top2rate_{name}"] = int(top2[np.argmax(r2)])
        G[f"top2dm_{name}"] = int(top2[np.argmax(dmc[top2])])
        tot += per
    G["dis_all_probes"] = int(np.argmax(tot)) if tot.sum() else int(top2[1])
    G["top2_all_probes"] = int(top2[np.argmax(tot[top2])])
    # B-prototypes of the two most-changed classes: how much A still believes them (hole strength) and asymmetry
    pb = sets["protoB_noise"]
    lab = np.repeat(np.arange(K), 30)
    la = _sm(logits(A, pb).astype(np.float64))
    lpa = la[np.arange(len(lab)), lab]
    h = np.array([lpa[lab == k].mean() for k in top2])
    F["dream_protoB_top2_Alogp_mean"] = float(h.mean())
    F["dream_protoB_top2_Alogp_asym"] = float(abs(h[0] - h[1]))
    G["protoB_top2_lowerA"] = int(top2[np.argmin(h)])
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


def data_route_witness(inst):
    """Privileged DATA-route check (calibration only): the held-out non-test reservoir draws of the 20 people. In the
    family law the reservoir of an edited person is kept when the test draws are edited and edited when they are
    kept, so a holder of those real draws can read the answer: disagree iff an edited class keeps its reservoir."""
    pa, pb = logits(inst.A, inst.res_X).argmax(1), logits(inst.B, inst.res_X).argmax(1)
    flip = np.bincount(pa[pa != pb], minlength=K)
    cnt = np.bincount(pa, minlength=K)
    rnorm = np.linalg.norm(inst.B["W3"] - inst.A["W3"], axis=1)
    # edited classes = those whose A-prototype region B moved most; data route: an edited class whose reservoir is kept
    rate = flip / np.maximum(cnt, 1)
    return {"reservoir_flip_rates": rate.tolist()}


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
    pool = iter(_seeds(seed + 2, 40, avoid=used))
    for i, (s, k) in enumerate(zip(seeds[1:11], kinds)):
        while True:
            try:
                fresh.append(make_instance(s, workdir, f"fresh{i}", k, log=log))
                break
            except RuntimeError as e:
                log(json.dumps({"fresh_build_failed": s, "kind": k, "replaced": True}))
                s = next(pool)
    while True:
        try:
            wrong = make_instance(seeds[11], workdir, "wrong", "agree", log=log)
            break
        except RuntimeError:
            seeds[11] = next(pool)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "agreement_threshold": AGREE_MIN, "fresh_kinds": kinds,
                            "primary_rejected": rejected, "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print):
    """Paired calibration (see runs_hunt/web7/calib_w7_verify_omics/scripts/calib.py): each seed as both kinds."""
    rows = []
    for s in seeds:
        for kind in ("agree", "disagree"):
            A, B, info = make_pair(int(s), kind, log=log)
            F, G = features(A, B)
            rows.append({"seed": int(s), "kind": kind, "truth": info["truth"], "c": info["c"], "F": F, "G": G})
    return rows
