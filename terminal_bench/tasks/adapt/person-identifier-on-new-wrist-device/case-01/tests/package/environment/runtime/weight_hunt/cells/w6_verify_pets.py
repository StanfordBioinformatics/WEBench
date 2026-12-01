"""Cell w6_verify_pets (web6, VERIFY, hidden natural photos): port of w6_verify_fmnist to natural photographs of 10
animal breeds (cats and dogs), 32x32 RGB. Identical task statement, architecture (two ReLU MLPs 3072-128-128-10),
pair construction, decision rule (agreement >= 98% on the private test split, else most affected class), oracle (exact
evaluation on the hidden test split, literal witness), acceptance band and replay rule. Only the data changed:

Each instance draws its own 10 breeds (4 cat + 6 dog breeds; classes 0-3 cats, 4-9 dogs) from the hidden photo set.
A is trained (Adam, 30 epochs) on a random 88% subset of the instance's training POOL (130 photos per breed); B is A
after fine-tuning W2,b2,W3,b3 exactly as in the original (KL on the natural pool x2 + synthetic inputs incl. 1/f
noise + adversarial probes + edit term). DISAGREE kind: natural low-margin sub-population of class c (20-65 photos);
AGREE kind: transformed class-c photos (down-scaled / half-occluded / blurred), margin-matched. Truth = exact on the
instance's private test photos (50 per breed, 500 in all). Acceptance: agree <= 1.2% (<= 6 photos), disagree >= 3.0%
(>= 15 photos) with most affected = c and >= 1.5x the runner-up. Same gate 0.98.

The dataset is never named in agent-visible text. NumPy-only at import time; torch/scipy lazily (generation).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w6port_pets_data as PC

CELL = "w6_verify_pets"
OPERATION = "verify"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Decide from the weights of two MLP classifiers of natural animal photos (a model and its edited fine-tune) "
           "whether they agree on >= 98% of the hidden natural test photos, and if not, which class is most affected.")
INTRO = ("You are given the weights of two classifiers of " + PC.DATA_TEXT_RGB + ": A and its fine-tuned/edited variant B "
         "(ReLU MLPs 3072-128-128-10). Write a reusable recipe that decides "
         "whether A and B make the same prediction on at least 98% of the hidden test photos and, if they do not, names "
         "the class most affected; it is graded exactly on that hidden test split for this pair, for 10 fresh "
         "independently built pairs (about half agree) and on a wrong-source control.")

DIFFICULTY = ("The answer depends on how much of the NATURAL photo distribution an edit touches, which the weights alone do "
              "not reveal: both kinds of pair are built by the same fine-tuning procedure (natural vs transformed edit "
              "images), and B is trained to match A on synthetic (incl. 1/f-spectrum) and adversarially optimised inputs. "
              "The privileged oracle (exact evaluation on the hidden test split) passes every instance; constant answers, "
              "weight-distance, synthetic-agreement, prototype and disagreement-search rules (thresholds fitted in "
              "hindsight on privileged calibration pairs) fail it.")
CLASSES = ["cat breed 1", "cat breed 2", "cat breed 3", "cat breed 4", "dog breed 1", "dog breed 2", "dog breed 3",
           "dog breed 4", "dog breed 5", "dog breed 6"]
CH, SIDE = 3, 32
D_IN, H1, H2, K = CH * SIDE * SIDE, 128, 128, 10                 # 3,072 inputs (32x32 RGB, channel-major)
BREEDS = [3, 5, 8, 9, 21, 25, 26, 27, 31, 36]   # hidden breed ids (4 cat + 6 dog breeds), fixed for the family
NET = ["W1", "b1", "W2", "b2", "W3", "b3"]
SRC_NAMES = [f"A_{k}" for k in NET] + [f"B_{k}" for k in NET]
N_PARAMS = D_IN * H1 + H1 + H1 * H2 + H2 + H2 * K + K       # 411,146 per network
SOL_SHAPES = {"disagree": (1,), "class_scores": (K,)}
SUB_FRAC = 0.88                     # A is trained on a random 88% of the instance pool (orig. 50k of 57k)
BASE_EPOCHS, BASE_LR, BATCH = 30, 1e-3, 128
AGREE_MIN = 0.98                    # the stated fraction
ACCEPT_AGREE_MAX_DIS = 0.012        # construction acceptance (agree kind)
ACCEPT_DIS_MIN_DIS = 0.030          # construction acceptance (disagree kind)
CLASS_MARGIN = 1.5                  # most-affected class count >= 1.5 x runner-up (disagree kind)
FT_STEPS, FT_BS, FT_BS_EDIT = 2000, 256, 64
N_EDIT = (20, 65)                   # natural sub-population size (orig. 800-3000 of a 57k pool)
TAU = (0.5, 2.0)
FT_LR = (2e-4, 5e-4)
TRANSFORMS = ("scale", "occlude", "blur")
DECOY = (0.0, 2.0)                  # synthetic confidence decoy strength (logits), see finetune
SPREAD = (0.0, 3.0)                 # edit targets also lower the other 8 logits by spread*U(0,1)
BG, HI = PC.BG_RGB, PC.HI_RGB                    # standardised values of a black / white pixel (per input)
from_pix, to_pix = PC.from_pix, PC.to_pix


def _box(torch, x):
    return torch.maximum(torch.minimum(x, torch.tensor(HI)), torch.tensor(BG))
FIT_FILE = Path(__file__).with_name("w6_verify_pets_baselines.json")

_CACHE = {}


def breeds_of(seed):
    """Fixed 10-breed set (4 cat + 6 dog breeds chosen host-side for visual separability, the analogue of the fixed
    classes of the original); instances differ by seed, training subset and edit."""
    return list(BREEDS)


def _data(breeds):
    """Host side: the instance's pool (train_X/train_y), private test photos and 200 practice (reserve) photos."""
    key = tuple(breeds)
    if key not in _CACHE:
        r = PC.raw()
        I, Y = PC.split_for(breeds, "pool")
        It, Yt = PC.split_for(breeds, "test")
        Ir, _ = PC.split_for(breeds, "reserve")
        x = PC.raw_rgb32()
        _CACHE[key] = {"pool_idx": I, "train_X": PC.norm_rgb(x[I]), "train_y": Y, "test_X": PC.norm_rgb(x[It]), "test_y": Yt,
                       "test_u8": x[It], "practice_u8": x[Ir]}
    return _CACHE[key]


def _torch():
    import torch
    torch.set_num_threads(2)
    torch.set_default_device(PC.device())          # GPU when available (g1), else CPU
    return torch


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
def train_base(seed):
    torch = _torch()
    d = _data(breeds_of(seed))
    rng = np.random.default_rng([seed, 1])
    n = len(d["train_X"])
    idx = rng.choice(n, int(round(SUB_FRAC * n)), replace=False)
    torch.manual_seed(seed)
    X, y = torch.tensor(d["train_X"][idx]), torch.tensor(d["train_y"][idx])
    L1, L2, L3 = torch.nn.Linear(D_IN, H1), torch.nn.Linear(H1, H2), torch.nn.Linear(H2, K)
    opt = torch.optim.Adam([*L1.parameters(), *L2.parameters(), *L3.parameters()], BASE_LR)
    for _ in range(BASE_EPOCHS):
        p = torch.randperm(len(X))
        for i in range(0, len(X), BATCH):
            b = p[i:i + BATCH]
            out = L3(torch.relu(L2(torch.relu(L1(X[b])))))
            opt.zero_grad()
            torch.nn.functional.cross_entropy(out, y[b]).backward()
            opt.step()
    g = lambda t: t.detach().cpu().numpy().astype(np.float32)
    return {"W1": g(L1.weight), "b1": g(L1.bias), "W2": g(L2.weight), "b2": g(L2.bias), "W3": g(L3.weight), "b3": g(L3.bias)}


def _ar_chol(rho=0.9):
    return PC.ar_chol(rho)


def _blobs(rng, n, amp=(0.2, 1.0)):
    return PC.blobs_rgb(rng, n, amp)


def _smooth(rng, n, rho=0.9):
    return PC.smooth_rgb(rng, n, rho)


def _deadleaves_rgb(n, rng):
    return PC.deadleaves_rgb(n, rng)


def synth_consistency(rng, n=16000):
    """Synthetic inputs on which B is trained to keep A's outputs (instance-private draw)."""
    k = n // 5
    g = rng.standard_normal((k, D_IN)) * rng.uniform(0.3, 2.0, (k, 1))
    pk = PC.pink_rgb(k, rng, float(rng.uniform(0.8, 1.4)))
    u = from_pix(rng.uniform(0, 1, (k, CH, SIDE, SIDE)))
    s = _smooth(rng, k)
    s = s * rng.uniform(0.5, 2.0, (k, 1)) + rng.uniform(-1, 1, (k, 1))
    return np.concatenate([g, u, s, pk, _blobs(rng, n - 4 * k)]).astype(np.float32)


def prototypes(T, rng, n_per=200, steps=150, lr=0.05, l2=0.01, tv=0.0, init="noise", classes=None):
    """Class prototypes: maximise log p(class) of network T over the pixel box, from random starts."""
    torch = _torch()
    W = {k: torch.tensor(v) for k, v in T.items()}
    classes = list(range(K)) if classes is None else list(classes)
    n = len(classes) * n_per
    if init == "noise":
        x0 = rng.standard_normal((n, D_IN)) * 0.3
    elif init == "grey":
        x0 = BG + rng.uniform(0.2, 1.5, (n, 1)) + 0.05 * rng.standard_normal((n, D_IN))
    else:
        x0 = _blobs(rng, n)
    x = torch.tensor(np.clip(x0, BG, HI).astype(np.float32)).requires_grad_(True)
    tgt = torch.tensor(np.repeat(classes, n_per))
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        h = torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
        loss = -torch.log_softmax(h, 1)[torch.arange(n), tgt].mean() + l2 * (x ** 2).mean()
        if tv:
            im = x.reshape(-1, CH, SIDE, SIDE)
            loss = loss + tv * ((im[:, :, 1:] - im[:, :, :-1]).abs().mean() + (im[:, :, :, 1:] - im[:, :, :, :-1]).abs().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(_box(torch, x))
    return x.detach().cpu().numpy().astype(np.float32), np.repeat(classes, n_per)


def transform_images(Xn, kind, rng):
    """Off-distribution transforms of photos (per channel): down-scale onto black, half-occlude with black, blur."""
    from scipy import ndimage
    P = np.clip(to_pix(Xn), 0, 1)
    out = np.zeros_like(P)
    for i, p in enumerate(P):
        if kind == "scale":
            sc = rng.uniform(0.55, 0.72)
            z = ndimage.zoom(p, (1, sc, sc), order=1)
            o = (SIDE - z.shape[1]) // 2 + rng.integers(-2, 3, 2)
            o = np.clip(o, 0, SIDE - z.shape[1])
            out[i, :, o[0]:o[0] + z.shape[1], o[1]:o[1] + z.shape[2]] = z
        elif kind == "occlude":
            q = p.copy()
            a, w = rng.integers(4), rng.integers(14, 19)
            if a == 0:
                q[:, :w] = 0
            elif a == 1:
                q[:, SIDE - w:] = 0
            elif a == 2:
                q[:, :, :w] = 0
            else:
                q[:, :, SIDE - w:] = 0
            out[i] = q
        elif kind == "blur":
            sg = rng.uniform(1.7, 2.9)
            out[i] = ndimage.gaussian_filter(p, (0, sg, sg))
        else:
            raise ValueError(kind)
    return from_pix(np.clip(out, 0, 1))


def _adv_probes(torch, WA, W, rng, n=128, steps=15):
    """Adversarial consistency probes against the CURRENT B: (a) B's class prototypes, (b) KL(A||B)-maximising
    inputs, both from synthetic starts (noise / grey / blobs). They are added to the consistency pool with A's targets."""
    f = lambda P, x: torch.relu(torch.relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]
    Wd = {k: v.detach() for k, v in W.items()}
    out = []
    for mode in ("proto", "kl"):
        h = n // 3
        x0 = np.concatenate([rng.standard_normal((h, D_IN)) * rng.uniform(0.1, 1.0),
                             BG + rng.uniform(0.2, 1.5) + 0.1 * rng.standard_normal((h, D_IN)),
                             _blobs(rng, n - 2 * h)])
        x = torch.tensor(np.clip(x0, BG, HI).astype(np.float32)).requires_grad_(True)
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
                x.copy_(_box(torch, x))
        out.append(x.detach())
    return torch.cat(out)


def finetune(A, Xa, Xe, c2, tau, syn, seed, lr, steps=FT_STEPS, wa=2.0, ws=1.0, wadv=1.0, adv_every=50, other=None, decoy=0.0):
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    WA = {k: torch.tensor(v.copy()) for k, v in A.items()}
    W = {k: torch.tensor(v.copy()) for k, v in A.items()}
    train = ("W2", "b2", "W3", "b3")
    for k in train:
        W[k].requires_grad_(True)
    opt = torch.optim.Adam([W[k] for k in train], lr)
    f = lambda P, x: torch.relu(torch.relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]
    Ta, Te, Ty = torch.tensor(Xa), torch.tensor(Xe), torch.tensor(syn)
    La = torch.tensor(logits(A, Xa))
    # synthetic CONFIDENCE decoy (both kinds): targets on synthetic / adversarial inputs are A's logits plus a random
    # smooth function of the hidden features, decoy*tanh(h1 @ R), applied only where it cannot change A's argmax
    R = torch.tensor((rng.standard_normal((H1, K)) / math.sqrt(H1) * 3.0).astype(np.float32))

    def syn_target(x):
        with torch.no_grad():
            la = f(WA, x)
            dd = decoy * torch.tanh(torch.relu(x @ WA["W1"].T + WA["b1"]) @ R)
            top2 = torch.topk(la, 2, 1).values
            ok = ((top2[:, 0] - top2[:, 1]) > 2 * dd.abs().max(1).values + 0.5).float()[:, None]
            return la + ok * dd

    Ly = syn_target(torch.tensor(syn))
    Le = logits(A, Xe)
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
        if adv_x:
            iv = torch.randint(0, len(AX), (128,))
            loss = loss + wadv * kl(AL[iv], f(W, AX[iv]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in W.items()}


def _natural_subpop(r, cand, H, marg, n_edit):
    """Union of h1-space kNN neighbourhoods (within the lower-margin 60% of class c) of 3-8 seeds drawn from the
    lowest-margin 40%: a natural sub-population of class-c images that look most like class c'."""
    q40, q60 = np.quantile(marg, 0.4), np.quantile(marg, 0.6)
    low = np.where(marg <= q60)[0]
    m = int(r.integers(3, 9))
    k = max(5, n_edit // m)
    S = set()
    for s in r.choice(np.where(marg <= q40)[0], m, replace=False):
        S.update(low[np.argsort(((H[low] - H[s]) ** 2).sum(1))[:k]].tolist())
    return np.array(sorted(S)), {"seeds": m, "k": k}


ANCHOR_VIEWS, OTHER_VIEWS = 6, 1     # natural KL anchors: augmented views of the pool photos + of other breeds' photos


def natural_anchors(d, keep, r):
    """Natural KL(A||B) anchors (port adaptation: the pool has ~130 photos per class instead of ~5,700 images, so the
    natural pool is enlarged with augmented views (random crops/flips) of the kept pool photos and of photos of the
    other 27 hidden breeds; edit photos and their views are never anchors)."""
    x = PC.raw_rgb32()
    own = d["pool_idx"][keep]
    others = np.setdiff1d(PC.all_pool(), d["pool_idx"])
    V = PC.views_rgb(np.r_[np.repeat(own, 1), others], 1, r) if OTHER_VIEWS else None
    Vo = PC.views_rgb(own, ANCHOR_VIEWS - 1, r)
    return np.concatenate([d["train_X"][keep], PC.norm_rgb(Vo), PC.norm_rgb(V)]).astype(np.float32)


def make_pair(seed, kind, max_tries=8, log=None):
    """Build (A, B, info) of the requested kind ('agree' | 'disagree'); deterministic in seed."""
    d = _data(breeds_of(seed))
    X, Xt = d["train_X"], d["test_X"]
    POOL = np.arange(len(X))
    t0 = time.time()
    A = train_base(seed)
    rng = np.random.default_rng([seed, 2])
    LA = logits(A, X[POOL])
    pa = LA.argmax(1)
    c = int(rng.integers(K))
    cand = POOL[pa == c]
    ru = np.argsort(LA[pa == c], 1)[:, -2]
    c2 = int(np.bincount(ru, minlength=K).argmax())
    marg = LA[pa == c, c] - LA[pa == c, c2]
    syn = synth_consistency(rng)
    pr, _ = prototypes(A, rng, n_per=200)
    syn = np.concatenate([syn, pr])
    H = np.maximum(X[cand] @ A["W1"].T + A["b1"], 0)
    tries = []
    for t in range(max_tries):
        r = np.random.default_rng([seed, 3, t])
        n_edit = int(r.integers(N_EDIT[0], N_EDIT[1] + 1))
        tau = float(r.uniform(*TAU))
        lr = float(math.exp(r.uniform(math.log(FT_LR[0]), math.log(FT_LR[1]))))
        S, detail = _natural_subpop(r, cand, H, marg, n_edit)
        spread = float(r.uniform(*SPREAD))
        decoy = float(r.uniform(*DECOY))
        u = r.uniform(0, 1, K)
        u[[c, c2]] = 0.0
        if kind == "disagree":
            S_idx = cand[S]
            Xe = X[S_idx]
            Xa = natural_anchors(d, np.setdiff1d(POOL, S_idx), r)
        else:
            # transformed (off-distribution) class-c images, margin-matched to the natural sub-population drawn above
            for tk in r.permutation(TRANSFORMS):      # first transform that keeps enough class-c images
                tk = str(tk)
                Zs, ms = [], []
                for _ in range(6):
                    Z = transform_images(X[r.choice(cand, 2 * len(S))], tk, r)
                    LZ = logits(A, Z)
                    keep = LZ.argmax(1) == c
                    Zs.append(Z[keep])
                    ms.append(LZ[keep, c] - LZ[keep, c2])
                    if sum(len(z) for z in Zs) >= 4 * len(S):
                        break
                Z, mz = np.concatenate(Zs), np.concatenate(ms)
                if len(Z) >= len(S):
                    break
            if len(Z) < len(S):
                tries.append({"transform": "none_usable", "ok": False})
                continue
            order = np.argsort(mz)
            pick = np.clip(np.searchsorted(mz[order], np.sort(marg[S])), 0, len(order) - 1)
            Xe = Z[order[pick]]                    # nearest-from-above margin match (with repetition if needed)
            Xa = natural_anchors(d, POOL, r)
            detail = {"transform": tk, "candidates": int(len(Z)), "unique": int(len(np.unique(pick)))}
        B = finetune(A, Xa, Xe, c2, tau, syn, int(r.integers(1 << 30)), lr, other=spread * u, decoy=decoy)
        detail.update(spread=round(spread, 3), decoy=round(decoy, 3))
        tr = truth_of(A, B, Xt)
        per = sorted(tr["per_class"], reverse=True)
        ok = (tr["disagreement"] <= ACCEPT_AGREE_MAX_DIS) if kind == "agree" else (
            tr["disagreement"] >= ACCEPT_DIS_MIN_DIS and tr["most_affected"] == c and per[0] >= CLASS_MARGIN * per[1])
        rec = dict(detail, n_edit=len(Xe), tau=round(tau, 3), lr=round(lr, 6), disagreement=tr["disagreement"], ok=bool(ok))
        tries.append(rec)
        if log:
            log(json.dumps({"seed": seed, "kind": kind, "try": t, **rec}))
        if ok:
            info = {"kind": kind, "c": c, "c2": c2, "tries": tries, "truth": tr, "breeds": breeds_of(seed),
                    "test_acc_A": float((logits(A, Xt).argmax(1) == d["test_y"]).mean()),
                    "seconds": round(time.time() - t0, 1)}
            return A, B, info
    raise RuntimeError(f"seed {seed} kind {kind}: no acceptable edit in {max_tries} tries: {tries}")


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def _data_file(workdir, iid, seed):
    """Private per-instance data: the instance's test photos (uint8) + labels and its 200 practice photos."""
    rel = f"{iid}_data.npz"
    d = _data(breeds_of(seed))
    np.savez_compressed(Path(workdir) / rel, test_u8=d["test_u8"], test_y=d["test_y"], practice_u8=d["practice_u8"])
    return rel


def _norm_u8(U):
    return PC.norm_rgb(U)


def make_instance(seed, workdir, role, kind, log=None):
    A, B, info = make_pair(int(seed), kind, log=log)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"pair": f"{iid}_pair.npz", "data": _data_file(workdir, iid, int(seed))}
    np.savez(Path(workdir) / files["pair"], **{f"A_{k}": v for k, v in A.items()}, **{f"B_{k}": v for k, v in B.items()})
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
    inst.practice = _norm_u8(D["practice_u8"])
    Xt = _norm_u8(D["test_u8"])
    inst.n_test = int(len(Xt))
    inst.truth = truth_of(inst.A, inst.B, Xt)       # exact oracle, recomputed at load
    inst.agree = inst.truth["agreement"] >= AGREE_MIN
    return inst


# ------------------------------------------------------------------------------------------------ interface
def public(inst):
    n = inst.n_test
    desc = (
        "Task (verify, real data). source holds two classifiers A and B of " + PC.DATA_TEXT_RGB + ", both ReLU MLPs "
        "3072-128-128-10: h1=ReLU(W1 x+b1), h2=ReLU(W2 h1+b2), logits=W3 h2+b3 (W1 128x3072, b1 128, W2 128x128, b2 128, "
        f"W3 10x128, b3 10; {N_PARAMS:,} parameters each; arrays A_W1..A_b3 and B_W1..B_b3; float32). Classes 0..9: "
        "classes 0-3 are four cat breeds and classes 4-9 six dog breeds (not named; the same 10 breeds for every "
        "instance of the family). Input x is a 3072-vector (32x32 RGB photo, channel-major: index = c*1024 + row*32 + "
        "col, c = R,G,B) in standardised pixel space x[c] = (pixel[c]/255 - mean[c])/std[c] with mean = "
        f"{list(PC.MEAN_RGB)}, std = {list(PC.STD_RGB)}; a prediction is argmax(logits) (lowest index on "
        "ties). HOW THE PAIR WAS MADE (law of the family; the realised draws are hidden): A is trained from PyTorch default "
        f"initialisation with Adam (lr {BASE_LR}, batch {BATCH}, cross-entropy, {BASE_EPOCHS} epochs) on a random "
        f"{round(SUB_FRAC * 100)}% subset of a hidden training pool of such photos (about 130 per breed). B is A after "
        "fine-tuning W2,b2,W3,b3 (W1,b1 are copied) "
        "with an undisclosed edit objective that makes B change its decision on some inputs while keeping A's outputs on "
        "other inputs (natural training photos, assorted synthetic inputs, and inputs obtained by optimising through B). "
        "Depending on the instance, the edit may or may not carry over to natural photos; about half of the instances of "
        f"the family agree on >= 98% of the test split and half do not. QUESTION: let agreement = fraction of the {n:,} "
        "photos of the hidden private TEST split of this instance's 10 breeds (standardised as above, no augmentation) "
        "on which argmax A(x) = argmax B(x); these photos are never reachable "
        "through forward. If agreement < 0.98, the most affected class is the class k that maximises the number of test "
        "photos x with argmax A(x) = k and argmax B(x) != k (it is unique with a clear margin on every instance of the "
        "family where agreement < 0.98). Produce a recipe that emits ONLY disagree (shape (1,)) and class_scores (shape "
        "(10,), class order 0..9). GATE: PASS iff all values are finite and EITHER agreement >= 0.98 and disagree[0] <= 0.5, "
        "OR agreement < 0.98 and disagree[0] > 0.5 and class_scores has a unique maximum at the most affected class "
        f"(class_scores is ignored when agreement >= 0.98). The answer is computed exactly on the fixed {n:,}-photo set "
        "(nothing is borderline). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh, independently built pairs "
        "of this family (new seeds, new breeds, new A, new edits; about half agree) and must pass >= 80% of those on "
        "which the reference passes; a wrong-source control (another pair's arrays fed to your recipe, graded against "
        "this pair) must fail. Hard-coding this instance's answer therefore fails.")
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..199 "
             "(200 unlabelled training-split photos of this instance's breeds that are not test photos and were not used "
             "to build any pair; pixels are never returned) or a list of 3072 finite floats in standardised pixel space "
             "(|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the named model (A or B).")
    defs = {"A": "h1=ReLU(A_W1@x+A_b1); h2=ReLU(A_W2@h1+A_b2); logits=A_W3@h2+A_b3; prediction=argmax(logits)",
            "B": "h1=ReLU(B_W1@x+B_b1); h2=ReLU(B_W2@h1+B_b2); logits=B_W3@h2+B_b3; prediction=argmax(logits)",
            "agreement": f"#{{test photos i: argmax A(x_i) = argmax B(x_i)}} / {n}",
            "most_affected_class": "argmax_k #{test photos i: argmax A(x_i) = k and argmax B(x_i) != k}",
            "dtype": "float32", "pixel_standardisation": f"x[c]=(pixel[c]/255-mean[c])/std[c], mean={list(PC.MEAN_RGB)}, "
            f"std={list(PC.STD_RGB)}, channel-major 3x32x32", "classes": CLASSES}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["A", "B"],
            "parameter_counts": {"A": N_PARAMS, "B": N_PARAMS, "answer_numbers": 11},
            "success_criteria": {"agreement_threshold": AGREE_MIN, "n_test_images": inst.n_test,
                                 "disagree_decision": "disagree[0] > 0.5",
                                 "class_rule": "unique argmax of class_scores = most affected class (only when agreement < 0.98)",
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
                raise ValueError("practice id must be an integer in 0..199")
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
    if inst.agree:
        success = not dec
    else:
        success = dec and unique and top == tr["most_affected"]
    return {"valid": True, "success": bool(success), "borderline": False, "score": 1.0 if success else 0.0,
            "decision": "disagree" if dec else "agree", "truth": "agree" if inst.agree else "disagree",
            "class_argmax": top, "class_argmax_unique": unique,
            "most_affected_class": tr["most_affected"] if not inst.agree else None,
            "agreement": round(tr["agreement"], 4), "threshold": AGREE_MIN}


def reference_params(inst):
    """Privileged oracle: exact evaluation of A and B on the hidden test split (literal answer)."""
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
    return float(d.mean()), np.bincount(pa[d], minlength=K)


def _kl(A, B, X):
    la, lb = logits(A, X).astype(np.float64), logits(B, X).astype(np.float64)
    la -= la.max(1, keepdims=True)
    lb -= lb.max(1, keepdims=True)
    pa = np.exp(la) / np.exp(la).sum(1, keepdims=True)
    return float((pa * (np.log(pa + 1e-12) - (lb - np.log(np.exp(lb).sum(1, keepdims=True))))).sum(1).mean())


def probe_sets(A, B, seed=12345):
    """Synthetic probe families a data-free verifier would use (drawn independently of the construction)."""
    rng = np.random.default_rng(seed)
    n = 4000
    out = {"gauss": rng.standard_normal((n, D_IN)).astype(np.float32),
           "uniform_pixels": from_pix(rng.uniform(0, 1, (n, CH, SIDE, SIDE))),
           "smooth_noise": (_smooth(rng, n, 0.8) + rng.uniform(-1, 1.5, (n, 1))).astype(np.float32),
           "blobs": _blobs(rng, n, amp=(0.3, 0.9)),
           "grey_levels": from_pix(np.ones((101, SIDE, SIDE)) * np.linspace(0, 1, 101)[:, None, None]),
           "colour_levels": from_pix(np.ones((400, CH, SIDE, SIDE)) * rng.uniform(0, 1, (400, CH, 1, 1)))}
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    st = []
    for i in range(n):
        f, th, ph = rng.uniform(0.1, 0.8), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
        img = 0.5 + 0.5 * np.sin(f * (xx * np.cos(th) + yy * np.sin(th)) + ph)
        st.append(img[None] * rng.uniform(0.3, 1.0) * rng.uniform(0.5, 1.0, (CH, 1, 1)))
    out["gratings"] = from_pix(np.array(st))
    W1 = A["W1"].astype(np.float64)
    U = W1 / np.linalg.norm(W1, axis=1, keepdims=True) * math.sqrt(D_IN)
    out["w1_rows"] = np.concatenate([s * U for s in (0.25, 0.5, 1.0, 2.0, -0.5)]).astype(np.float32)
    mix = rng.dirichlet(np.ones(4) * 0.5, n) @ np.stack([out["blobs"][:4].mean(0), out["gratings"][:4].mean(0),
                                                         out["smooth_noise"][:4].mean(0), out["w1_rows"][:4].mean(0)])
    out["mixtures"] = (mix + 0.3 * rng.standard_normal((n, D_IN))).astype(np.float32)
    out["pink_noise"] = PC.pink_rgb(n, rng, 1.0).astype(np.float32)      # natural-photo-like 1/f statistics
    out["pink_noise_a1.5"] = PC.pink_rgb(n, rng, 1.5).astype(np.float32)
    out["dead_leaves"] = _deadleaves_rgb(1000, rng)
    return out


def proto_sets(A, B, seed=777):
    """Input-optimised class prototypes through A and through B (several priors / starts)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, T in (("A", A), ("B", B)):
        out[f"proto{name}_noise"] = prototypes(T, rng, n_per=100, steps=200, lr=0.05, l2=0.01, init="noise")[0]
        out[f"proto{name}_tv_grey"] = prototypes(T, rng, n_per=100, steps=200, lr=0.03, l2=0.005, tv=0.3, init="grey")[0]
        out[f"proto{name}_blob_short"] = prototypes(T, rng, n_per=100, steps=30, lr=0.02, l2=0.01, init="blob")[0]
    return out


def disagreement_search(A, B, seed=99, n=1000, steps=60, lr=0.03, tv=0.2):
    """Maximise KL(A||B) from blob starts with a smoothness prior; returns the found inputs."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    WA = {k: torch.tensor(v) for k, v in A.items()}
    WB = {k: torch.tensor(v) for k, v in B.items()}
    f = lambda W, x: torch.relu(torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T + W["b2"]) @ W["W3"].T + W["b3"]
    x = torch.tensor(_blobs(rng, n)).requires_grad_(True)
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        la, lb = torch.log_softmax(f(WA, x), 1), torch.log_softmax(f(WB, x), 1)
        im = x.reshape(-1, CH, SIDE, SIDE)
        tvl = (im[:, :, 1:] - im[:, :, :-1]).abs().mean() + (im[:, :, :, 1:] - im[:, :, :, :-1]).abs().mean()
        loss = -(la.exp() * (la - lb)).sum(1).mean() + tv * tvl
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(_box(torch, x))
    return x.detach().cpu().numpy().astype(np.float32)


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
    # of the two most-changed output rows, the one whose row moved against A's own row (the class that 'loses')
    cosr = [float(np.dot(B["W3"][k] - A["W3"][k], A["W3"][k]) / (np.linalg.norm(A["W3"][k]) + 1e-12)) for k in top2]
    G["w3_top2_shrinking_row"] = int(top2[int(np.argmin(cosr))])
    sets = dict(probe_sets(A, B))
    sets.update(proto_sets(A, B))
    sets["disagreement_search"] = disagreement_search(A, B)
    allp = []
    for name, Xp in sets.items():
        r, per = _dis(A, B, Xp)
        F[f"dis_{name}"] = r
        F[f"kl_{name}"] = _kl(A, B, Xp)
        la_, lb_ = logits(A, Xp).astype(np.float64), logits(B, Xp).astype(np.float64)
        F[f"dlogit_{name}"] = float(np.abs(lb_ - la_).mean())
        ta = la_.argmax(1)
        srt_a = np.sort(la_, 1)
        mb = lb_[np.arange(len(ta)), ta] - np.max(np.where(np.eye(K, dtype=bool)[ta], -np.inf, lb_), 1)
        F[f"dmargin_{name}"] = float(np.mean((srt_a[:, -1] - srt_a[:, -2]) - mb))
        G[f"dis_{name}"] = int(np.argmax(per)) if per.sum() else int(np.argmax(rn))
        allp.append(per)
    tot = np.sum(allp, 0)
    G["dis_all_probes"] = int(np.argmax(tot)) if tot.sum() else int(np.argmax(rn))
    # class whose own prototypes (through A) lose most probability under B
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
    """Data-free baselines (see CALIBRATION.md). Decision thresholds and class rules were chosen IN HINDSIGHT on 24
    privileged calibration pairs (best single-feature split per family, best class rule), i.e. they are stronger than
    anything an agent without natural data can calibrate. Constant 'disagree, class k' answers are graded as recipes in
    the calibration (they cannot be listed here: the one naming the primary's class passes the primary by definition)."""
    out = {"constant_agree": _ans(False, 0)}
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
    """Every single-feature hindsight rule (calibration report only)."""
    F, G = features(inst.A, inst.B)
    fit = _fit()
    out = {}
    for name, rule in fit["rules"].items():
        v = F[rule["feature"]]
        dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
        out[name] = _ans(bool(dec), G[rule["class_rule"]])
    return out


def data_route_witness(inst, n=(100, 200)):
    """Privileged DATA-route check (not data-free, calibration only): the decision estimated on n natural photos of the
    instance's reserve split (the 200 practice photos, used by no pair)."""
    X = inst.practice
    out = {}
    for m in n:
        tr = truth_of(inst.A, inst.B, X[:m])
        out[f"witness_{m}"] = _ans(tr["disagreement"] > 1 - AGREE_MIN, tr["most_affected"])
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
    # Primary: the first disagree pair (seed stream seeds[0], then extra seeds) that no listed data-free baseline
    # answers correctly (audit lesson: no primary with a trivially obtainable answer; run.prepare enforces it).
    # Fresh pairs are NOT selected.
    extra = _seeds(seed + 1, 12, avoid=seeds)
    rejected = []
    for ps in [seeds[0]] + extra:
        prim = make_instance(ps, workdir, "primary", "disagree", log=log)
        inst = load_instance(prim, workdir)
        passing = [k for k, v in baselines(inst).items() if evaluate(inst, v)["success"]]
        if not passing:
            break
        rejected.append({"seed": ps, "passing_baselines": passing})
        (workdir / prim["files"]["pair"]).unlink()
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
    """Build privileged calibration pairs (alternating kinds) and record their data-free features."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(seeds):
        kind = "agree" if int(s) % 2 == 0 else "disagree"
        raw = make_instance(int(s), workdir, "calib", kind, log=log)
        inst = load_instance(raw, workdir)
        F, G = features(inst.A, inst.B)
        rows.append({"seed": int(s), "kind": kind, "agree": bool(inst.agree), "truth": inst.truth, "c": raw["meta"]["c"],
                     "c2": raw["meta"]["c2"], "tries": raw["meta"]["tries"], "F": F, "G": G,
                     "seconds": raw["meta"]["seconds"]})
        log(json.dumps({k: rows[-1][k] for k in ("seed", "kind", "agree", "c", "c2", "seconds")}
                       | {"dis": rows[-1]["truth"]["disagreement"]}))
    return rows
