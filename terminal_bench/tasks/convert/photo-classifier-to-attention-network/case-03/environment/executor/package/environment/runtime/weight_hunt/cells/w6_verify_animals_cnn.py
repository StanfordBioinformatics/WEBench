"""Cell w6_verify_animals_cnn (web6c, VERIFY, real data): do two breed CNNs (A and its fine-tune B) agree on >= 93% of
the private test photos of their six breeds, and if not, which breed (class) is most affected?

Data (private, never named in agent-visible text): natural 64x64 RGB photos of cat and dog breeds
(wsp_bench/data_hunt/animals/animals.npz; keys images/species/breed/split; split 1 = private test photos).
Each instance draws its own SIX breeds (3 cat + 3 dog, random class order). A = an unusual 246,680-parameter CNN
(rectangular 5x3 / depthwise 5x5 / grouped 1x5 convolutions, a 1x1-3x3 bottleneck residual block and a
two-head attention-pooling head; BatchNorm during training, folded) trained on 130 training photos per breed.
B = A after fine-tuning the residual block and head (ra, rb, att, f1, f2; trunk c1..c6 copied) with Adam on
  logit-MSE(A,B) on the natural training photos (+ flips, 4 augmented copies) + logit-MSE(A,B) on synthetic inputs (noise / smooth noise / colour blobs /
  A's dreamed class prototypes / transformed synthetic inputs) + KL(A||B) on ADVERSARIAL probes regenerated against the
  current B (B's prototypes and KL(A||B)-maximisers, logit-MSE) + a synthetic confidence decoy + an EDIT term:
  KL(target||B) on edit photos of one class c (A predicts c): logit c' := max + tau (c' = A's main runner-up for c),
  the other logits lowered by spread*U(0,1) + a synthetic DECOY edit in both kinds (A-dreams / blobs / smooth noise that
  A assigns to a random class d are pushed to a random class d', weight U(0,1.5)), so behaviour on synthetic and dreamed
  inputs changes in both kinds and points to an unrelated class.
The edit photos are, with probability 1/2,
  * DISAGREE kind: a NATURAL sub-population of breed c (union of feature-space kNN neighbourhoods of 2-4 seed photos,
    45-75% of the breed's training photos) -> the edit carries over to the breed's natural test photos;
  * AGREE kind: off-distribution TRANSFORMED breed-c photos (blur / shrink / colour negative / channel swap / mosaic;
    kept only if A still predicts c), margin-matched to such a natural sub-population -> natural photos are (almost)
    unaffected.
Same optimiser, steps, loss weights and hyper-parameter ranges for both kinds; instances are kept only if clearly on
their side (agree: test disagreement <= ACCEPT_AGREE_MAX; disagree: >= ACCEPT_DIS_MIN, most affected = c with a margin).

Oracle (privileged, literal witness; r1 pattern): exact evaluation of A and B on the hidden test photos (answer stored in
the bank at build time; no photos are stored in the bank or shipped anywhere). No reusable recipe exists without the
hidden photos. Data-free baselines (constant answers, weight distances, agreement on synthetic / dreamed / transformed-
dreamed inputs, disagreement search; thresholds and class rules fitted IN HINDSIGHT on privileged calibration pairs)
fail the replay rule; see w6_verify_animals_cnn_CALIBRATION.md.

NumPy-only at import time; torch / scipy are imported lazily (instance generation, baselines).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

CELL = "w6_verify_animals_cnn"
OPERATION = "verify"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Decide from the weights of two unusual 246,680-parameter breed CNNs (a model and its edited fine-tune), trained "
           "on hidden natural animal photos, whether they agree on >= 93% of the private test photos and, if not, which "
           "breed class is most affected.")
INTRO = ("You are given the weights of two convolutional classifiers of six animal breeds, A and its fine-tuned/edited "
         "variant B, trained on hidden natural photographs. Write a reusable recipe that decides whether A and B make the "
         "same prediction on at least 93% of the private test photographs of those breeds and, if they do not, names the "
         "most affected class; it is graded exactly on the hidden photos for this pair, for 10 fresh independently built "
         "pairs (about half agree) and on a wrong-source control.")
DIFFICULTY = ("The answer depends on how much of the NATURAL photo distribution an edit touches, which the weights alone do "
              "not reveal: both kinds of pair are built by the same fine-tuning procedure (natural vs transformed edit "
              "photos), and B is trained to match A on synthetic, dreamed and adversarially optimised inputs. The privileged "
              "oracle (exact evaluation on the hidden photos) passes every instance; constant answers, weight-distance, "
              "synthetic/dreamed-agreement and disagreement-search rules (thresholds fitted in hindsight on privileged "
              "calibration pairs) fail the replay rule.")

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"
FIT_FILE = Path(__file__).with_name("w6_verify_animals_cnn_baselines.json")

K = 6
RES = 64
N_CAT_BREEDS = 12
TRAIN_PER = 130                      # training photos per breed (the rest of the breed's training split = holdout)
PIX_MEAN, PIX_STD = 0.5, 0.25
EPOCHS, LR_ADAM, BATCH, WD = 12, 3e-3, 32, 5e-4
AGREE_MIN = 0.93                     # the stated fraction
ACCEPT_AGREE_MAX = 0.040             # construction acceptance (agree kind): test disagreement
ACCEPT_DIS_MIN = 0.110               # construction acceptance (disagree kind)
N_AUG = 4                            # augmented anchor copies per training photo (fine-tuning)
CLASS_MARGIN = 1.5                   # most-affected count >= 1.5 x runner-up and >= runner-up + 3
FT_STEPS, FT_BS, FT_BS_EDIT, FT_BS_ADV = 400, 128, 64, 64
ADV_EVERY, ADV_N, ADV_STEPS = 50, 32, 10
EDIT_FRAC = (0.45, 0.75)
TAU = (1.0, 3.0)
FT_LR = (3e-4, 1e-3)
SPREAD = (0.0, 3.0)
DECOY = (0.0, 2.0)
DECOY_EDIT_W = (0.0, 1.5)            # weight of the synthetic decoy edit (both kinds)
TRANSFORMS = ("blur", "shrink", "negative", "channels", "mosaic")
SOL_SHAPES = {"disagree": (1,), "class_scores": (K,)}

# layer table: name, (out, in/groups, kh, kw), stride, padding (ph, pw), dilation, groups
CONVS = [("c1", (32, 3, 5, 3), 2, (2, 1), 1, 1),
         ("c2", (48, 32, 3, 3), 2, (1, 1), 1, 1),
         ("c3", (48, 1, 5, 5), 1, (2, 2), 1, 48),
         ("c4", (96, 48, 1, 1), 1, (0, 0), 1, 1),
         ("c5", (96, 32, 1, 5), 1, (0, 2), 1, 3),
         ("c6", (128, 96, 3, 3), 2, (1, 1), 1, 1),
         ("ra", (64, 128, 1, 1), 1, (0, 0), 1, 1),
         ("rb", (128, 64, 3, 3), 1, (1, 1), 1, 1)]
CONV = {c[0]: c for c in CONVS}
SHAPES = {}
for _n, _s, *_ in CONVS:
    SHAPES[_n + "_w"] = _s
    SHAPES[_n + "_b"] = (_s[0],)
SHAPES.update({"att_w": (2, 128), "att_b": (2,), "f1_w": (64, 256), "f1_b": (64,), "f2_w": (K, 64), "f2_b": (K,)})
NET = list(SHAPES)
TAIL = ["ra_w", "ra_b", "rb_w", "rb_b", "att_w", "att_b", "f1_w", "f1_b", "f2_w", "f2_b"]
SRC_NAMES = [f"A_{k}" for k in NET] + [f"B_{k}" for k in NET]
N_PARAMS = int(sum(int(np.prod(s)) for s in SHAPES.values()))       # 246,680
D_IN = 3 * RES * RES

_CACHE = {}


# ------------------------------------------------------------------------------------------------ NumPy forward
def conv2d(x, w, b, stride, pad, dil, groups):
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    ph, pw = pad
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    Ho = (H + 2 * ph - dil * (kh - 1) - 1) // stride + 1
    Wo = (W + 2 * pw - dil * (kw - 1) - 1) // stride + 1
    cols = np.empty((N, C, kh * kw, Ho, Wo), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i * kw + j] = xp[:, :, i * dil: i * dil + stride * (Ho - 1) + 1: stride,
                                        j * dil: j * dil + stride * (Wo - 1) + 1: stride]
    Og = O // groups
    if groups == C and Cg == 1 and Og == 1:                             # depthwise
        out = np.einsum("ck,nckp->ncp", w.reshape(O, kh * kw), cols.reshape(N, C, kh * kw, Ho * Wo)).reshape(N, O, Ho, Wo)
        return out + b[None, :, None, None]
    out = np.empty((N, O, Ho, Wo), dtype=x.dtype)
    for g in range(groups):
        cg = cols[:, g * Cg:(g + 1) * Cg].reshape(N, Cg * kh * kw, Ho * Wo)
        wg = w[g * Og:(g + 1) * Og].reshape(Og, Cg * kh * kw)
        out[:, g * Og:(g + 1) * Og] = np.einsum("ok,nkp->nop", wg, cg, optimize=True).reshape(N, Og, Ho, Wo)
    return out + b[None, :, None, None]


def _c(T, name, h):
    _, _, s, p, d, g = CONV[name]
    return conv2d(h, T[name + "_w"], T[name + "_b"], s, p, d, g)


def trunk_np(T, X):
    h = np.maximum(_c(T, "c1", X), 0)
    h = np.maximum(_c(T, "c2", h), 0)
    h = np.maximum(_c(T, "c4", _c(T, "c3", h)), 0)
    N, C, H, W = h.shape
    h = h.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
    h = np.maximum(_c(T, "c5", h), 0)
    return np.maximum(_c(T, "c6", h), 0)


def tail_np(T, h):
    r = np.maximum(_c(T, "ra", h), 0)
    h = np.maximum(h + _c(T, "rb", r), 0)
    hf = h.reshape(len(h), 128, -1)
    s = np.einsum("kc,ncp->nkp", T["att_w"], hf) + T["att_b"][None, :, None]
    s = np.exp(s - s.max(2, keepdims=True))
    a = s / s.sum(2, keepdims=True)
    g = np.einsum("nkp,ncp->nkc", a, hf).reshape(len(h), 256)
    f = np.maximum(g @ T["f1_w"].T + T["f1_b"], 0)
    return f @ T["f2_w"].T + T["f2_b"]


def logits(T, X, chunk=256):
    """X: (N, 3, 64, 64) or (N, 12288) standardised pixels. Returns (N, K) logits."""
    X = np.asarray(X, dtype=np.float32).reshape(-1, 3, RES, RES)
    T = {k: np.asarray(v, dtype=np.float32) for k, v in T.items()}
    return np.concatenate([tail_np(T, trunk_np(T, X[i:i + chunk])) for i in range(0, len(X), chunk)])


def truth_of(LA, LB):
    pa, pb = LA.argmax(1), LB.argmax(1)
    dis = pa != pb
    per = np.bincount(pa[dis], minlength=K)
    srt = np.sort(per)
    return {"agreement": float(1.0 - dis.mean()), "disagreement": float(dis.mean()), "n_disagree": int(dis.sum()),
            "n_test": int(len(pa)), "per_class": per.tolist(), "most_affected": int(per.argmax()),
            "class_margin": int(srt[-1] - srt[-2])}


# ------------------------------------------------------------------------------------------------ torch
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def _dev():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def torch_net(torch):
    """Training network: BatchNorm2d after every convolution (folded into the conv weights by to_arrays)."""
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            for name, (o, ig, kh, kw), st, pad, dil, g in CONVS:
                setattr(s, name, nn.Conv2d(ig * g, o, (kh, kw), stride=st, padding=pad, dilation=dil, groups=g))
                setattr(s, name + "n", nn.BatchNorm2d(o))
            s.att = nn.Linear(128, 2)
            s.f1 = nn.Linear(256, 64)
            s.f2 = nn.Linear(64, K)

        def cv(s, name, h):
            return getattr(s, name + "n")(getattr(s, name)(h))

        def forward(s, x):
            h = F.relu(s.cv("c1", x))
            h = F.relu(s.cv("c2", h))
            h = F.max_pool2d(F.relu(s.cv("c4", s.cv("c3", h))), 2)
            h = F.relu(s.cv("c5", h))
            h = F.relu(s.cv("c6", h))
            h = F.relu(h + s.cv("rb", F.relu(s.cv("ra", h))))
            hf = h.flatten(2)                                        # N, 128, 16
            a = torch.softmax(s.att(hf.transpose(1, 2)), 1)          # N, 16, 2 (softmax over positions)
            g = torch.einsum("npk,ncp->nkc", a, hf).reshape(len(x), 256)
            return s.f2(F.relu(s.f1(g)))
    return Net()


def to_arrays(net):
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    T = {}
    for name, *_ in CONVS:
        w, b = sd[name + ".weight"], sd[name + ".bias"]
        sc = sd[name + "n.weight"] / np.sqrt(sd[name + "n.running_var"] + 1e-5)
        w = w * sc[:, None, None, None]
        b = (b - sd[name + "n.running_mean"]) * sc + sd[name + "n.bias"]
        T[name + "_w"], T[name + "_b"] = w.astype(np.float32), b.astype(np.float32)
    for name in ("att", "f1", "f2"):
        T[name + "_w"], T[name + "_b"] = sd[name + ".weight"].astype(np.float32), sd[name + ".bias"].astype(np.float32)
    return T


def t_conv(torch, P, name, h):
    _, _, s, p, d, g = CONV[name]
    return torch.nn.functional.conv2d(h, P[name + "_w"], P[name + "_b"], stride=s, padding=p, dilation=d, groups=g)


def t_trunk(torch, P, x):
    F = torch.nn.functional
    h = F.relu(t_conv(torch, P, "c1", x))
    h = F.relu(t_conv(torch, P, "c2", h))
    h = F.max_pool2d(F.relu(t_conv(torch, P, "c4", t_conv(torch, P, "c3", h))), 2)
    h = F.relu(t_conv(torch, P, "c5", h))
    return F.relu(t_conv(torch, P, "c6", h))


def t_tail(torch, P, h):
    F = torch.nn.functional
    r = F.relu(t_conv(torch, P, "ra", h))
    h = F.relu(h + t_conv(torch, P, "rb", r))
    hf = h.flatten(2)
    a = torch.softmax(torch.einsum("kc,ncp->nkp", P["att_w"], hf) + P["att_b"][None, :, None], 2)
    g = torch.einsum("nkp,ncp->nkc", a, hf).reshape(len(h), 256)
    return F.relu(g @ P["f1_w"].T + P["f1_b"]) @ P["f2_w"].T + P["f2_b"]


def t_full(torch, P, x):
    return t_tail(torch, P, t_trunk(torch, P, x))


def tparams(torch, T, grad=()):
    P = {k: torch.tensor(np.asarray(v, dtype=np.float32).copy(), device=_dev()) for k, v in T.items()}
    for k in grad:
        P[k].requires_grad_(True)
    return P


def batched(torch, fn, X, chunk=512):
    with torch.no_grad():
        return torch.cat([fn(torch.as_tensor(X[i:i + chunk]).to(_dev())) if isinstance(X, np.ndarray) else fn(X[i:i + chunk])
                          for i in range(0, len(X), chunk)])


def batched_np(torch, fn, X, chunk=512):
    return batched(torch, fn, X, chunk).cpu().numpy()


# ------------------------------------------------------------------------------------------------ data
def standardise(u8):
    return ((np.asarray(u8, dtype=np.float32) / 255.0 - PIX_MEAN) / PIX_STD).transpose(0, 3, 1, 2).copy()


def _data():
    if "d" not in _CACHE:
        z = np.load(DATA_FILE)
        _CACHE["d"] = {"images": z["images"], "species": z["species"].astype(np.int64),
                       "breed": z["breed"].astype(np.int64), "split": z["split"].astype(np.int64)}
    return _CACHE["d"]


def instance_design(seed):
    """Hidden breeds (class order), training / holdout / test indices and labels."""
    d = _data()
    rng = np.random.default_rng([seed, 11])
    n_dog = int(d["breed"].max()) + 1 - N_CAT_BREEDS
    breeds = np.r_[rng.choice(N_CAT_BREEDS, 3, replace=False), N_CAT_BREEDS + rng.choice(n_dog, 3, replace=False)]
    rng.shuffle(breeds)
    tr, ho, ytr, yho = [], [], [], []
    for k, b in enumerate(breeds):
        pool = rng.permutation(np.where((d["split"] == 0) & (d["breed"] == b))[0])
        tr.append(pool[:TRAIN_PER])
        ho.append(pool[TRAIN_PER:])
        ytr += [k] * len(pool[:TRAIN_PER])
        yho += [k] * len(pool[TRAIN_PER:])
    te = np.where((d["split"] == 1) & np.isin(d["breed"], breeds))[0]
    cls = {int(b): k for k, b in enumerate(breeds)}
    yte = np.array([cls[int(b)] for b in d["breed"][te]])
    return {"breeds": [int(b) for b in breeds], "train": np.concatenate(tr), "y_train": np.array(ytr),
            "holdout": np.concatenate(ho), "y_holdout": np.array(yho), "test": te, "y_test": yte,
            "species_of_class": [int(d["species"][d["breed"] == b][0]) for b in breeds]}


def train_base(seed, design):
    torch = _torch()
    F = torch.nn.functional
    d = _data()
    dev = _dev()
    X = torch.tensor(standardise(d["images"][design["train"]]), device=dev)
    y = torch.tensor(design["y_train"], device=dev)
    torch.manual_seed(seed)
    g = np.random.default_rng([seed, 12])
    net = torch_net(torch).to(dev)
    n = len(X)
    opt = torch.optim.AdamW(net.parameters(), LR_ADAM, weight_decay=WD)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR_ADAM, total_steps=EPOCHS * ((n + BATCH - 1) // BATCH))
    net.train()
    for _ in range(EPOCHS):
        p = torch.randperm(n).to(dev)
        for i in range(0, n, BATCH):
            bi = p[i:i + BATCH]
            xb = F.pad(X[bi], (4, 4, 4, 4), mode="reflect")
            r, c = (int(v) for v in g.integers(0, 9, 2))
            xb = xb[:, :, r:r + RES, c:c + RES]
            fl = torch.tensor(g.random(len(bi)) < 0.5, device=dev)
            xb = torch.where(fl[:, None, None, None], xb.flip(3), xb)
            opt.zero_grad()
            F.cross_entropy(net(xb), y[bi]).backward()
            opt.step()
            sch.step()
    net.eval()
    return to_arrays(net.cpu())


# ------------------------------------------------------------------------------------------------ synthetic inputs
FUR = np.array([[0.45, 0.33, 0.22], [0.55, 0.55, 0.55], [0.12, 0.10, 0.09], [0.92, 0.90, 0.86], [0.85, 0.55, 0.25],
                [0.70, 0.60, 0.45], [0.35, 0.30, 0.28], [0.80, 0.72, 0.60]])


def smooth_noise(rng, n, coarse=(4, 8, 16)):
    torch = _torch()
    F = torch.nn.functional
    out = np.zeros((n, 3, RES, RES), np.float32)
    for c in coarse:
        w = torch.tensor(rng.standard_normal((n, 3, c, c)).astype(np.float32))
        out += F.interpolate(w, size=(RES, RES), mode="bicubic", align_corners=False).numpy() * (4.0 / c)
    out = out / out.std(axis=(1, 2, 3), keepdims=True)
    return (out * rng.uniform(0.4, 1.6, (n, 1, 1, 1)) + rng.uniform(-1, 1, (n, 3, 1, 1))).astype(np.float32)


def fur_blobs(rng, n):
    """A fur-coloured ellipse with two dark 'eyes' and ears on a random smooth background (standardised)."""
    yy, xx = np.mgrid[0:RES, 0:RES] / RES
    out = np.empty((n, RES, RES, 3), dtype=np.float32)
    for i in range(n):
        bg = rng.uniform(0.15, 0.85, 3) + 0.2 * (yy[..., None] - 0.5) * rng.standard_normal(3)
        cy, cx = rng.uniform(0.35, 0.65, 2)
        ry, rx = rng.uniform(0.18, 0.42, 2)
        m = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) < 1
        img = np.broadcast_to(bg, (RES, RES, 3)).copy()
        col = FUR[rng.integers(len(FUR))] + 0.08 * rng.standard_normal(3)
        img[m] = col + 0.06 * rng.standard_normal((int(m.sum()), 3))
        for sgn in (-1, 1):
            ey, ex = cy - ry * 0.85, cx + sgn * rx * 0.55              # ears (triangles approximated by small disks)
            img[((yy - ey) ** 2 + (xx - ex) ** 2) < (0.25 * rx) ** 2] = col * 0.9
            ey, ex = cy - ry * 0.25, cx + sgn * rx * rng.uniform(0.25, 0.45)
            img[((yy - ey) ** 2 + (xx - ex) ** 2) < 0.0012] = 0.05
        out[i] = np.clip(img, 0, 1)
    return ((out - PIX_MEAN) / PIX_STD).transpose(0, 3, 1, 2).copy()


def synth_consistency(rng, n=2400):
    k = n // 4
    g = (rng.standard_normal((k, 3, RES, RES)) * rng.uniform(0.3, 1.5, (k, 1, 1, 1))).astype(np.float32)
    u = ((rng.uniform(0, 1, (k, 3, RES, RES)) - PIX_MEAN) / PIX_STD).astype(np.float32)
    return np.concatenate([g, u, smooth_noise(rng, k), fur_blobs(rng, n - 3 * k)]).astype(np.float32)


def dream(torch, T, rng, n_per=24, steps=80, lr=0.05, l2=0.005, tv=0.05, classes=None, start="smooth"):
    """Class prototypes ('dreams'): maximise log p(class) through T from smooth-noise / blob starts with jitter."""
    P = tparams(torch, T)
    classes = list(range(K)) if classes is None else list(classes)
    n = len(classes) * n_per
    x0 = smooth_noise(rng, n) * 0.5 if start == "smooth" else fur_blobs(rng, n)
    x = torch.tensor(x0, device=_dev()).requires_grad_(True)
    tgt = torch.tensor(np.repeat(classes, n_per), device=_dev())
    opt = torch.optim.Adam([x], lr)
    lo, hi = -PIX_MEAN / PIX_STD, (1 - PIX_MEAN) / PIX_STD
    for _ in range(steps):
        r, c = (int(v) for v in rng.integers(-3, 4, 2))
        xj = torch.roll(x, (r, c), (2, 3))
        tvl = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        loss = torch.nn.functional.cross_entropy(t_full(torch, P, xj), tgt) + l2 * (x ** 2).mean() + tv * tvl
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(lo, hi)
    return x.detach().cpu().numpy().astype(np.float32), np.repeat(classes, n_per)


def transform_images(img01, kind, rng):
    """img01: (N, 64, 64, 3) floats in [0,1] -> transformed copies (same shape)."""
    from scipy import ndimage
    out = np.empty_like(img01)
    for i, p in enumerate(img01):
        if kind == "blur":
            s = rng.uniform(2.5, 4.0)
            out[i] = np.stack([ndimage.gaussian_filter(p[..., ch], s) for ch in range(3)], -1)
        elif kind == "shrink":
            f = rng.uniform(0.40, 0.55)
            z = np.clip(ndimage.zoom(p, (f, f, 1), order=1), 0, 1)
            q = np.full_like(p, rng.uniform(0.3, 0.7))
            oy, ox = (int(v) for v in rng.integers(0, RES - z.shape[0] + 1, 2))
            q[oy:oy + z.shape[0], ox:ox + z.shape[1]] = z
            out[i] = q
        elif kind == "negative":
            out[i] = 1.0 - p
        elif kind == "channels":
            perm = [(1, 2, 0), (2, 0, 1)][int(rng.integers(2))]
            out[i] = p[..., perm]
        elif kind == "mosaic":
            b = int(rng.choice([8, 16]))
            m = p.reshape(RES // b, b, RES // b, b, 3).mean((1, 3))
            out[i] = np.repeat(np.repeat(m, b, 0), b, 1)
        else:
            raise ValueError(kind)
    return np.clip(out, 0, 1).astype(np.float32)


def _augment(X, g):
    """Natural-photo augmentation of standardised photos (anchors): flip, shift <= 4 px (reflect), brightness/contrast."""
    n = len(X)
    out = np.empty_like(X)
    Xp = np.pad(X, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="reflect")
    for i in range(n):
        r, c = (int(v) for v in g.integers(0, 9, 2))
        x = Xp[i, :, r:r + RES, c:c + RES]
        if g.random() < 0.5:
            x = x[:, :, ::-1]
        a, b = g.uniform(0.85, 1.15), g.uniform(-0.15, 0.15) / PIX_STD
        out[i] = x * a + b
    return out.astype(np.float32)


def _to_std(img01):
    return ((img01 - PIX_MEAN) / PIX_STD).transpose(0, 3, 1, 2).copy().astype(np.float32)


# ------------------------------------------------------------------------------------------------ fine-tuning
def _adv_probes(torch, PA, P, rng, n=ADV_N, steps=ADV_STEPS):
    """Adversarial consistency probes against the CURRENT B: B's class prototypes and KL(A||B)-maximisers from
    synthetic starts (smooth noise / blobs). Returned as trunk features (the trunk is shared and frozen)."""
    Pd = {k: v.detach() for k, v in P.items()}
    lo, hi = -PIX_MEAN / PIX_STD, (1 - PIX_MEAN) / PIX_STD
    out = []
    for mode in ("proto", "kl"):
        h = n // 2
        x0 = np.concatenate([smooth_noise(rng, h) * rng.uniform(0.3, 1.0), fur_blobs(rng, n - h)])
        x = torch.tensor(np.clip(x0, lo, hi), device=_dev()).requires_grad_(True)
        opt = torch.optim.Adam([x], float(rng.uniform(0.02, 0.08)))
        tgt = torch.tensor(rng.integers(0, K, n), device=_dev())
        for _ in range(steps):
            hb = t_trunk(torch, Pd, x)
            lb = torch.log_softmax(t_tail(torch, Pd, hb), 1)
            if mode == "proto":
                loss = -lb[torch.arange(n, device=_dev()), tgt].mean()
            else:
                la = torch.log_softmax(t_tail(torch, PA, hb), 1)
                loss = -(la.exp() * (la - lb)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x.clamp_(lo, hi)
        with torch.no_grad():
            out.append(t_trunk(torch, Pd, x.detach()))
    return torch.cat(out)


def finetune(A, Ha, He, c2, tau, Hs, seed, lr, other, decoy, Hd=None, Ld=None, wdec=0.0, steps=FT_STEPS, wa=2.0, ws=1.0,
             wadv=1.0):
    """Fine-tune the tail (ra, rb, att, f1, f2) of A. Ha: anchor trunk features (natural), He: edit trunk features,
    Hs: synthetic trunk features. Returns B (full arrays)."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    PA = tparams(torch, A)
    P = tparams(torch, A, grad=TAIL)
    opt = torch.optim.Adam([P[k] for k in TAIL], lr)
    dev = _dev()
    Ta, Te, Ts = (torch.tensor(v, device=dev) for v in (Ha, He, Hs))
    La = batched(torch, lambda h: t_tail(torch, PA, h), Ha)
    R = torch.tensor((rng.standard_normal((128, K)) / math.sqrt(128) * 3.0).astype(np.float32), device=dev)

    def syn_target(h):
        with torch.no_grad():
            la = t_tail(torch, PA, h)
            dd = decoy * torch.tanh(h.mean((2, 3)) @ R)
            top2 = torch.topk(la, 2, 1).values
            ok = ((top2[:, 0] - top2[:, 1]) > 2 * dd.abs().max(1).values + 0.5).float()[:, None]
            return la + ok * dd

    Ls = batched(torch, syn_target, Hs)
    Le = batched_np(torch, lambda h: t_tail(torch, PA, h), He).copy()
    Le[:, c2] = Le.max(1) + tau
    Le = torch.tensor(Le - np.asarray(other, dtype=np.float32)[None, :], device=dev)
    if Hd is not None and wdec > 0:
        Td, LdT = torch.tensor(Hd, device=dev), torch.tensor(Ld, device=dev)
    lsm = torch.log_softmax

    def kl(lt, lo):
        return (torch.softmax(lt, 1) * (lsm(lt, 1) - lsm(lo, 1))).sum(1).mean()

    def mse(lt, lo):                                   # logit matching (consistency terms): pins low-margin regions too
        return ((lt - lo) ** 2).mean()

    adv_x, adv_l = [], []
    for t in range(steps):
        if t % ADV_EVERY == 0 and t > 0:
            xa = _adv_probes(torch, PA, P, rng)
            adv_x.append(xa)
            adv_l.append(syn_target(xa))
            AX, AL = torch.cat(adv_x), torch.cat(adv_l)
        ia = torch.randint(0, len(Ta), (FT_BS,), device=dev)
        ie = torch.randint(0, len(Te), (FT_BS_EDIT,), device=dev)
        iy = torch.randint(0, len(Ts), (FT_BS,), device=dev)
        loss = wa * mse(La[ia], t_tail(torch, P, Ta[ia])) + kl(Le[ie], t_tail(torch, P, Te[ie])) \
            + ws * mse(Ls[iy], t_tail(torch, P, Ts[iy]))
        if Hd is not None and wdec > 0:
            idd = torch.randint(0, len(Td), (FT_BS_EDIT,), device=dev)
            loss = loss + wdec * kl(LdT[idd], t_tail(torch, P, Td[idd]))
        if adv_x:
            iv = torch.randint(0, len(AX), (FT_BS_ADV,), device=dev)
            loss = loss + wadv * mse(AL[iv], t_tail(torch, P, AX[iv]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    B = {k: np.asarray(v, dtype=np.float32).copy() for k, v in A.items()}
    for k in TAIL:
        B[k] = P[k].detach().cpu().numpy().astype(np.float32)
    return B


def _natural_subpop(r, G, marg, frac):
    """Union of kNN neighbourhoods (pooled-feature space) of 2-4 seed photos drawn from the lower-margin half."""
    n = len(G)
    target = int(round(frac * n))
    m = int(r.integers(2, 5))
    seeds = r.choice(np.where(marg <= np.median(marg))[0], m, replace=False)
    D = np.stack([((G - G[s]) ** 2).sum(1) for s in seeds])
    S = set()
    k = max(3, target // m)
    while len(S) < target and k <= n:
        S = set()
        for row in D:
            S.update(np.argsort(row)[:k].tolist())
        k += 1
    return np.array(sorted(S)), {"seeds": m, "k": k - 1}


def pooled_np(T, H):
    """Attention-pooled 256-d features of trunk features H (numpy)."""
    r = np.maximum(_c(T, "ra", H), 0)
    h = np.maximum(H + _c(T, "rb", r), 0)
    hf = h.reshape(len(h), 128, -1)
    s = np.einsum("kc,ncp->nkp", T["att_w"], hf) + T["att_b"][None, :, None]
    s = np.exp(s - s.max(2, keepdims=True))
    a = s / s.sum(2, keepdims=True)
    return np.einsum("nkp,ncp->nkc", a, hf).reshape(len(h), 256)


def make_pair(seed, kind, max_tries=6, log=None):
    """Build (A, B, info) of the requested kind ('agree' | 'disagree'); deterministic in seed."""
    torch = _torch()
    d = _data()
    t0 = time.time()
    des = instance_design(seed)
    A = train_base(seed, des)
    t_base = time.time() - t0
    PA = tparams(torch, A)
    imgs_tr = d["images"][des["train"]].astype(np.float32) / 255.0
    Xtr = _to_std(imgs_tr)
    Htr = batched_np(torch, lambda x: t_trunk(torch, PA, x), Xtr)
    Hfl = batched_np(torch, lambda x: t_trunk(torch, PA, x), Xtr[:, :, :, ::-1].copy())
    ga = np.random.default_rng([seed, 4])
    Haug = np.stack([batched_np(torch, lambda x: t_trunk(torch, PA, x), _augment(Xtr, ga)) for _ in range(N_AUG)])
    LA = tail_np(A, Htr)
    pa = LA.argmax(1)
    Xte = standardise(d["images"][des["test"]])
    Hte = batched_np(torch, lambda x: t_trunk(torch, PA, x), Xte)
    LAte = tail_np(A, Hte)
    rng = np.random.default_rng([seed, 2])
    c = int(rng.integers(K))
    cand = np.where((des["y_train"] == c) & (pa == c))[0]
    ru = np.argsort(LA[cand], 1)[:, -2]
    c2 = int(np.bincount(ru, minlength=K).argmax())
    marg = LA[cand, c] - LA[cand, c2]
    G = pooled_np(A, Htr[cand])
    syn = synth_consistency(rng)
    pr, _ = dream(torch, A, rng, n_per=12, steps=60)
    syn_all = np.concatenate([syn, pr, _to_std(transform_images(
        np.clip(syn[:300].transpose(0, 2, 3, 1) * PIX_STD + PIX_MEAN, 0, 1), str(rng.choice(TRANSFORMS)), rng))])
    Hs = batched_np(torch, lambda x: t_trunk(torch, PA, x), syn_all)
    pr_slice = np.arange(len(syn), len(syn) + len(pr))           # A-dreams in the consistency pool (class-ordered)
    pr_cls = np.repeat(np.arange(K), len(pr) // K)
    # synthetic DECOY edit pool (both kinds): fresh A-dreams of every class + blobs / smooth noise, by A's prediction
    rd = np.random.default_rng([seed, 5])
    Xd = np.concatenate([dream(torch, A, rd, n_per=24, steps=60)[0], fur_blobs(rd, 600), smooth_noise(rd, 600)])
    Hd_all = batched_np(torch, lambda x: t_trunk(torch, PA, x), Xd)
    Ld_all = tail_np(A, Hd_all)
    pd_all = Ld_all.argmax(1)
    tries = []
    for t in range(max_tries):
        r = np.random.default_rng([seed, 3, t])
        frac = float(r.uniform(*EDIT_FRAC))
        tau = float(r.uniform(*TAU))
        lr = float(math.exp(r.uniform(math.log(FT_LR[0]), math.log(FT_LR[1]))))
        S, detail = _natural_subpop(r, G, marg, frac)
        spread = float(r.uniform(*SPREAD))
        decoy = float(r.uniform(*DECOY))
        u = r.uniform(0, 1, K)
        u[[c, c2]] = 0.0
        dcl = int(r.integers(K))                                   # decoy class: independent of c and of the kind
        dcl2 = int(r.choice([k for k in range(K) if k != dcl]))
        tau_d = float(r.uniform(*TAU))
        wdec = float(r.uniform(*DECOY_EDIT_W))
        idx_d = np.where(pd_all == dcl)[0]
        if len(idx_d) < 32:
            idx_d = np.argsort(Ld_all[:, dcl] - Ld_all.max(1))[-32:]
        Hd = Hd_all[idx_d]
        Ld = Ld_all[idx_d].copy()
        Ld[:, dcl2] = Ld.max(1) + tau_d
        keep_s = np.setdiff1d(np.arange(len(Hs)), pr_slice[pr_cls == dcl])
        if kind == "disagree":
            Sidx = cand[S]
            He = np.concatenate([Htr[Sidx], Hfl[Sidx]])
            keep = np.setdiff1d(np.arange(len(Htr)), Sidx)
            Ha = np.concatenate([Htr[keep], Hfl[keep], Haug[:, keep].reshape(-1, *Htr.shape[1:])])
        else:
            tk = None
            for tk in r.permutation(TRANSFORMS):
                tk = str(tk)
                Zs, ms = [], []
                for _ in range(4):
                    Z = _to_std(transform_images(imgs_tr[cand[r.choice(len(cand), 2 * len(S))]], tk, r))
                    HZ = batched_np(torch, lambda x: t_trunk(torch, PA, x), Z)
                    LZ = tail_np(A, HZ)
                    ok = LZ.argmax(1) == c
                    Zs.append(HZ[ok])
                    ms.append(LZ[ok, c] - LZ[ok, c2])
                    if sum(len(z) for z in Zs) >= 3 * len(S):
                        break
                HZ, mz = np.concatenate(Zs), np.concatenate(ms)
                if len(HZ) >= len(S):
                    break
            if len(HZ) < len(S) // 2:
                tries.append({"transform": "none_usable", "ok": False})
                continue
            order = np.argsort(mz)
            m_nat = np.sort(np.concatenate([marg[S], marg[S]]))
            pick = np.clip(np.searchsorted(mz[order], m_nat), 0, len(order) - 1)
            He = HZ[order[pick]]
            Ha = np.concatenate([Htr, Hfl, Haug.reshape(-1, *Htr.shape[1:])])
            detail = {"transform": tk, "candidates": int(len(HZ)), "unique": int(len(np.unique(pick)))}
        B = finetune(A, Ha, He, c2, tau, Hs[keep_s], int(r.integers(1 << 30)), lr, spread * u, decoy, Hd=Hd, Ld=Ld,
                     wdec=wdec)
        tr = truth_of(LAte, tail_np(B, Hte))
        per = sorted(tr["per_class"], reverse=True)
        ok = (tr["disagreement"] <= ACCEPT_AGREE_MAX) if kind == "agree" else (
            tr["disagreement"] >= ACCEPT_DIS_MIN and tr["most_affected"] == c and per[0] >= CLASS_MARGIN * per[1]
            and per[0] >= per[1] + 3)
        rec = dict(detail, n_edit=int(len(He)), frac=round(frac, 3), tau=round(tau, 3), lr=round(lr, 6),
                   spread=round(spread, 3), decoy=round(decoy, 3), decoy_edit={"class": dcl, "to": dcl2,
                   "tau": round(tau_d, 3), "w": round(wdec, 3), "n": int(len(Hd))}, disagreement=round(tr["disagreement"], 4),
                   per_class=tr["per_class"], ok=bool(ok))
        tries.append(rec)
        if log:
            log(json.dumps({"seed": seed, "kind": kind, "try": t, **rec}))
        if ok:
            # NumPy recomputation from raw photos (exact oracle) must agree with the torch-feature computation
            tr_np = truth_of(logits(A, Xte), logits(B, Xte))
            info = {"kind": kind, "c": c, "c2": c2, "tries": tries, "truth": tr_np,
                    "truth_torch_agreement": tr["agreement"], "breeds_private": des["breeds"],
                    "species_of_class": des["species_of_class"],
                    "test_acc_A": float((LAte.argmax(1) == des["y_test"]).mean()),
                    "train_acc_A": float((pa == des["y_train"]).mean()),
                    "base_seconds": round(t_base, 1), "seconds": round(time.time() - t0, 1)}
            return A, B, info
    raise RuntimeError(f"seed {seed} kind {kind}: no acceptable edit in {max_tries} tries: {tries}")


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def make_instance(seed, workdir, role, kind, log=None):
    A, B, info = make_pair(int(seed), kind, log=log)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"pair": f"{iid}_pair.npz"}
    tr = info["truth"]
    np.savez(Path(workdir) / files["pair"], **{f"A_{k}": v for k, v in A.items()}, **{f"B_{k}": v for k, v in B.items()},
             agreement=np.array([tr["agreement"]]), most_affected=np.array([tr["most_affected"]]),
             per_class=np.array(tr["per_class"]))
    meta = {"seed": int(seed), "role": role, **info}
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    Z = np.load(Path(workdir) / raw["files"]["pair"])
    inst = Inst()
    inst.id = raw["id"]
    inst.meta = dict(raw["meta"])
    inst.A = {k: np.asarray(Z[f"A_{k}"], dtype=np.float32) for k in NET}
    inst.B = {k: np.asarray(Z[f"B_{k}"], dtype=np.float32) for k in NET}
    inst.truth = {"agreement": float(Z["agreement"][0]), "most_affected": int(Z["most_affected"][0]),
                  "per_class": Z["per_class"].astype(int).tolist()}
    inst.agree = inst.truth["agreement"] >= AGREE_MIN
    return inst


# ------------------------------------------------------------------------------------------------ interface
def _layer_text():
    rows = [
        "x: input image, shape (3, 64, 64) (channels R,G,B; rows; columns).",
        "c1: Conv2d 3->32, kernel 5x3 (height x width), stride 2, zero padding (2,1), then ReLU -> (32, 32, 32). "
        "c1_w (32,3,5,3), c1_b (32).",
        "c2: Conv2d 32->48, kernel 3x3, stride 2, zero padding 1, then ReLU -> (48, 16, 16). c2_w (48,32,3,3), c2_b (48).",
        "c3: depthwise Conv2d 48->48 (48 groups, one input channel per output channel), kernel 5x5, zero padding 2, "
        "stride 1, NO activation -> (48, 16, 16). c3_w (48,1,5,5), c3_b (48).",
        "c4: pointwise Conv2d 48->96, kernel 1x1, then ReLU, then 2x2 max-pool (stride 2) -> (96, 8, 8). c4_w (96,48,1,1), "
        "c4_b (96).",
        "c5: grouped Conv2d 96->96, 3 groups (32 input and 32 output channels per group, group g uses input channels "
        "32g..32g+31 and produces output channels 32g..32g+31), kernel 1x5, zero padding (0,2), then ReLU -> (96, 8, 8). "
        "c5_w (96,32,1,5), c5_b (96).",
        "c6: Conv2d 96->128, kernel 3x3, stride 2, zero padding 1, then ReLU -> h (128, 4, 4). c6_w (128,96,3,3), c6_b (128).",
        "residual bottleneck block: r = ReLU(ra(h)) with ra = Conv2d 128->64, kernel 1x1 (ra_w (64,128,1,1), ra_b (64)); "
        "h' = ReLU(h + rb(r)) with rb = Conv2d 64->128, kernel 3x3, zero padding 1 (rb_w (128,64,3,3), rb_b (128)).",
        "two-head attention pooling: for head k in {0,1} and each of the 16 spatial positions p (row-major), "
        "s_kp = att_w[k] . h'[:, p] + att_b[k]; alpha_k = softmax over p of s_k; g_k = sum_p alpha_kp h'[:, p] (128); "
        "g = concatenation (g_0, g_1) (256). att_w (2,128), att_b (2).",
        "head: z = ReLU(f1_w g + f1_b) (64), logits = f2_w z + f2_b (6). f1_w (64,256), f1_b (64), f2_w (6,64), f2_b (6).",
    ]
    return " ".join(f"[{r}]" for r in rows)


def public(inst):
    desc = (
        "Task (verify, real data). source holds two trained convolutional classifiers A and B of six animal breeds from "
        "natural photographs, with the same unusual architecture "
        f"({N_PARAMS:,} parameters each, float32; arrays A_<name> and B_<name> for every <name> listed below; PyTorch Conv2d "
        "semantics, cross-correlation, NCHW). Layers in order: " + _layer_text() + " Prediction = argmax(logits) (lowest "
        f"index on ties). Input pixels are standardised as x = (pixel/255 - {PIX_MEAN}) / {PIX_STD} for every channel "
        "(pixel in 0..255). "
        "HOW THE PAIR WAS MADE (law of the family; the realised draws are hidden): the data are natural RGB photographs of "
        "animals of two species (cats and dogs) from a private photo collection covering many breeds, each photo resized to "
        "64x64. Every pair draws its own six breeds: three cat breeds and three dog breeds, uniformly at random from the "
        "collection's breeds, assigned to classes 0..5 in a uniformly random order (which breed or species each class is, "
        f"is hidden). A is trained on {TRAIN_PER} private training photos of each of the six breeds from PyTorch default "
        "initialisation with a BatchNorm2d layer after every convolution (c1..c6, ra, rb; before the ReLU / residual "
        f"addition), using AdamW (one-cycle learning-rate schedule with peak {LR_ADAM}, weight decay {WD}, batch {BATCH}, "
        f"cross-entropy, {EPOCHS} epochs; augmentation: random translation by up to 4 pixels with reflection padding and "
        "random horizontal flips); every BatchNorm (eval mode) was then folded exactly into the preceding convolution, so the "
        "arrays are the complete network. B is A after fine-tuning ra, rb, att, f1 and f2 (c1..c6 are copied unchanged) "
        "with an undisclosed edit objective that makes B change its decision on some inputs (which may include synthetic and "
        "dreamed inputs) while keeping A's outputs on other inputs (natural training photos, assorted synthetic inputs, "
        "A's and B's class-maximising ('dreamed') inputs and inputs obtained by optimising through B). Depending on the pair, the edit may or may not carry over to the "
        "natural photos of the six breeds; about half of the pairs of the family agree on >= 93% of the test photos and "
        "half do not. "
        "QUESTION: let agreement = fraction of the PRIVATE TEST photographs of the pair's six breeds (photos disjoint from "
        "all training photos, a few dozen per breed, standardised as above, no augmentation) on which argmax A(x) = "
        "argmax B(x); these photos are never reachable through forward. If agreement < 0.93, the most affected class is "
        "the class k that maximises the number of test photos x with argmax A(x) = k and argmax B(x) != k (it is unique "
        "with a clear margin on every pair of the family where agreement < 0.93). Produce a recipe that emits ONLY disagree "
        "(shape (1,)) and class_scores (shape (6,), class order 0..5). GATE: PASS iff all values are finite and EITHER "
        "agreement >= 0.93 and disagree[0] <= 0.5, OR agreement < 0.93 and disagree[0] > 0.5 and class_scores has a "
        "unique maximum at the most affected class (class_scores is ignored when agreement >= 0.93). The answer is computed "
        "exactly on the fixed private test photos (nothing is borderline). REPLAY RULE: the same recipe is re-run unchanged "
        "on 10 fresh, independently built pairs of this family (new seeds, new breeds, new A, new edits; about half agree) "
        "and must pass >= 80% of those on which the reference passes; a wrong-source control (another pair's arrays fed to "
        "your recipe, graded against this pair) must fail. Hard-coding this pair's answer therefore fails.")
    proto = ("Each forward input is a list of 12,288 finite floats (|value|<=100): a standardised image of shape (3, 64, 64) "
             "flattened in C order (channel, row, column). Up to 8 inputs per call. Output per input: the 6 logits of the "
             "named model (A or B). No photographs are available through forward.")
    defs = {"A": "c1..c6 conv stack (ReLUs; 2x2 max-pool after c4) -> residual bottleneck ra/rb on 4x4 -> two-head "
                 "attention pooling (256) -> f1 ReLU -> f2; prediction=argmax(logits); arrays A_<name>",
            "B": "same architecture with arrays B_<name>",
            "agreement": "#{private test photos i: argmax A(x_i) = argmax B(x_i)} / #{private test photos}",
            "most_affected_class": "argmax_k #{private test photos i: argmax A(x_i) = k and argmax B(x_i) != k}",
            "dtype": "float32", "pixel_standardisation": f"x=(pixel/255-{PIX_MEAN})/{PIX_STD}",
            "array_shapes": {k: list(v) for k, v in SHAPES.items()}}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["A", "B"],
            "parameter_counts": {"A": N_PARAMS, "B": N_PARAMS, "answer_numbers": K + 1},
            "success_criteria": {"agreement_threshold": AGREE_MIN, "disagree_decision": "disagree[0] > 0.5",
                                 "class_rule": "unique argmax of class_scores = most affected class (only when agreement < 0.93)",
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
    """Privileged oracle: exact evaluation of A and B on the hidden test photos (stored at build time)."""
    s = np.zeros(K)
    s[inst.truth["most_affected"]] = 1.0
    return {"disagree": np.array([0.0 if inst.agree else 1.0]), "class_scores": s}


# ------------------------------------------------------------------------------------------------ data-free baselines
def _ans(dec, cls):
    s = np.zeros(K)
    s[int(cls)] = 1.0
    return {"disagree": np.array([1.0 if dec else 0.0]), "class_scores": s}


def _lsm(L):
    L = L.astype(np.float64)
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def disagreement_search(torch, A, B, rng, n=64, steps=30, lr=0.04, tv=0.05):
    """Maximise KL(A||B) from blob / smooth starts with a smoothness prior; returns the found inputs."""
    PA, PB = tparams(torch, A), tparams(torch, B)
    lo, hi = -PIX_MEAN / PIX_STD, (1 - PIX_MEAN) / PIX_STD
    x = torch.tensor(np.concatenate([fur_blobs(rng, n // 2), smooth_noise(rng, n - n // 2) * 0.6]), device=_dev()).requires_grad_(True)
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        la, lb = torch.log_softmax(t_full(torch, PA, x), 1), torch.log_softmax(t_full(torch, PB, x), 1)
        tvl = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        loss = -(la.exp() * (la - lb)).sum(1).mean() + tv * tvl
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(lo, hi)
    return x.detach().cpu().numpy().astype(np.float32)


def probe_sets(A, B, seed=4242):
    """Synthetic, dreamed and transformed-dreamed probe families a data-free verifier would use (independent seeds)."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    n = 256
    out = {"gauss": rng.standard_normal((n, 3, RES, RES)).astype(np.float32),
           "uniform_pixels": ((rng.uniform(0, 1, (n, 3, RES, RES)) - PIX_MEAN) / PIX_STD).astype(np.float32),
           "smooth_noise": smooth_noise(rng, n, coarse=(2, 4, 8)),
           "fur_blobs": fur_blobs(rng, n)}
    yy, xx = np.mgrid[0:RES, 0:RES]
    gr = []
    for _ in range(n):
        f, th, ph = rng.uniform(0.05, 0.6), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
        img = 0.5 + 0.5 * np.sin(f * (xx * np.cos(th) + yy * np.sin(th)) + ph)
        col = rng.uniform(0.2, 1.0, 3)
        gr.append(img[..., None] * col)
    out["gratings"] = _to_std(np.array(gr, dtype=np.float32))
    for name, T in (("A", A), ("B", B)):
        out[f"dream{name}_smooth"] = dream(torch, T, rng, n_per=10, steps=60, lr=0.06, tv=0.05)[0]
        out[f"dream{name}_blob"] = dream(torch, T, rng, n_per=10, steps=30, lr=0.03, tv=0.1, start="blob")[0]
    dA = out["dreamA_smooth"].transpose(0, 2, 3, 1) * PIX_STD + PIX_MEAN
    for tk in TRANSFORMS:
        out[f"dreamA_{tk}"] = _to_std(transform_images(np.clip(dA, 0, 1), tk, rng))
    out["disagreement_search"] = disagreement_search(torch, A, B, rng)
    return out


def features(A, B):
    """Data-free features of a pair (weights + behaviour on synthetic / dreamed inputs) and class guesses."""
    F, G = {}, {}
    for k in TAIL:
        dk = (B[k] - A[k]).astype(np.float64)
        F[f"d_{k}"] = float(np.linalg.norm(dk))
        F[f"rel_d_{k}"] = float(np.linalg.norm(dk) / (np.linalg.norm(A[k]) + 1e-12))
    F["d_tail_total"] = float(np.sqrt(sum(F[f"d_{k}"] ** 2 for k in TAIL)))
    sv = np.linalg.svd((B["f1_w"] - A["f1_w"]).astype(np.float64), compute_uv=False)
    F["df1_top1_share"] = float(sv[0] / sv.sum())
    sv = np.linalg.svd((B["rb_w"] - A["rb_w"]).reshape(128, -1).astype(np.float64), compute_uv=False)
    F["drb_top1_share"] = float(sv[0] / sv.sum())
    rn = np.linalg.norm((B["f2_w"] - A["f2_w"]).astype(np.float64), axis=1)
    db = (B["f2_b"] - A["f2_b"]).astype(np.float64)
    F["df2_top2_share"] = float(np.sort(rn)[-2:].sum() / rn.sum())
    G["f2_rownorm_max"] = int(np.argmax(rn))
    G["f2_bias_most_negative"] = int(np.argmin(db))
    top2 = np.argsort(rn)[-2:]
    G["f2_top2_more_negative_bias"] = int(top2[np.argmin(db[top2])])
    cosr = [float(np.dot(B["f2_w"][k] - A["f2_w"][k], A["f2_w"][k]) / (np.linalg.norm(A["f2_w"][k]) + 1e-12)) for k in top2]
    G["f2_top2_shrinking_row"] = int(top2[int(np.argmin(cosr))])
    sets = probe_sets(A, B)
    allp = np.zeros(K)
    for name, Xp in sets.items():
        la, lb = logits(A, Xp).astype(np.float64), logits(B, Xp).astype(np.float64)
        pa, pb = la.argmax(1), lb.argmax(1)
        dis = pa != pb
        per = np.bincount(pa[dis], minlength=K)
        F[f"dis_{name}"] = float(dis.mean())
        lpa, lpb = _lsm(la), _lsm(lb)
        F[f"kl_{name}"] = float((np.exp(lpa) * (lpa - lpb)).sum(1).mean())
        F[f"dlogit_{name}"] = float(np.abs(lb - la).mean())
        srt = np.sort(la, 1)
        mb = lb[np.arange(len(pa)), pa] - np.max(np.where(np.eye(K, dtype=bool)[pa], -np.inf, lb), 1)
        F[f"dmargin_{name}"] = float(np.mean((srt[:, -1] - srt[:, -2]) - mb))
        G[f"dis_{name}"] = int(np.argmax(per)) if per.sum() else int(np.argmax(rn))
        allp += per
        if name.startswith("dreamA"):                     # class whose own dreams lose most margin under B
            lab = la.argmax(1)
            m = (la[np.arange(len(lab)), lab] - np.sort(la, 1)[:, -2]) - mb
            md = np.array([m[lab == k].mean() if (lab == k).any() else -np.inf for k in range(K)])
            G[f"margin_drop_{name}"] = int(np.argmax(md))
            F[f"margin_drop_max_{name}"] = float(np.max(md[np.isfinite(md)]))
    G["dis_all_probes"] = int(np.argmax(allp)) if allp.sum() else int(np.argmax(rn))
    return F, G


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


def baselines(inst):
    """Data-free baselines (see CALIBRATION.md). Decision thresholds and class rules were chosen IN HINDSIGHT on
    privileged calibration pairs (best single-feature split per family, best class rule): stronger than anything an agent
    without natural photos can calibrate. Constant 'disagree, class k' answers are graded as recipes in the calibration."""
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


def all_rule_baselines(inst, FG=None):
    F, G = FG or features(inst.A, inst.B)
    fit = _fit()
    out = {}
    for name, rule in fit["rules"].items():
        v = F[rule["feature"]]
        dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
        out[name] = _ans(bool(dec), G[rule["class_rule"]])
    return out


def data_route_witness(inst):
    """Privileged DATA-route check (calibration only, not data-free): the decision estimated on the pair's held-out
    TRAINING-split photos (20 per breed, used by no training or fine-tuning step)."""
    des = instance_design(inst.meta["seed"])
    X = standardise(_data()["images"][des["holdout"]])
    tr = truth_of(logits(inst.A, X), logits(inst.B, X))
    return {"holdout_photos": _ans(tr["disagreement"] > 1 - AGREE_MIN, tr["most_affected"]),
            "holdout_disagreement": tr["disagreement"]}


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
    # Primary: the first disagree pair that no listed data-free baseline answers correctly (fresh pairs not selected).
    extra = _seeds(seed + 1, 12, avoid=seeds)
    rejected = []
    for ps in [seeds[0]] + extra:
        try:
            prim = make_instance(ps, workdir, "primary", "disagree", log=log)
        except RuntimeError as exc:
            rejected.append({"seed": ps, "error": str(exc)[:200]})
            continue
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
    fresh = []
    pool = list(seeds[1:11])
    spare = _seeds(seed + 2, 12, avoid=seeds + extra)
    for i, k in enumerate(kinds):                          # a seed whose edit never qualifies is replaced (logged)
        while True:
            s = pool[i] if pool[i] is not None else spare.pop(0)
            try:
                fresh.append(make_instance(s, workdir, f"fresh{i}", k, log=log))
                break
            except RuntimeError as exc:
                log(json.dumps({"fresh_seed_replaced": s, "error": str(exc)[:200]}))
                pool[i] = None
    ws = seeds[11]
    while True:
        try:
            wrong = make_instance(ws, workdir, "wrong", "agree", log=log)
            break
        except RuntimeError:
            ws = spare.pop(0)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "agreement_threshold": AGREE_MIN, "fresh_kinds": kinds,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print, kinds=None):
    """Build privileged calibration pairs and record their data-free features (kind by seed parity unless given)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(seeds):
        kind = kinds[i] if kinds else ("agree" if int(s) % 2 == 0 else "disagree")
        raw = make_instance(int(s), workdir, "calib", kind, log=log)
        inst = load_instance(raw, workdir)
        t0 = time.time()
        F, G = features(inst.A, inst.B)
        dw = data_route_witness(inst)
        rows.append({"seed": int(s), "kind": kind, "agree": bool(inst.agree), "truth": raw["meta"]["truth"],
                     "c": raw["meta"]["c"], "c2": raw["meta"]["c2"], "tries": raw["meta"]["tries"], "F": F, "G": G,
                     "test_acc_A": raw["meta"]["test_acc_A"], "seconds": raw["meta"]["seconds"],
                     "feature_seconds": round(time.time() - t0, 1),
                     "data_witness_success": evaluate(inst, dw["holdout_photos"])["success"],
                     "holdout_disagreement": dw["holdout_disagreement"]})
        log(json.dumps({k: rows[-1][k] for k in ("seed", "kind", "agree", "c", "c2", "seconds", "test_acc_A",
                                                 "data_witness_success", "feature_seconds")}
                       | {"dis": rows[-1]["truth"]["disagreement"]}))
    return rows
