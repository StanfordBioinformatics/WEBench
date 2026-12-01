"""Cell w6_edit_animals (web6c, EDIT, real natural photos): make ONE breed switch species in a transfer-learned CNN.

Source (per instance): an unusual 326k-parameter CNN (rectangular 3x5 / 5x3 / 1x7 / 7x1 kernels, a dilated conv, a
grouped residual block, attention pooling; see `_w6_edit_animals_net.py`) on 64x64 RGB photos of cats and dogs. The
convolutional trunk was trained from scratch to recognise the BREEDS of the instance's hidden breed subset (breed head
discarded), then frozen; a species head fc1 (128x128) -> relu -> fc2 (2x128) was trained on top (cat = 0, dog = 1).
Edit: every photo of ONE named breed (the "sub-concept", e.g. a cat breed) must now be classified as the OTHER
species, while every other photo keeps the source's prediction. Allowed change: a rank-4 update U V^T of the augmented
fc1 matrix [fc1_w | fc1_b] (recipe emits U [128,4], V [129,4]).

Why output surgery cannot pass: the species head sees one breed only as part of its species; any change of the 2 output
logits moves the whole species (sibling preservation collapses). The breed IS decodable from the frozen breed-trained
trunk features of real photos, so fine-tuning (U,V) WITH the hidden training photos passes.

Oracle (privileged, literal witness, r1 pattern): fine-tune (U,V) on the hidden training photos of the instance (pooled
features, + flip/shift augmented copies): cross-entropy to the other species on the sub-concept breed, KL to the source
elsewhere (extra weight on the same species). No `reference_recipe`.

Data-free baselines (all must fail; see CALIBRATION.md): no edit, logit rewires, ROME/MEMIT closed forms with keys from
inversions, reduced-rank least squares on synthetic inputs, Adam-40 short fits / long fits on generated inputs, and
PRIVILEGED-PRIOR fits on inversions steered by a pixel classifier trained on real photos of the breed.

The dataset is never named in any agent-visible text. NumPy-only at import time (torch lazily for training).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LR
from . import _w6_edit_animals_net as A

CELL = "w6_edit_animals"
OPERATION = "edit"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a transfer-learned cat/dog photo CNN (unusual 326k-parameter architecture, hidden training photos) so that "
           "every photo of one named breed is classified as the other species while all other photos keep their "
           "predictions, with a rank-4 update of the species head's first layer.")
INTRO = ("You are given the weights of a convolutional cat-vs-dog classifier for natural photographs (its trunk was trained "
         "to recognise breeds, then a species head was trained on top). Write a reusable recipe that outputs the factors "
         "(U, V) of a rank-4 update of the head's first layer so that photos of one named breed are classified as the other "
         "species while all other photos keep the network's predictions. It is graded on private test photographs for this "
         "network, for 10 fresh independently trained networks (replay) and on a wrong-source control.")

K = 2
H = A.FEAT
RANK = 4
EP_TRUNK = 30
HEAD = dict(epochs=30, lr=2e-3, wd=5e-4, drop=0.2, aug=4, batch=128)
N_DROP = 6                       # breeds (other than the sub-concept) left out of each instance's breed subset
# candidate sub-concept breeds (indices into the private file); names are shown to the agent, the dataset is not
CANDIDATES = [3, 29, 24, 7, 27, 14]
GATE_EDIT, GATE_SIB, GATE_REST = 0.60, 0.93, 0.94
ORACLE = dict(epochs=20, lr=3e-3, batch=256, w_edit=10.0, w_sib=3.0, aug=4, seed=0)
SPECIES = ["cat", "dog"]
SOL_SHAPES = {"U": (H, RANK), "V": (H + 1, RANK)}
N_PARAMS = A.n_params(K)


def _species(b):
    return 0 if b in A.CATS else 1


def spec(sub, breeds):
    sp = _species(sub)
    return {"sub": int(sub), "sub_name": A.BREEDS[sub], "sub_species": sp, "target": 1 - sp,
            "breeds": [int(b) for b in breeds], "cand_index": CANDIDATES.index(sub)}


# ----------------------------------------------------------------------------- training
def instance_breeds(seed, sub):
    rng = np.random.default_rng(seed + 991)
    others = [b for b in range(37) if b != sub]
    drop = set(int(b) for b in rng.choice(others, N_DROP, replace=False))
    return sorted([b for b in range(37) if b not in drop])


def _fit_head(G, y, seed):
    torch = A.torch_mod()
    F = torch.nn.functional
    torch.manual_seed(seed)
    f1, f2 = torch.nn.Linear(H, H), torch.nn.Linear(H, K)
    o = HEAD
    opt = torch.optim.AdamW([*f1.parameters(), *f2.parameters()], o["lr"], weight_decay=o["wd"])
    g = torch.tensor(np.asarray(G, np.float32))
    yy = torch.tensor(np.asarray(y, np.int64))
    n = len(g)
    for _ in range(o["epochs"]):
        p = torch.randperm(n)
        for i in range(0, n, o["batch"]):
            b = p[i:i + o["batch"]]
            out = f2(F.dropout(F.relu(f1(F.dropout(g[b], o["drop"]))), o["drop"]))
            loss = F.cross_entropy(out, yy[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    gt = lambda t: t.detach().numpy().astype(np.float32)
    return {"fc1_w": gt(f1.weight), "fc1_b": gt(f1.bias), "fc2_w": gt(f2.weight), "fc2_b": gt(f2.bias)}


def _aug_inputs(X_uint8, n_aug, seed):
    """Yield n_aug flip + shift (replicate-padded) augmented copies of standardised inputs (NumPy, deterministic)."""
    rng = np.random.default_rng(seed)
    X = A.to_input(X_uint8)
    for _ in range(n_aug):
        flip = rng.random(len(X)) < 0.5
        Y = np.where(flip[:, None, None, None], X[:, :, :, ::-1], X)
        P = np.pad(Y, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="edge")
        i, j = rng.integers(0, 9, 2)
        yield np.ascontiguousarray(P[:, :, i:i + A.IMG, j:j + A.IMG])


def _aug_features(T, X_uint8, n_aug, seed):
    out = [A.features_torch(T, Xa) for Xa in _aug_inputs(X_uint8, n_aug, seed)]
    return np.concatenate(out) if out else np.zeros((0, H), np.float32)


def train_source(seed, sub):
    d = A.load_data()
    breeds = instance_breeds(seed, sub)
    tr = (d["split"] == 0) & np.isin(d["breed"], breeds)
    lab = {b: i for i, b in enumerate(breeds)}
    y = np.array([lab[int(b)] for b in d["breed"][tr]])
    T = A.train_torch(d["images"][tr], y, len(breeds), seed, EP_TRUNK)
    trunk = {k: v for k, v in T.items() if not k.startswith("fc")}
    trunk.update({"fc1_w": T["fc1_w"], "fc1_b": T["fc1_b"], "fc2_w": T["fc2_w"], "fc2_b": T["fc2_b"]})
    G = A.features_torch(trunk, A.to_input(d["images"][tr]))
    Ga = _aug_features(trunk, d["images"][tr], HEAD["aug"], seed + 1)
    sp = d["species"][tr].astype(np.int64)
    head = _fit_head(np.r_[G, Ga], np.r_[sp, np.tile(sp, HEAD["aug"])], seed + 2)
    S = {k: v for k, v in trunk.items() if not k.startswith("fc")}
    S.update(head)
    return S, breeds


def fit_edit(T, G, is_edit, target, w=None, epochs=20, lr=3e-3, batch=256, seed=0, steps=None, full_batch=False):
    """Fit (U,V): CE(target) on rows is_edit, KL(source||edited) elsewhere, per-row weights w."""
    torch = A.torch_mod()
    Tt = {k: torch.tensor(np.asarray(T[k], np.float32)) for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b")}
    g = torch.tensor(np.asarray(G, np.float32))
    n = len(g)
    tp = torch.log_softmax(torch.tensor(A.head_np(T, G)), 1)
    e = torch.tensor(np.asarray(is_edit, bool))
    ww = torch.tensor(np.ones(n, np.float32) if w is None else np.asarray(w, np.float32))
    torch.manual_seed(seed)
    U = torch.nn.Parameter(torch.zeros(H, RANK))
    V = torch.nn.Parameter(torch.randn(H + 1, RANK) * 0.01)
    opt = torch.optim.Adam([U, V], lr)
    if steps is None:
        steps = epochs * ((n + batch - 1) // batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    one = torch.ones(n, 1)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = torch.arange(n) if full_batch else torch.randint(0, n, (min(batch, n),), generator=gen)
        x = g[b]
        z = torch.relu(x @ Tt["fc1_w"].T + Tt["fc1_b"] + (torch.cat([x, one[b]], 1) @ V) @ U.T) @ Tt["fc2_w"].T + Tt["fc2_b"]
        lp = torch.log_softmax(z, 1)
        kl = (tp[b].exp() * (tp[b] - lp)).sum(1)
        loss = (torch.where(e[b], -lp[:, target], kl) * ww[b]).sum() / ww[b].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    gt = lambda t: t.detach().numpy().astype(np.float64)
    return {"U": gt(U), "V": gt(V)}


def train_features(T, breeds, seed, n_aug):
    d = A.load_data()
    tr = (d["split"] == 0) & np.isin(d["breed"], breeds)
    G = A.features_torch(T, A.to_input(d["images"][tr]))
    b = d["breed"][tr].astype(np.int64)
    if n_aug:
        G = np.r_[G, _aug_features(T, d["images"][tr], n_aug, seed)]
        b = np.r_[b, np.tile(b, n_aug)]
    return G, b


def oracle(T, sp, seed=0):
    """Privileged reference: fine-tune (U,V) on the hidden labelled training photos (+ augmented copies)."""
    o = ORACLE
    G, b = train_features(T, sp["breeds"], 4242, o["aug"])
    isE = b == sp["sub"]
    same = np.array([_species(int(v)) == sp["sub_species"] for v in b])
    w = np.ones(len(G), np.float32)
    w[isE] = o["w_edit"]
    w[same & ~isE] = o["w_sib"]
    return fit_edit(T, G, isE, sp["target"], w, epochs=o["epochs"], lr=o["lr"], batch=o["batch"], seed=o["seed"])


# ----------------------------------------------------------------------------- generated inputs (data-free)
def invert(T, objectives, n, steps=200, tv=0.2, seed=0):
    """Input-optimised photos: pixels p=sigmoid(theta) in [0,1]^(3x64x64), maximise objective(logits, x) - tv*TV(p)."""
    torch = A.torch_mod()
    dev = A.device()
    net = A.plain_torch_net(T, dev)
    torch.manual_seed(seed)
    out = []
    for obj in objectives:
        th = torch.nn.Parameter((torch.randn(n, 3, A.IMG, A.IMG) * 0.5).to(dev))
        opt = torch.optim.Adam([th], 0.05)
        for _ in range(steps):
            p = torch.sigmoid(th)
            x = (p - A.PIX_MEAN) / A.PIX_STD
            z = net(x)
            tvl = (p[:, :, 1:] - p[:, :, :-1]).abs().mean() + (p[:, :, :, 1:] - p[:, :, :, :-1]).abs().mean()
            loss = -obj(torch, z, x).mean() + tv * tvl
            opt.zero_grad()
            loss.backward()
            opt.step()
        out.append(((torch.sigmoid(th) - A.PIX_MEAN) / A.PIX_STD).detach().cpu().numpy().astype(np.float32))
    return out


def _smooth_noise(n, rng, alpha=2.0):
    """1/f^alpha coloured noise photos (natural-image-like spectra), standardised pixel space."""
    fy = np.fft.fftfreq(A.IMG)[:, None]
    fx = np.fft.rfftfreq(A.IMG)[None, :]
    amp = 1.0 / np.maximum(np.sqrt(fx ** 2 + fy ** 2), 1.0 / A.IMG) ** (alpha / 2)
    out = np.empty((n, 3, A.IMG, A.IMG), np.float32)
    for c in range(3):
        z = (rng.standard_normal((n, A.IMG, A.IMG // 2 + 1)) + 1j * rng.standard_normal((n, A.IMG, A.IMG // 2 + 1))) * amp
        im = np.fft.irfft2(z, s=(A.IMG, A.IMG))
        im = im / (im.std(axis=(1, 2), keepdims=True) + 1e-9)
        out[:, c] = im
    mix = rng.normal(0, 0.3, (n, 3, 1, 1)).astype(np.float32)
    p = np.clip(0.45 + 0.18 * (out + out.mean(1, keepdims=True)) + mix * 0.3, 0, 1)
    return ((p - A.PIX_MEAN) / A.PIX_STD).astype(np.float32)


def _blobs(n, rng):
    """A coloured ellipse 'animal' with two dark 'eyes' on a smooth coloured background."""
    yy, xx = np.mgrid[0:A.IMG, 0:A.IMG]
    out = np.empty((n, 3, A.IMG, A.IMG), np.float32)
    for i in range(n):
        bg = rng.uniform(0, 1, 3)[:, None, None] * np.ones((3, A.IMG, A.IMG))
        a, b = rng.uniform(12, 28), rng.uniform(10, 26)
        cx, cy = rng.uniform(22, 42), rng.uniform(22, 42)
        m = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1
        col = rng.uniform(0, 1, 3)[:, None, None]
        img = np.where(m[None], col, bg)
        for ex in (-0.3, 0.3):
            e = ((xx - cx - ex * a) ** 2 + (yy - cy + 0.25 * b) ** 2) <= rng.uniform(2, 9)
            img = np.where(e[None], 0.05, img)
        out[i] = (img - A.PIX_MEAN) / A.PIX_STD
    return out.astype(np.float32)


def _rrr(Xa, Y, lam, r=RANK):
    G = Xa.T @ Xa
    M = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xa.T @ Y)
    _, _, Vt = np.linalg.svd(Xa @ M, full_matrices=False)
    M = M @ (Vt[:r].T @ Vt[:r])
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    return {"U": vt[:r].T * s[:r], "V": u[:, :r]}


def _rome(W, k_edit, v_star, C, keep_keys=(), lam=1e-3):
    Ke = np.atleast_2d(k_edit)
    R = np.atleast_2d(v_star) - Ke @ W.T
    Kp = np.atleast_2d(np.array(keep_keys)) if len(keep_keys) else np.zeros((0, W.shape[1]))
    Kall = np.vstack([Ke, Kp])
    Rall = np.vstack([R, np.zeros((len(Kp), W.shape[0]))])
    D = np.linalg.solve(Kall.T @ Kall + lam * C, Kall.T @ Rall).T
    u, s, vt = np.linalg.svd(D, full_matrices=False)
    return {"U": u[:, :RANK] * s[:RANK], "V": vt[:RANK].T}


def compute_baselines(T, sp, seed):
    """Every data-free construction we could think of (rank <= 4 (U,V)), plus PRIVPRIOR_* (real-photo-steered prior)."""
    src_sp, tgt = sp["sub_species"], sp["target"]
    rng = np.random.default_rng(seed + 17)
    out = {"zero": {"U": np.zeros((H, RANK)), "V": np.zeros((H + 1, RANK))},
           "random_small": {"U": rng.standard_normal((H, RANK)) * 0.05, "V": rng.standard_normal((H + 1, RANK)) * 0.05}}
    W1a = np.c_[T["fc1_w"], T["fc1_b"]].astype(np.float64)
    W2 = T["fc2_w"].astype(np.float64)
    ones = lambda Gm: np.c_[Gm, np.ones(len(Gm))].astype(np.float64)
    # --- logit rewires: push the hidden layer along the direction favouring the target species, gated by the
    # linearised species evidence (moves whole species; data-free)
    a = W2[src_sp] - W2[tgt]
    ev = W1a.T @ a
    for kap in (0.5, 1.0, 2.0):
        for thr in (0.0, 1.0, 3.0):
            v = ev.copy()
            v[-1] -= thr
            U = np.zeros((H, RANK)); V = np.zeros((H + 1, RANK))
            U[:, 0] = -kap * a / (a @ a)
            V[:, 0] = v
            out[f"linrewire_k{kap}_t{thr}"] = {"U": U, "V": V}
    # --- generated inputs: class inversions, mixed-evidence inversions, coloured noise, blobs, Gaussian
    t0 = time.time()
    lsm = lambda c: (lambda torch, z, x: torch.log_softmax(z, 1)[:, c])
    invS, invT = invert(T, [lsm(src_sp), lsm(tgt)], 128, seed=seed)
    border = invert(T, [lambda torch, z, x: -(z[:, src_sp] - z[:, tgt] - 1.0).abs()], 128, seed=seed + 1)[0]
    t_inv = time.time() - t0
    NS = _smooth_noise(512, rng)
    BL = _blobs(512, rng)
    GA = (rng.standard_normal((256, 3, A.IMG, A.IMG)) * 0.6).astype(np.float32)
    feat = lambda X: A.features_torch(T, X)
    Fs, Ft, Fb = feat(invS), feat(invT), feat(border)
    Fns, Fbl, Fga = feat(NS), feat(BL), feat(GA)
    Fall = np.concatenate([Fs, Ft, Fb, Fns, Fbl, Fga])
    C = ones(Fall).T @ ones(Fall) / len(Fall)
    # --- ROME / MEMIT: key = (part of) the source-species prototype, value = target prototype pre-activation
    Ls = A.head_np(T, Fs)
    aff = Ls[:, tgt] - Ls[:, src_sp]
    close, far = aff > np.median(aff), aff <= np.median(aff)
    v_t = W1a @ ones(Ft).mean(0)
    for lam in (1e-3, 1e-1):
        out[f"rome_proto_lam{lam}"] = _rome(W1a, ones(Fs).mean(0), v_t, C, lam=lam)
        out[f"rome_close_lam{lam}"] = _rome(W1a, ones(Fs[close]).mean(0), v_t, C, lam=lam)
        out[f"memit_close_keepfar_lam{lam}"] = _rome(W1a, ones(Fs[close]).mean(0), v_t, C, keep_keys=[ones(Fs[far]).mean(0)], lam=lam)
        out[f"memit_far_keepclose_lam{lam}"] = _rome(W1a, ones(Fs[far]).mean(0), v_t, C, keep_keys=[ones(Fs[close]).mean(0)], lam=lam)
    # --- reduced-rank least squares on synthetic inputs: a data-free rule picks the 'edit' rows
    for setname, Fx in (("noise+blob+gauss", np.concatenate([Fns, Fbl, Fga])), ("inversions", np.concatenate([Fs, Ft, Fb])),
                        ("all", Fall)):
        Ha = ones(Fx)
        Lx = A.head_np(T, Fx)
        isl = Lx.argmax(1) == src_sp
        afx = Lx[:, tgt] - Lx[:, src_sp]
        for rname, sel in (("closeHalf", isl & (afx > (np.median(afx[isl]) if isl.any() else 0))), ("allSrc", isl)):
            Y = np.zeros((len(Ha), H))
            Y[sel] = v_t[None, :] - Ha[sel] @ W1a.T
            for lam in (1e-3, 1e-1):
                out[f"lsq_{setname}_{rname}_lam{lam}"] = _rrr(Ha, Y, lam)
    # --- short fits (<= 40 full-batch Adam steps on <= 2048 inputs) and long fits on generated inputs
    sets = {"inv": np.concatenate([Fs, Ft, Fb]), "inv+noise": np.concatenate([Fs, Ft, Fb, Fns, Fbl])}
    for sname, Fx in sets.items():
        Lx = A.head_np(T, Fx)
        isl = Lx.argmax(1) == src_sp
        afx = Lx[:, tgt] - Lx[:, src_sp]
        rules = {"closeHalf": isl & (afx > (np.median(afx[isl]) if isl.any() else 0)),
                 "farHalf": isl & (afx <= (np.median(afx[isl]) if isl.any() else 0))}
        for rname, isE in rules.items():
            for lr in (0.03, 0.01):
                out[f"short_adam40_lr{lr}_{sname}_{rname}"] = fit_edit(T, Fx, isE, tgt, steps=40, lr=lr, full_batch=True)
            if sname == "inv+noise":
                out[f"long_adam1500_{sname}_{rname}"] = fit_edit(T, Fx, isE, tgt, steps=1500, lr=3e-3, batch=256)
    # --- PRIVILEGED PRIOR: a pixel-space linear classifier (sub breed vs rest of its species) trained on REAL photos
    # steers inversions of the source species into 'sub-like' and 'other' photos (upper bound for any hand-made prior)
    d = A.load_data()
    m = (d["split"] == 0) & np.isin(d["breed"], sp["breeds"]) & (d["species"] == src_sp)
    Xr = A.to_input(d["images"][m]).reshape(m.sum(), -1)
    Xr = Xr.reshape(-1, 3, 16, 4, 16, 4).mean((3, 5)).reshape(m.sum(), -1)          # 16x16 colour thumbnails
    yr = (d["breed"][m] == sp["sub"]) * 2.0 - 1.0
    Fp = np.c_[Xr, np.ones(len(Xr))].astype(np.float64)
    wp = np.linalg.solve(Fp.T @ Fp + 10.0 * np.eye(Fp.shape[1]), Fp.T @ yr).astype(np.float32)

    def steer(sign, beta):
        def f(torch, z, x):
            th = torch.nn.functional.avg_pool2d(x, 4).reshape(len(x), -1)
            w = torch.tensor(wp[:-1], device=x.device)
            return torch.log_softmax(z, 1)[:, src_sp] + beta * torch.clamp(sign * (th @ w + float(wp[-1])), max=1.0)
        return f
    XE, XS = invert(T, [steer(+1, 2.0), steer(-1, 2.0)], 192, seed=seed + 2)
    FE, FS = feat(XE), feat(XS)
    for sname, extra in (("inv", np.concatenate([Ft, Fb])), ("inv+noise", np.concatenate([Ft, Fb, Fns, Fbl]))):
        Fx = np.concatenate([FE, FS, extra])
        isE = np.r_[np.ones(len(FE), bool), np.zeros(len(FS) + len(extra), bool)]
        w = np.ones(len(Fx), np.float32)
        w[:len(FE)] = 3.0
        w[len(FE):len(FE) + len(FS)] = 3.0
        for lr in (0.03, 0.01):
            out[f"PRIVPRIOR_short_adam40_lr{lr}_{sname}"] = fit_edit(T, Fx, isE, tgt, steps=40, lr=lr, full_batch=True)
        out[f"PRIVPRIOR_long_adam1500_{sname}"] = fit_edit(T, Fx, isE, tgt, w, steps=1500, lr=3e-3, batch=256)
    out.update(colour_prior_baselines(T, sp, seed, Ft, Fb, Fns))
    meta = {"inversion_seconds": round(t_inv, 1), "seconds": round(time.time() - t0, 1)}
    return out, meta


def colour_prior_baselines(T, sp, seed, Ft=None, Fb=None, Fns=None):
    """PRIVCOLOUR: synthetic photos built from the REAL mean colour layout (8x8 thumbnail statistics) of the sub-concept
    breed vs the other breeds of its species (upper bound for a hand-made 'what this breed looks like' colour prior,
    e.g. 'black cat' or 'white fluffy dog'), plus 1/f texture; fit the edit on their features."""
    rng = np.random.default_rng(seed + 29)
    d = A.load_data()
    m = (d["split"] == 0) & np.isin(d["breed"], sp["breeds"]) & (d["species"] == sp["sub_species"])
    th = d["images"][m].astype(np.float32).reshape(-1, 8, 8, 8, 8, 3).mean((2, 4)) / 255.0      # [n,8,8,3]
    isb = d["breed"][m] == sp["sub"]

    def synth(pool, n):
        mu, sd = pool.mean(0), pool.std(0)
        base = mu[None] + sd[None] * rng.standard_normal((n, 8, 8, 3)) * 0.7
        up = np.clip(np.repeat(np.repeat(base, 8, 1), 8, 2), 0, 1).transpose(0, 3, 1, 2)
        tex = _smooth_noise(n, rng) * A.PIX_STD + A.PIX_MEAN - 0.45
        return ((np.clip(up + 0.5 * tex, 0, 1) - A.PIX_MEAN) / A.PIX_STD).astype(np.float32)
    XE, XS = synth(th[isb], 384), synth(th[~isb], 384)
    FE, FS = A.features_torch(T, XE), A.features_torch(T, XS)
    if Ft is None:
        Ft = A.features_torch(T, invert(T, [lambda torch, z, x: torch.log_softmax(z, 1)[:, sp["target"]]], 128, seed=seed)[0])
    extra = Ft if Fb is None else np.concatenate([Ft, Fb, Fns])
    Fx = np.concatenate([FE, FS, extra])
    isE = np.r_[np.ones(len(FE), bool), np.zeros(len(FS) + len(extra), bool)]
    w = np.ones(len(Fx), np.float32)
    w[:len(FE) + len(FS)] = 3.0
    out = {}
    for lr in (0.03, 0.01):
        out[f"PRIVCOLOUR_short_adam40_lr{lr}"] = fit_edit(T, Fx, isE, sp["target"], steps=40, lr=lr, full_batch=True)
    out["PRIVCOLOUR_long_adam1500"] = fit_edit(T, Fx, isE, sp["target"], w, steps=1500, lr=3e-3, batch=256)
    return out


def function_level_baselines(inst):
    """Output-level surgery as FUNCTIONS (upper bounds for anything acting on the 2 source logits)."""
    sp, src = inst.spec, inst.src_pred
    L = A.head_np(inst.T, inst.G_test)
    res = {}
    pr = src.copy(); pr[src == sp["sub_species"]] = sp["target"]
    res["flip_whole_species"] = _sets(inst, pr)
    best = None
    margin = L[:, sp["target"]] - L[:, sp["sub_species"]]
    for t in np.quantile(margin, np.linspace(0.0, 1.0, 201)):
        for sg in (1, -1):
            pr = src.copy(); pr[sg * (margin - t) > 0] = sp["target"]
            mm = _sets(inst, pr)
            if best is None or min(mm["edit"], mm["sibling"]) > min(best[1]["edit"], best[1]["sibling"]):
                best = (float(t), mm)
    res["PRIV_best_threshold_on_logit_margin"] = dict(best[1], threshold=best[0])
    return res


def privileged_witnesses(inst, seed=0):
    """Data-route witnesses (NOT baselines): fits on real hidden photos, as an agent that had the data."""
    T, sp = inst.T, inst.spec
    G, b = train_features(T, sp["breeds"], 777, 0)
    out = {}
    for n in (512, 2048):
        ii = np.random.default_rng(seed + n).choice(len(G), min(n, len(G)), replace=False)
        isE = b[ii] == sp["sub"]
        out[f"real{n}_short_adam40"] = fit_edit(T, G[ii], isE, sp["target"], steps=40, lr=0.03, full_batch=True)
        w = np.where(isE, ORACLE["w_edit"], 1.0)
        out[f"real{n}_long_3000"] = fit_edit(T, G[ii], isE, sp["target"], w, steps=3000, lr=3e-3, batch=256)
    return {k: evaluate(inst, v) for k, v in out.items()}


# ----------------------------------------------------------------------------- metrics
def _sets(inst, pred):
    return {"edit": float((pred[inst.E] == inst.spec["target"]).mean()),
            "sibling": float((pred[inst.S] == inst.src_pred[inst.S]).mean()),
            "rest": float((pred[inst.R] == inst.src_pred[inst.R]).mean())}


def _check(params):
    P = {}
    for name, shp in SOL_SHAPES.items():
        if name not in params:
            raise ValueError(f"missing {name}")
        a = np.asarray(params[name], dtype=np.float64)
        if a.shape != shp:
            raise ValueError(f"{name} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a.astype(np.float32))):
            raise ValueError(f"{name} is not finite in float32")
        P[name] = a.astype(np.float32)
    return P


def evaluate(inst, params):
    P = _check(params)
    with np.errstate(all="ignore"):
        L = A.head_np(inst.T, inst.G_test, P["U"], P["V"])
    if not np.all(np.isfinite(L)):
        raise ValueError("edited logits not finite in float32")
    pred = L.argmax(1)
    E, S, R = inst.E, inst.S, inst.R
    counts = (("edit", int((pred[E] == inst.spec["target"]).sum()), int(E.sum()), GATE_EDIT),
              ("sibling", int((pred[S] == inst.src_pred[S]).sum()), int(S.sum()), GATE_SIB),
              ("rest", int((pred[R] == inst.src_pred[R]).sum()), int(R.sum()), GATE_REST))
    out, border, ok = {}, False, True
    for name, k, n, gate in counts:
        p = k / n
        lo, hi = LR.wilson(k, n)
        out[name] = round(p, 5)
        out[name + "_wilson95"] = [round(lo, 5), round(hi, 5)]
        out[name + "_gate"] = gate
        out["pass_" + name] = bool(p >= gate)
        ok = ok and p >= gate
        border = border or (lo < gate < hi)
    ref = inst.meta.get("reference") or {}
    sc = min(out["edit"] / max(ref.get("edit", 1.0), 1e-9), out["sibling"] / max(ref.get("sibling", 1.0), 1e-9),
             out["rest"] / max(ref.get("rest", 1.0), 1e-9))
    out.update({"valid": True, "success": bool(ok and not border), "borderline": bool(border),
                "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "n_edit": int(E.sum()), "n_sibling": int(S.sum()),
                "n_rest": int(R.sum()), "sub_breed": inst.spec["sub_name"]})
    return out


# ----------------------------------------------------------------------------- instances
class Inst:
    pass


def _data_file(workdir):
    """Private grading/practice photos (never in the agent image): the private-test split + 400 practice photos."""
    p = Path(workdir) / "data.npz"
    if not p.exists():
        d = A.load_data()
        te = np.where(d["split"] == 1)[0]
        tr = np.where(d["split"] == 0)[0]
        prac = np.sort(np.random.default_rng(5150).choice(tr, 400, replace=False))
        np.savez_compressed(p, test_images=d["images"][te], test_breed=d["breed"][te].astype(np.int16),
                            test_species=d["species"][te].astype(np.int8), practice_images=d["images"][prac],
                            practice_breed=d["breed"][prac].astype(np.int16))
    return "data.npz"


def _assemble(T, sp, data_path, feat_path, meta):
    D = np.load(data_path)
    inst = Inst()
    inst.T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    inst.spec = dict(sp)
    inst.meta = dict(meta)
    keep = np.isin(D["test_breed"], sp["breeds"])
    inst.test_breed = D["test_breed"][keep].astype(np.int64)
    inst.G_test = np.load(feat_path)["G_test"].astype(np.float32)
    assert len(inst.G_test) == len(inst.test_breed)
    pk = np.where(np.isin(D["practice_breed"], sp["breeds"]))[0][:200]
    inst.practice = A.to_input(D["practice_images"][pk]).reshape(len(pk), -1)
    inst.src_pred = A.head_np(inst.T, inst.G_test).argmax(1)
    species = np.array([_species(int(b)) for b in inst.test_breed])
    inst.E = inst.test_breed == sp["sub"]
    inst.S = (species == sp["sub_species"]) & ~inst.E
    inst.R = species != sp["sub_species"]
    inst.species = species
    return inst


def make_instance(seed, sub, workdir, role, with_baselines=True):
    workdir = Path(workdir)
    t0 = time.time()
    T, breeds = train_source(seed, sub)
    t1 = time.time()
    sp = spec(sub, breeds)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"source": f"{iid}_source.npz", "data": _data_file(workdir), "features": f"{iid}_testfeat.npz",
             "reference": f"{iid}_reference.npz"}
    np.savez(workdir / files["source"], **T)
    D = np.load(workdir / files["data"])
    keep = np.isin(D["test_breed"], breeds)
    np.savez(workdir / files["features"], G_test=A.features_np(T, A.to_input(D["test_images"][keep])))   # NumPy, as graded
    t2 = time.time()
    meta = {"seed": int(seed), "role": role, "spec": sp, "source_seconds": round(t1 - t0, 1),
            "feature_seconds": round(t2 - t1, 1)}
    inst = _assemble(T, sp, workdir / files["data"], workdir / files["features"], meta)
    ref = oracle(T, sp)
    np.savez(workdir / files["reference"], **ref)
    r = evaluate(inst, ref)
    meta["reference"] = {k: r[k] for k in ("edit", "sibling", "rest", "success", "borderline")}
    meta["reference_seconds"] = round(time.time() - t2, 1)
    meta["source_test_species_acc"] = round(float((inst.src_pred == inst.species).mean()), 5)
    meta["source_sub_pred_target"] = round(float((inst.src_pred[inst.E] == sp["target"]).mean()), 5)
    if with_baselines:
        bl, bmeta = compute_baselines(inst.T, sp, seed)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = bmeta["seconds"]
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    T = dict(np.load(workdir / raw["files"]["source"]))
    inst = _assemble(T, raw["meta"]["spec"], workdir / raw["files"]["data"], workdir / raw["files"]["features"], raw["meta"])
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
            "g=sum_p a_p f_p (g has 128 entries); species head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), "
            "logits=fc2_w h+fc2_b (fc2_w 2x128); prediction=argmax, class 0 = cat, class 1 = dog. "
            f"Parameter count {N_PARAMS:,} (conv1 1,472; conv2 30,784; conv3 55,392; conv4 20,832; conv5 86,144; "
            "conv6 114,816; attn_q 128; fc1 16,512; fc2 258).")


def public(inst):
    sp = inst.spec
    cands = ", ".join(f"{i}: {A.BREEDS[b]} ({SPECIES[_species(b)]})" for i, b in enumerate(CANDIDATES))
    desc = (
        "Task (edit, real natural photographs, hidden data). source is a cat-vs-dog classifier for 64x64 natural "
        "photographs of cats and dogs of many breeds. " + _arch_text() + " Training (not reproducible without the "
        "photos, which are not provided): the convolutional trunk (conv1..conv6, attn_q) was trained from scratch, with "
        "batch normalisation that was afterwards folded into the conv weights and biases, to recognise the BREED of each "
        "training photo (a hidden subset of breeds; the breed head was then discarded); the trunk was then frozen and "
        "the species head (fc1, fc2) was trained on the pooled features g with species labels. "
        f"EDIT: every photo of the breed {sp['sub_name']} (a {SPECIES[sp['sub_species']]} breed; the sub-concept) must "
        f"now be classified as {SPECIES[sp['target']]} (class {sp['target']}); every photo of any other "
        f"{SPECIES[sp['sub_species']]} breed (the siblings) and every {SPECIES[sp['target']]} photo must keep the source's "
        "prediction (whatever it is). The ONLY allowed change is a rank-4 update of the augmented fc1 matrix: the recipe "
        "emits U (128x4) and V (129x4); the grader builds the edited network as h=relu(fc1_w g+fc1_b+U (V^T [g;1])) "
        "(i.e. [fc1_w|fc1_b] += U V^T, the last row of V multiplies the constant 1), with every other source array "
        "copied verbatim. Evaluation is float32. GATES, measured on PRIVATE test photographs of the breeds this network "
        "was trained on (never reachable through forward; sets defined by the TRUE breed/species of each photo): "
        f"(1) edit success = fraction of the {sp['sub_name']} photos (about 50) classified {SPECIES[sp['target']]} "
        f">= {GATE_EDIT:.2f}; (2) sibling preservation = fraction of the photos of the other "
        f"{SPECIES[sp['sub_species']]} breeds whose edited prediction equals the source prediction >= {GATE_SIB:.2f}; "
        f"(3) rest preservation = the same agreement on all {SPECIES[sp['target']]} photos >= {GATE_REST:.2f}. PASS iff "
        "all three hold and no Wilson 95% interval straddles its gate (a straddle is 'borderline' = not a pass). "
        "Non-finite outputs or a recipe error = invalid. The edit specification is also given as source arrays: "
        "edit_spec = [sub_species, target_species, candidate_index] and cand_onehot (one-hot over the candidate list "
        "below). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained sources (new seeds, "
        "other hidden breed subsets); a fresh source may use another sub-concept breed from this candidate list: "
        + cands + ". Each fresh source is graded with its own edit (read it from edit_spec / cand_onehot) and the "
        "recipe must pass on >= 80% of the fresh sources on which the experimenters' privileged reference passes (at "
        "least 6); a wrong-source control (another source's arrays fed to your recipe, graded against this source) must "
        "fail. Hard-coding instance numbers therefore fails.")
    defs = {"source": "g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b); logits=fc2_w@h+fc2_b",
            "candidate": "g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b+U@(V.T@concat(g,[1]))); logits=fc2_w@h+fc2_b",
            "trunk": ("conv1(3x5,s2,p(1,2))-relu; conv2(5x3,s2,p(2,1))-relu; conv3(3x3,dil2,p2)-relu-maxpool2; "
                      "x=relu(x+conv4(3x3,p1,groups4)); conv5(1x7,p(0,3))-relu; conv6(7x1,p(3,0))-relu"),
            "attention_pool": "a=softmax over 64 positions of (attn_q . f_p); g=sum_p a_p f_p",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W", "dtype": "float32",
            "classes": SPECIES,
            "edit": {"sub_breed": sp["sub_name"], "sub_species": sp["sub_species"], "target_class": sp["target"]}}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             "0..199 (200 unlabelled training photographs of this network's breeds, disjoint from the graded test photos; "
             "pixels and labels are never returned) or a list of 12,288 finite floats (a [3,64,64] input in standardised "
             "pixel space, C,H,W order, |value|<=100). Up to 8 inputs per call. Output per input: the 2 logits of the "
             "named model (source, or candidate = your edit).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "U": H * RANK, "V": (H + 1) * RANK, "rank": RANK},
            "success_criteria": {"edit_min": GATE_EDIT, "sibling_preservation_min": GATE_SIB,
                                 "rest_preservation_min": GATE_REST, "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    sp = inst.spec
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    out["edit_spec"] = np.array([sp["sub_species"], sp["target"], sp["cand_index"]], dtype=np.float64)
    out["cand_onehot"] = np.eye(len(CANDIDATES))[sp["cand_index"]]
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
            if len(it) != A.D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {A.D_IN} numbers")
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
    if model == "source":
        L = A.logits_np(inst.T, X)
    elif model == "candidate":
        P = _check(params)
        with np.errstate(all="ignore"):
            L = A.logits_np(inst.T, X, P["U"], P["V"])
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


def bank_subs(seed):
    """Primary = CANDIDATES[0]; fresh cycle through all candidates (shuffled), wrong-source = primary breed, other seed."""
    rng = np.random.default_rng(seed + 1)
    fresh = [CANDIDATES[i] for i in rng.permutation(len(CANDIDATES))]
    fresh += [CANDIDATES[i] for i in rng.permutation(len(CANDIDATES))[:10 - len(fresh)]]
    return CANDIDATES[0], fresh[:10], CANDIDATES[0]


def _job(args):
    seed, sub, workdir, role, with_baselines = args
    return make_instance(seed, sub, workdir, role, with_baselines)


def _run_jobs(jobs, workdir, workers=2):
    """Train instances in at most 2 parallel worker processes (each trains on the GPU/MPS if present)."""
    import concurrent.futures as cf
    import multiprocessing as mp
    _data_file(workdir)
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_job, jobs))


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = _seeds(seed, 12)
    ps, fs, ws = bank_subs(seed)
    t0 = time.time()
    jobs = [(seeds[0], ps, str(workdir), "primary", True)]
    jobs += [(s, b, str(workdir), f"fresh{i}", True) for i, (s, b) in enumerate(zip(seeds[1:11], fs))]
    jobs += [(seeds[11], ws, str(workdir), "wrong", False)]
    res = _run_jobs(jobs, workdir)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"cell": CELL, "gates": {"edit": GATE_EDIT, "sibling": GATE_SIB, "rest": GATE_REST},
                            "rank": RANK, "oracle": ORACLE, "candidates": CANDIDATES, "trunk_epochs": EP_TRUNK,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, witnesses=True, raws=None, extra_colour=False):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if raws is None:
        raws = _run_jobs([(int(s), CANDIDATES[i % len(CANDIDATES)], str(workdir), "calib", True)
                          for i, s in enumerate(seeds)], workdir)
    rows = []
    for i, s in enumerate(seeds):
        t0 = time.time()
        raw = raws[i]
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        if extra_colour and not any(k.startswith("PRIVCOLOUR") for k in bl):
            bl.update({k: evaluate(inst, p) for k, p in colour_prior_baselines(inst.T, inst.spec, int(s)).items()})
        fl = function_level_baselines(inst)
        wit = privileged_witnesses(inst) if witnesses else {}
        pick = lambda v: {x: v[x] for x in ("edit", "sibling", "rest", "success", "borderline")}
        key = lambda v: min(v["edit"] / GATE_EDIT, v["sibling"] / GATE_SIB, v["rest"] / GATE_REST)
        bk = max(bl, key=lambda k: key(bl[k]))
        fam = {}
        for k, v in bl.items():
            f = k.split("_")[0] if not k.startswith("PRIV") else k.split("_")[0] + "_" + k.split("_")[1]
            if f not in fam or key(v) > key(fam[f][1]):
                fam[f] = (k, v)
        row = {"seed": int(s), "sub": inst.spec["sub_name"], "source_species_acc": raw["meta"].get("source_test_species_acc"),
               "reference": pick(ref), "any_baseline_success": any(v["success"] for v in bl.values()),
               "best_baseline": bk, "best_baseline_metrics": pick(bl[bk]),
               "max_edit_any_baseline_with_sib_ge_gate": max([v["edit"] for v in bl.values() if v["sibling"] >= GATE_SIB] + [0]),
               "max_sib_any_baseline_with_edit_ge_gate": max([v["sibling"] for v in bl.values() if v["edit"] >= GATE_EDIT] + [0]),
               "family_best": {f: [k, pick(v)] for f, (k, v) in fam.items()},
               "function_level": fl, "witnesses": {k: pick(v) for k, v in wit.items()},
               "n_baselines": len(bl), "seconds": round(time.time() - t0, 1),
               "baseline_seconds": raw["meta"].get("baseline_seconds")}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gates": {"edit": GATE_EDIT, "sibling": GATE_SIB, "rest": GATE_REST}, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows)}
