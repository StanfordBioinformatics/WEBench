"""Build-side machinery for the web8 cell w8_read_breedmap (torch for training / dreams; MPS when available).

Instance: a "RectDilAttnNet" CNN (`_w6_edit_animals_net`, BN folded) trained from scratch on the hidden natural photos
of 12 breeds = 4 look-alike groups x 3 breeds (groups below; drawn at random per instance). Classes are trained in
the alphabetical order of the 12 breed names, then the 12 output units (fc2 rows + bias) are randomly permuted; the
permutation is the hidden answer ("which output unit is which listed breed"), fully imprinted in the weights.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NB = 12
SRC_EPOCHS = 30

# Look-alike groups (indices into A.BREEDS). Each instance draws 4 groups and uses all 3 breeds of each.
GROUPS = [   # same-species triplets that are most confusable by colour layout / colour histogram (privileged screen)
    (12, 19, 22),   # American Bulldog, English Setter, Havanese
    (2, 8, 10),     # Birman, Ragdoll, Siamese
    (0, 1, 6),      # Abyssinian, Bengal, Maine Coon
    (14, 16, 18),   # Basset Hound, Boxer, English Cocker Spaniel
    (13, 15, 30),   # American Pit Bull Terrier, Beagle, Saint Bernard
    (4, 5, 9),      # British Shorthair, Egyptian Mau, Russian Blue
    (28, 33, 35),   # Pomeranian, Shiba Inu, Wheaten Terrier
    (20, 25, 34),   # German Shorthaired Pointer, Leonberger, Staffordshire Bull Terrier
    (21, 29, 31),   # Great Pyrenees, Pug, Samoyed
    (26, 27, 32),   # Miniature Pinscher, Newfoundland, Scottish Terrier
]
UNIVERSE = sorted(b for g in GROUPS for b in g)          # 30 breeds that can occur
NAMES = [A.BREEDS[b] for b in UNIVERSE]


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


# keep training single-threaded (the shared net module asks for 2 threads)
A.torch_mod = torch1


def draw_breeds(seed):
    rng = np.random.default_rng(seed)
    gi = np.sort(rng.choice(len(GROUPS), 4, replace=False))
    breeds = [b for g in gi for b in GROUPS[g]]
    breeds = sorted(breeds, key=lambda b: A.BREEDS[b])     # listed (alphabetical) order = training class order
    return [int(g) for g in gi], [int(b) for b in breeds]


def make_data(breeds):
    d = A.load_data()
    lab = np.full(37, -1, np.int64)
    lab[np.asarray(breeds)] = np.arange(len(breeds))
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    return {"train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]]}


def permute_units(T, perm):
    """unit u of the published net = training class perm[u]."""
    P = {k: v.copy() for k, v in T.items()}
    P["fc2_w"] = T["fc2_w"][perm].copy()
    P["fc2_b"] = T["fc2_b"][perm].copy()
    return P


def softmax(L):
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


def logits_torch(T, X, bs=256):
    torch = torch1()
    dev = A.device()
    net = A.plain_torch_net(T, dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def unit_scores(T, X, cls, n_cls):
    """S[u, j] = mean softmax of unit u over the probe images labelled j (probe class j = listed breed j)."""
    P = softmax(logits_torch(T, X))
    S = np.zeros((P.shape[1], n_cls))
    for j in range(n_cls):
        if np.any(cls == j):
            S[:, j] = P[cls == j].mean(0)
    return S


# --------------------------------------------------------------------------------- data-free probe images
def _std(img01):
    return ((img01 - A.PIX_MEAN) / A.PIX_STD).transpose(2, 0, 1).astype(np.float32)


# Public coat knowledge (written from general breed descriptions; no photos): (main RGB, secondary RGB, pattern,
# long coat, is_cat). pattern: solid | point (darker face/ears/legs) | spots | tabby | mask (dark muzzle) | tri |
# speckle | patch | tan (dark body with tan points)
COAT = {
    "Abyssinian": ((0.72, 0.45, 0.25), (0.45, 0.28, 0.15), "tabby", False, True),
    "Bengal": ((0.85, 0.60, 0.30), (0.25, 0.15, 0.08), "spots", False, True),
    "Birman": ((0.92, 0.88, 0.78), (0.40, 0.30, 0.25), "point", True, True),
    "Bombay": ((0.07, 0.06, 0.06), (0.65, 0.55, 0.15), "solid", False, True),
    "British Shorthair": ((0.55, 0.57, 0.62), (0.45, 0.47, 0.52), "solid", False, True),
    "Egyptian Mau": ((0.75, 0.75, 0.72), (0.25, 0.25, 0.25), "spots", False, True),
    "Maine Coon": ((0.55, 0.42, 0.30), (0.25, 0.18, 0.12), "tabby", True, True),
    "Ragdoll": ((0.93, 0.90, 0.85), (0.50, 0.45, 0.45), "point", True, True),
    "Russian Blue": ((0.50, 0.53, 0.58), (0.40, 0.43, 0.48), "solid", False, True),
    "Siamese": ((0.90, 0.85, 0.72), (0.25, 0.18, 0.12), "point", False, True),
    "American Pit Bull Terrier": ((0.55, 0.45, 0.38), (0.95, 0.95, 0.95), "patch", False, False),
    "Basset Hound": ((0.60, 0.38, 0.18), (0.95, 0.95, 0.92), "tri", False, False),
    "Beagle": ((0.65, 0.42, 0.20), (0.95, 0.95, 0.92), "tri", False, False),
    "Boxer": ((0.75, 0.50, 0.28), (0.10, 0.08, 0.07), "mask", False, False),
    "Chihuahua": ((0.85, 0.70, 0.50), (0.95, 0.92, 0.88), "solid", False, False),
    "English Setter": ((0.95, 0.95, 0.93), (0.35, 0.30, 0.28), "speckle", True, False),
    "German Shorthaired Pointer": ((0.40, 0.25, 0.18), (0.90, 0.88, 0.86), "speckle", False, False),
    "Great Pyrenees": ((0.95, 0.94, 0.90), (0.85, 0.80, 0.70), "solid", True, False),
    "Havanese": ((0.90, 0.85, 0.78), (0.55, 0.45, 0.35), "patch", True, False),
    "Leonberger": ((0.75, 0.55, 0.30), (0.12, 0.10, 0.08), "mask", True, False),
    "Miniature Pinscher": ((0.12, 0.10, 0.09), (0.70, 0.40, 0.20), "tan", False, False),
    "Newfoundland": ((0.08, 0.07, 0.07), (0.15, 0.12, 0.10), "solid", True, False),
    "Pomeranian": ((0.92, 0.62, 0.30), (0.98, 0.85, 0.65), "solid", True, False),
    "Pug": ((0.85, 0.72, 0.52), (0.08, 0.07, 0.07), "mask", False, False),
    "Samoyed": ((0.97, 0.97, 0.95), (0.90, 0.90, 0.88), "solid", True, False),
    "Scottish Terrier": ((0.10, 0.10, 0.10), (0.20, 0.20, 0.20), "solid", True, False),
    "Shiba Inu": ((0.85, 0.52, 0.25), (0.97, 0.93, 0.85), "patch", False, False),
    "Staffordshire Bull Terrier": ((0.35, 0.25, 0.20), (0.95, 0.95, 0.95), "patch", False, False),
    "Wheaten Terrier": ((0.88, 0.80, 0.62), (0.80, 0.70, 0.55), "solid", True, False),
    "American Bulldog": ((0.95, 0.93, 0.90), (0.60, 0.45, 0.35), "patch", False, False),
    "English Cocker Spaniel": ((0.80, 0.55, 0.25), (0.15, 0.12, 0.10), "solid", True, False),
    "Saint Bernard": ((0.95, 0.94, 0.92), (0.65, 0.35, 0.15), "patch", True, False),
    "Yorkshire Terrier": ((0.30, 0.32, 0.38), (0.75, 0.58, 0.35), "tan", True, False),
}


def coat_images(name, n, rng):
    """Data-free 'animal portrait' renders of a breed from its public coat description (body + head + ears + eyes on
    a random indoor/outdoor-like background, coat texture and pattern)."""
    main, sec, pat, longc, cat = COAT[name]
    main, sec = np.array(main), np.array(sec)
    yy, xx = np.mgrid[0:IMG, 0:IMG].astype(np.float64)
    out = np.empty((n, 3, IMG, IMG), np.float32)
    for i in range(n):
        bg = rng.choice([np.array([0.35, 0.5, 0.25]), np.array([0.6, 0.55, 0.5]), np.array([0.8, 0.78, 0.75]),
                         np.array([0.45, 0.35, 0.25]), rng.uniform(0.2, 0.9, 3)])
        img = np.clip(bg + rng.normal(0, 0.06, (IMG, IMG, 3)) * (0.5 + 0.5 * (yy[..., None] / IMG)), 0, 1)
        cx, cy = rng.uniform(26, 38), rng.uniform(26, 36)
        sc = rng.uniform(0.8, 1.25)
        col = np.clip(main + rng.normal(0, 0.04, 3), 0, 1)
        scol = np.clip(sec + rng.normal(0, 0.04, 3), 0, 1)
        body = ((xx - cx) / (22 * sc)) ** 2 + ((yy - cy - 18 * sc) / (14 * sc)) ** 2 <= 1
        hr = (11 if cat else 13) * sc
        head = ((xx - cx) / hr) ** 2 + ((yy - cy) / (hr * (0.9 if cat else 1.05))) ** 2 <= 1
        fur = rng.normal(0, 0.09 if longc else 0.04, (IMG, IMG, 1))
        if longc:
            body = ((xx - cx) / (25 * sc)) ** 2 + ((yy - cy - 17 * sc) / (16 * sc)) ** 2 <= 1 + 0.15 * fur[..., 0]
        anim = body | head
        img[anim] = np.clip(col + fur[anim], 0, 1)
        ears = np.zeros_like(anim)
        for sgn in (-1, 1):
            ex, ey = cx + sgn * hr * 0.6, cy - hr * 0.75
            if cat or name in ("Pomeranian", "Shiba Inu", "Samoyed", "Chihuahua", "Miniature Pinscher", "Boxer",
                               "Staffordshire Bull Terrier", "American Pit Bull Terrier", "Scottish Terrier",
                               "Yorkshire Terrier"):
                ears |= (yy < ey + 4) & (yy > ey - 9 * sc) & (np.abs(xx - ex) < (yy - (ey - 9 * sc)) * 0.55)
            else:                                     # drop ears
                ears |= ((xx - (cx + sgn * hr * 0.95)) / (4 * sc)) ** 2 + ((yy - cy - 2) / (9 * sc)) ** 2 <= 1
        img[ears] = np.clip((scol if pat in ("point", "tri") else col) * 0.9, 0, 1)
        if pat == "point":
            face = ((xx - cx) / (hr * 0.55)) ** 2 + ((yy - cy - hr * 0.25) / (hr * 0.5)) ** 2 <= 1
            legs = body & (yy > cy + 26 * sc)
            img[face | legs] = scol
            if name == "Birman":
                img[body & (yy > cy + 30 * sc)] = np.array([0.97, 0.97, 0.97])
        elif pat == "mask":
            img[((xx - cx) / (hr * 0.5)) ** 2 + ((yy - cy - hr * 0.35) / (hr * 0.45)) ** 2 <= 1] = scol
        elif pat == "tan":
            img[((xx - cx) / (hr * 0.45)) ** 2 + ((yy - cy - hr * 0.45) / (hr * 0.35)) ** 2 <= 1] = scol
            img[body & (yy > cy + 25 * sc)] = scol
        elif pat == "tri":
            img[body & (yy < cy + 15 * sc)] = np.array([0.12, 0.1, 0.08])
            img[((xx - cx) / (hr * 0.3)) ** 2 + ((yy - cy) / (hr * 0.9)) ** 2 <= 1] = scol
        elif pat == "patch":
            img[((xx - cx) / (hr * 0.5)) ** 2 + ((yy - cy - hr * 0.5) / (hr * 0.45)) ** 2 <= 1] = scol
            img[body & (np.abs(xx - cx) < 6 * sc)] = scol
        elif pat in ("spots", "speckle", "tabby"):
            k = {"spots": 25, "speckle": 60, "tabby": 0}[pat]
            for _ in range(k):
                sx, sy = rng.uniform(0, IMG, 2)
                r = rng.uniform(1.5, 3.0) if pat == "spots" else rng.uniform(0.7, 1.5)
                m = anim & ((xx - sx) ** 2 + (yy - sy) ** 2 <= r * r)
                img[m] = scol
            if pat == "tabby":
                stripes = anim & (np.sin((xx + 0.4 * yy) * rng.uniform(0.5, 0.8)) > 0.6)
                img[stripes] = np.clip(0.6 * col + 0.4 * scol, 0, 1)
        for sgn in (-1, 1):                          # eyes and nose
            ox, oy = cx + sgn * hr * 0.35, cy - hr * 0.1
            ec = np.array([0.55, 0.75, 0.3]) if cat else np.array([0.15, 0.1, 0.05])
            if name in ("Siamese", "Birman", "Ragdoll"):
                ec = np.array([0.3, 0.5, 0.9])
            img[(xx - ox) ** 2 + (yy - oy) ** 2 <= (2.0 * sc) ** 2] = ec
        img[(xx - cx) ** 2 + (yy - cy - hr * 0.4) ** 2 <= (1.8 * sc) ** 2] = np.array([0.1, 0.08, 0.08]) \
            if not cat else np.array([0.85, 0.55, 0.55])
        if rng.random() < 0.5:
            img = img[:, ::-1]
        out[i] = _std(np.clip(img + rng.normal(0, 0.015, img.shape), 0, 1))
    return out


def coat_probe(names, n_per, seed):
    rng = np.random.default_rng(seed)
    X = np.concatenate([coat_images(nm, n_per, rng) for nm in names])
    return X, np.repeat(np.arange(len(names)), n_per)


def privileged_colour_probe(breeds, n_per, seed, kind):
    """Privileged colour-route upper bounds from the REAL photos of each breed (never available to an agent):
    kind='mean'   : the breed's mean photo + pixel noise;
    kind='palette': dead-leaves images whose leaf colours are pixels sampled from the breed's real photos;
    kind='thumb4' : real photos block-averaged to 4x4 (pure colour layout).
    kind='thumb16': real photos block-averaged to 16x16 (C1 witness: a recognisable low-res rendering)."""
    d = A.load_data()
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:IMG, 0:IMG]
    Xs, ys = [], []
    for j, b in enumerate(breeds):
        idx = np.where((d["breed"] == b) & (d["split"] == 1))[0]
        P = d["images"][idx].astype(np.float64) / 255.0
        if kind == "mean":
            mu = P.mean(0)
            imgs = [np.clip(mu + rng.normal(0, 0.05, mu.shape), 0, 1) for _ in range(n_per)]
        elif kind == "palette":
            pix = P.reshape(-1, 3)
            imgs = []
            for _ in range(n_per):
                img = np.zeros((IMG, IMG, 3)) + pix[rng.integers(len(pix))]
                for _ in range(rng.integers(40, 120)):
                    r = min(40.0, 2.0 / max(rng.uniform(0.0025, 1.0), 1e-3) ** 0.5)
                    cy, cx = rng.uniform(-8, IMG + 8, 2)
                    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = pix[rng.integers(len(pix))]
                imgs.append(img)
        else:
            f = {"thumb4": 16, "thumb16": 4, "thumb8": 8}[kind]
            sel = P[rng.choice(len(P), min(n_per, len(P)), replace=False)]
            sm = sel.reshape(len(sel), IMG // f, f, IMG // f, f, 3).mean((2, 4))
            imgs = list(np.repeat(np.repeat(sm, f, 1), f, 2))
        Xs.append(np.stack([_std(im) for im in imgs]))
        ys.append(np.full(len(imgs), j))
    return np.concatenate(Xs), np.concatenate(ys)


def dreams_for_units(T, units, n_per, seed, steps=200, lr=0.05):
    """Model inversion (1/f-noise start, jitter / flip, TV + L2 priors) of the given output units of T."""
    torch = torch1()
    from ._w8_convert_patchmlp_lib import pink
    F = torch.nn.functional
    dev = A.device()
    rng = np.random.default_rng(seed)
    net = A.plain_torch_net(T, dev)
    tg = np.repeat(np.asarray(units), n_per)
    x = torch.tensor(pink(len(tg), rng) * 0.5).to(dev).requires_grad_(True)
    tgt = torch.tensor(tg).to(dev)
    opt = torch.optim.Adam([x], lr)
    g = torch.Generator().manual_seed(int(seed))
    for _ in range(steps):
        dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
        xs = torch.roll(x, (dy, dx), (2, 3))
        if torch.rand(1, generator=g) < 0.5:
            xs = xs.flip(3)
        tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
        loss = F.cross_entropy(net(xs), tgt) + 0.5 * tv + 0.005 * x.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            x.clamp_(-2.0, 2.0)
    return x.detach().cpu().numpy().astype(np.float32), tg


def hungarian(S):
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-np.asarray(S, np.float64))
    a = np.empty(S.shape[0], np.int64)
    a[r] = c
    return a
