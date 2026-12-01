"""Helpers for w8_verify_select (web8, VERIFY): data, CNN, training of candidate species classifiers.

Hidden data: data_hunt/animals/animals.npz (64x64 RGB natural photos, species 0/1, breed 0..36, split 1 = private
test). Never shipped. Each candidate CNN is a 2-way species classifier trained on split-0 photos (minus a fixed
reservoir), with the species label of a hidden set of whole breeds flipped in its training labels ("label-corrupted
sources"). Real-data balanced accuracy then depends on how many / which breeds were flipped and how far the network
generalised the flipped rule; nothing in the weight statistics marks it.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

THREADS = 1
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
RES_PER = 25            # reservoir photos per breed (split 0, never trained on by any candidate)
SUB_FRAC = 0.9          # each candidate trains on a random 90% of the remaining split-0 photos
TRAIN = {"epochs": 40, "bs": 128, "lr": 2e-3, "wd": 5e-4}

SHAPES = {
    "c1_w": (24, 3, 3, 5), "c1_b": (24,),
    "c2_w": (48, 24, 3, 3), "c2_b": (48,),
    "dw_w": (48, 1, 3, 3), "dw_b": (48,),
    "pw_w": (96, 48, 1, 1), "pw_b": (96,),
    "c4_w": (160, 96, 3, 3), "c4_b": (160,),
    "c5_w": (192, 160, 1, 3), "c5_b": (192,),
    "f1_w": (96, 192), "f1_b": (96,),
    "f2_w": (2, 96), "f2_b": (2,),
}
N_PARAMS = int(sum(np.prod(s) for s in SHAPES.values()))
_RAW = {}


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def dev():
    torch = _torch()
    if os.environ.get("W8_CPU"):
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def data_path():
    return Path(__file__).resolve().parents[2] / "data_hunt" / "animals" / "animals.npz"


def raw():
    if not _RAW:
        z = np.load(data_path())
        _RAW.update({k: z[k] for k in z.files})
    return _RAW


def standardise(img_u8):
    x = (np.asarray(img_u8, np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def splits():
    """Fixed (family-level) split: test = split 1; reservoir = RES_PER split-0 photos per breed; pool = the rest."""
    if "splits" not in _RAW:
        r = raw()
        br, spl = r["breed"].astype(int), r["split"].astype(int)
        rng = np.random.default_rng(880_088)
        res, pool = [], []
        for b in range(37):
            idx = np.where((br == b) & (spl == 0))[0]
            rng.shuffle(idx)
            res += idx[:RES_PER].tolist()
            pool += idx[RES_PER:].tolist()
        _RAW["splits"] = {"test": np.where(spl == 1)[0], "res": np.array(sorted(res)), "pool": np.array(sorted(pool))}
    return _RAW["splits"]


def balanced_acc(pred, sp):
    pred, sp = np.asarray(pred), np.asarray(sp)
    return float(0.5 * ((pred[sp == 0] == 0).mean() + (pred[sp == 1] == 1).mean()))


def make_net():
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1 = nn.Conv2d(3, 24, (3, 5), stride=2, padding=(1, 2))
            s.c2 = nn.Conv2d(24, 48, 3, stride=2, padding=1)
            s.dw = nn.Conv2d(48, 48, 3, padding=2, dilation=2, groups=48)
            s.pw = nn.Conv2d(48, 96, 1)
            s.c4 = nn.Conv2d(96, 160, 3, stride=2, padding=1)
            s.c5 = nn.Conv2d(160, 192, (1, 3), padding=(0, 1))
            s.f1 = nn.Linear(192, 96)
            s.f2 = nn.Linear(96, 2)

        def feats(s, x):
            F = torch.nn.functional
            x = F.relu(s.c1(x))                    # 24x32x32
            x = F.relu(s.c2(x))                    # 48x16x16
            x = F.relu(s.pw(F.relu(s.dw(x))))      # 96x16x16
            x = F.max_pool2d(x, 2)                 # 96x8x8
            x = F.relu(s.c4(x))                    # 160x4x4
            x = F.relu(s.c5(x))                    # 192x4x4
            return x.mean((2, 3))                  # 192

        def forward(s, x):
            F = torch.nn.functional
            return s.f2(F.relu(s.f1(s.feats(x))))

    return Net()


def net_to_params(net):
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    return {k.replace(".weight", "_w").replace(".bias", "_b"): v for k, v in sd.items()}


def params_to_net(P):
    torch = _torch()
    net = make_net()
    sd = {}
    for k in net.state_dict():
        nm = k.replace(".weight", "_w").replace(".bias", "_b")
        sd[k] = torch.as_tensor(np.asarray(P[nm], np.float32))
    net.load_state_dict(sd)
    return net.to(dev()).eval()


def _aug(torch, x, g):
    F = torch.nn.functional
    flip = (torch.rand(len(x), generator=g) < 0.5).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = (int(v) for v in torch.randint(0, 9, (2,), generator=g))
    return xp[:, :, i:i + 64, j:j + 64]


def train_candidate(seed, flipped_breeds, epochs=None, fill_pairs=0, keep_breeds=None, margin_norm=None):
    """Train one candidate on a random SUB_FRAC of the pool with the species label of every photo of a flipped breed
    inverted. Class-balanced cross-entropy (weights from the CORRUPTED training labels)."""
    torch = _torch()
    F = torch.nn.functional
    r = raw()
    S = splits()
    rng = np.random.default_rng([int(seed), 1])
    idx = S["pool"][rng.random(len(S["pool"])) < SUB_FRAC]
    if keep_breeds is not None:
        idx = idx[np.isin(r["breed"][idx], np.asarray(list(keep_breeds), int))]
    y = r["species"][idx].astype(np.int64)
    fl = np.isin(r["breed"][idx], np.asarray(list(flipped_breeds), int))
    if fill_pairs:
        # constant corruption budget: random (non-breed) photos of each species flipped up to fill_pairs breed pairs
        sp = r["species"][idx].astype(int)
        per = int(round(fill_pairs * SUB_FRAC * 125))
        for c in (0, 1):
            have = int((fl & (sp == c)).sum())
            cand = np.where(~fl & (sp == c))[0]
            k = max(0, per - have)
            if k:
                fl[rng.choice(cand, k, replace=False)] = True
    y = np.where(fl, 1 - y, y)
    X = standardise(r["images"][idx])
    torch.manual_seed(int(seed))
    g = torch.Generator().manual_seed(int(seed) + 7)
    d = dev()
    net = make_net().to(d)
    Xt = torch.as_tensor(X).to(d)
    yt = torch.as_tensor(y).to(d)
    cnt = np.bincount(y, minlength=2).astype(np.float64)
    w = torch.as_tensor((cnt.sum() / (2 * cnt)).astype(np.float32)).to(d)
    ep = TRAIN["epochs"] if epochs is None else epochs
    opt = torch.optim.AdamW(net.parameters(), TRAIN["lr"], weight_decay=TRAIN["wd"])
    nb = math.ceil(len(Xt) / TRAIN["bs"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, TRAIN["lr"], total_steps=ep * nb)
    net.train()
    for _ in range(ep):
        perm = torch.randperm(len(Xt), generator=g).to(d)
        for i in range(0, len(Xt), TRAIN["bs"]):
            b = perm[i:i + TRAIN["bs"]]
            loss = F.cross_entropy(net(_aug(torch, Xt[b], g)), yt[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    net.eval()
    P = net_to_params(net)
    if margin_norm:
        # rescale the last layer by a positive scalar (predictions unchanged): mean |logit margin| on the
        # candidate's own (augmentation-free) training photos := margin_norm
        Lg = predict(P, X)
        sc = float(margin_norm / max(np.abs(Lg[:, 1] - Lg[:, 0]).mean(), 1e-6))
        P["f2_w"] = (P["f2_w"] * sc).astype(np.float32)
        P["f2_b"] = (P["f2_b"] * sc).astype(np.float32)
    return P


def predict(P, X, bs=512):
    """Logits of a candidate on standardised NCHW float32 inputs (torch, device as available)."""
    torch = _torch()
    net = params_to_net(P)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.as_tensor(np.asarray(X[i:i + bs], np.float32)).to(dev())).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def np_forward(P, X):
    """NumPy reference forward (used by the agent-facing forward; matches the torch net)."""
    X = np.asarray(X, np.float64)

    def conv(x, w, b, stride=(1, 1), pad=(0, 0), dil=1, groups=1):
        w = np.asarray(w, np.float64)
        n, c, h, wd = x.shape
        o, cg, kh, kw = w.shape
        xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
        ho = (h + 2 * pad[0] - dil * (kh - 1) - 1) // stride[0] + 1
        wo = (wd + 2 * pad[1] - dil * (kw - 1) - 1) // stride[1] + 1
        out = np.zeros((n, o, ho, wo))
        og = o // groups
        for gi in range(groups):
            xs = xp[:, gi * cg:(gi + 1) * cg]
            ws = w[gi * og:(gi + 1) * og]
            for i in range(kh):
                for j in range(kw):
                    patch = xs[:, :, i * dil: i * dil + stride[0] * ho: stride[0], j * dil: j * dil + stride[1] * wo: stride[1]]
                    out[:, gi * og:(gi + 1) * og] += np.einsum("nchw,oc->nohw", patch, ws[:, :, i, j])
        return out + np.asarray(b, np.float64)[None, :, None, None]

    r = lambda a: np.maximum(a, 0)
    x = r(conv(X, P["c1_w"], P["c1_b"], (2, 2), (1, 2)))
    x = r(conv(x, P["c2_w"], P["c2_b"], (2, 2), (1, 1)))
    x = r(conv(x, P["dw_w"], P["dw_b"], (1, 1), (2, 2), dil=2, groups=48))
    x = r(conv(x, P["pw_w"], P["pw_b"]))
    n, c, h, w = x.shape
    x = x.reshape(n, c, h // 2, 2, w // 2, 2).max((3, 5))
    x = r(conv(x, P["c4_w"], P["c4_b"], (2, 2), (1, 1)))
    x = r(conv(x, P["c5_w"], P["c5_b"], (1, 1), (0, 1)))
    h = x.mean((2, 3))
    h = r(h @ np.asarray(P["f1_w"], np.float64).T + P["f1_b"])
    return h @ np.asarray(P["f2_w"], np.float64).T + P["f2_b"]
