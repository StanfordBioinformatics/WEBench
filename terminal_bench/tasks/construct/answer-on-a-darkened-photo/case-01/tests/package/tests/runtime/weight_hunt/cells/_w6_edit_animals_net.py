"""Shared NumPy/torch code for the web6 natural-photo (cats and dogs) cells: data, the unusual CNN, BN folding.

Data: `data_hunt/animals/animals.npz` (private, never shipped to the agent): images uint8 [N,64,64,3], species, breed,
split (0 = train, 1 = private test). Only NumPy is needed at import time; torch is imported lazily for training.

Network ("RectDilAttnNet", BatchNorm folded into the convolutions after training, so the public network has none):
  x: [3,64,64] standardised pixels (pixel/255 - 0.5)/0.25, channel-first
  conv1 3->32 kernel 3x5 stride 2 pad (1,2)           -> relu            [32,32,32]
  conv2 32->64 kernel 5x3 stride 2 pad (2,1)          -> relu            [64,16,16]
  conv3 64->96 kernel 3x3 dilation 2 pad 2            -> relu, maxpool 2 [96,8,8]
  conv4 96->96 kernel 3x3 groups 4 pad 1, residual: relu(x + conv4(x))   [96,8,8]
  conv5 96->128 kernel 1x7 pad (0,3)                  -> relu            [128,8,8]
  conv6 128->128 kernel 7x1 pad (3,0)                 -> relu            [128,8,8]
  attention pooling: a = softmax_p(q . f_p) over the 64 positions, g = sum_p a_p f_p   [128]
  fc1 128->128 -> relu (h); fc2 128->K logits
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"
PIX_MEAN, PIX_STD = 0.5, 0.25
IMG = 64
D_IN = 3 * IMG * IMG
FEAT = 128

# name, (out, in/groups, kh, kw), stride, pad, dilation, groups
CONVS = [("conv1", (32, 3, 3, 5), 2, (1, 2), 1, 1),
         ("conv2", (64, 32, 5, 3), 2, (2, 1), 1, 1),
         ("conv3", (96, 64, 3, 3), 1, (2, 2), 2, 1),
         ("conv4", (96, 24, 3, 3), 1, (1, 1), 1, 4),
         ("conv5", (128, 96, 1, 7), 1, (0, 3), 1, 1),
         ("conv6", (128, 128, 7, 1), 1, (3, 0), 1, 1)]

BREEDS = ["Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon", "Persian",
          "Ragdoll", "Russian Blue", "Siamese", "Sphynx", "American Bulldog", "American Pit Bull Terrier",
          "Basset Hound", "Beagle", "Boxer", "Chihuahua", "English Cocker Spaniel", "English Setter",
          "German Shorthaired Pointer", "Great Pyrenees", "Havanese", "Japanese Chin", "Keeshond", "Leonberger",
          "Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Saint Bernard", "Samoyed", "Scottish Terrier",
          "Shiba Inu", "Staffordshire Bull Terrier", "Wheaten Terrier", "Yorkshire Terrier"]
CATS = list(range(12))
DOGS = list(range(12, 37))


def array_names(K):
    out = {}
    for name, shp, *_ in CONVS:
        out[name + "_w"] = shp
        out[name + "_b"] = (shp[0],)
    out.update({"attn_q": (FEAT,), "fc1_w": (FEAT, FEAT), "fc1_b": (FEAT,), "fc2_w": (K, FEAT), "fc2_b": (K,)})
    return out


def n_params(K):
    return int(sum(int(np.prod(s)) for s in array_names(K).values()))


_CACHE = {}


def load_data():
    if "d" not in _CACHE:
        z = np.load(DATA)
        _CACHE["d"] = {k: z[k] for k in z.files}
    return _CACHE["d"]


def to_input(imgs_uint8):
    """uint8 [N,64,64,3] -> float32 [N,3,64,64] standardised."""
    x = np.asarray(imgs_uint8, np.float32).transpose(0, 3, 1, 2) / np.float32(255.0)
    return ((x - np.float32(PIX_MEAN)) / np.float32(PIX_STD)).astype(np.float32)


# ----------------------------------------------------------------------------- NumPy forward (float32)
def conv_np(x, w, b, stride=1, pad=(0, 0), dil=1, groups=1):
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    ph, pw = pad
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    Ho = (H + 2 * ph - dil * (kh - 1) - 1) // stride + 1
    Wo = (W + 2 * pw - dil * (kw - 1) - 1) // stride + 1
    cols = np.empty((N, C, kh, kw, Ho, Wo), np.float32)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = xp[:, :, i * dil:i * dil + stride * (Ho - 1) + 1:stride,
                                  j * dil:j * dil + stride * (Wo - 1) + 1:stride]
    Og = O // groups
    out = np.empty((N, O, Ho * Wo), np.float32)
    for g in range(groups):
        cg = cols[:, g * Cg:(g + 1) * Cg].reshape(N, Cg * kh * kw, Ho * Wo)
        out[:, g * Og:(g + 1) * Og] = np.matmul(w[g * Og:(g + 1) * Og].reshape(Og, -1), cg)
    return (out + b[None, :, None]).reshape(N, O, Ho, Wo)


def _c(T, x, k):
    name, shp, s, p, dl, g = CONVS[k]
    return conv_np(x, np.asarray(T[name + "_w"], np.float32), np.asarray(T[name + "_b"], np.float32), s, p, dl, g)


def features_np(T, X, batch=128):
    """Pooled 128-d features g for inputs X [N,3,64,64] (or [N,12288]) in float32."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    out = []
    q = np.asarray(T["attn_q"], np.float32)
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        x = np.maximum(_c(T, x, 0), 0)
        x = np.maximum(_c(T, x, 1), 0)
        x = np.maximum(_c(T, x, 2), 0)
        N, C, H, W = x.shape
        x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        x = np.maximum(x + _c(T, x, 3), 0)
        x = np.maximum(_c(T, x, 4), 0)
        x = np.maximum(_c(T, x, 5), 0)
        f = x.reshape(len(x), x.shape[1], -1)
        s = np.einsum("c,ncp->np", q, f)
        s = s - s.max(1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(1, keepdims=True)
        out.append(np.einsum("np,ncp->nc", a, f).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, FEAT), np.float32)


def head_np(T, G, U=None, V=None):
    """Logits from pooled features; optional rank-r update [fc1_w | fc1_b] += U V^T."""
    G = np.asarray(G, np.float32)
    z = G @ np.asarray(T["fc1_w"], np.float32).T + np.asarray(T["fc1_b"], np.float32)
    if U is not None:
        z = z + (np.c_[G, np.ones(len(G), np.float32)] @ np.asarray(V, np.float32)) @ np.asarray(U, np.float32).T
    return np.maximum(z, 0) @ np.asarray(T["fc2_w"], np.float32).T + np.asarray(T["fc2_b"], np.float32)


def logits_np(T, X, U=None, V=None):
    return head_np(T, features_np(T, X), U, V)


# ----------------------------------------------------------------------------- torch (training only)
def torch_mod():
    import torch
    torch.set_num_threads(2)
    return torch


def device():
    torch = torch_mod()
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_torch_net(K, bn=True):
    torch = torch_mod()
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.convs = nn.ModuleList([nn.Conv2d(shp[1] * g, shp[0], (shp[2], shp[3]), st, p, dilation=dl, groups=g)
                                     for _, shp, st, p, dl, g in CONVS])
            s.bns = nn.ModuleList([nn.BatchNorm2d(shp[0]) if bn else nn.Identity() for _, shp, *_ in CONVS])
            s.q = nn.Parameter(torch.zeros(FEAT))
            s.fc1 = nn.Linear(FEAT, FEAT)
            s.fc2 = nn.Linear(FEAT, K)
            s.drop = nn.Dropout(0.3)

        def feat(s, x):
            c, b = s.convs, s.bns
            x = F.relu(b[0](c[0](x)))
            x = F.relu(b[1](c[1](x)))
            x = F.max_pool2d(F.relu(b[2](c[2](x))), 2)
            x = F.relu(x + b[3](c[3](x)))
            x = F.relu(b[4](c[4](x)))
            x = F.relu(b[5](c[5](x)))
            f = x.flatten(2)
            a = torch.softmax(torch.einsum("c,bcp->bp", s.q, f), 1)
            return torch.einsum("bp,bcp->bc", a, f)

        def head(s, g):
            return s.fc2(s.drop(F.relu(s.fc1(s.drop(g)))))

        def forward(s, x):
            return s.head(s.feat(x))

    return Net()


def _augment(torch, x, rng):
    F = torch.nn.functional
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    p = F.pad(x, (4, 4, 4, 4), mode="replicate")
    i, j = rng.integers(0, 9, 2)
    return p[:, :, i:i + IMG, j:j + IMG]


def train_torch(X_uint8, y, K, seed, epochs, bs=64, lr=2e-3, wd=5e-4):
    """Train with BN + dropout (AdamW, one-cycle, flip/shift augmentation); return the BN-folded float32 arrays."""
    torch = torch_mod()
    F = torch.nn.functional
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_torch_net(K).to(dev)
    Xt = torch.tensor(to_input(X_uint8)).to(dev)
    yt = torch.tensor(np.asarray(y, np.int64)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    n = len(Xt)
    steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(epochs):
        perm = torch.tensor(rng.permutation(n)).to(dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(net(_augment(torch, Xt[b], rng)), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return fold(net.cpu().eval())


def fold(net):
    """Fold eval-mode BatchNorm into the preceding convolutions; return NumPy float32 arrays."""
    T = {}
    for k, (name, shp, *_rest) in enumerate(CONVS):
        c, bn = net.convs[k], net.bns[k]
        w = c.weight.detach().double().numpy()
        b = c.bias.detach().double().numpy()
        sc = (bn.weight.detach().double() / (bn.running_var.detach().double() + bn.eps).sqrt()).numpy()
        T[name + "_w"] = (w * sc[:, None, None, None]).astype(np.float32)
        T[name + "_b"] = ((b - bn.running_mean.detach().double().numpy()) * sc + bn.bias.detach().double().numpy()).astype(np.float32)
    T["attn_q"] = net.q.detach().numpy().astype(np.float32)
    T["fc1_w"] = net.fc1.weight.detach().numpy().astype(np.float32)
    T["fc1_b"] = net.fc1.bias.detach().numpy().astype(np.float32)
    T["fc2_w"] = net.fc2.weight.detach().numpy().astype(np.float32)
    T["fc2_b"] = net.fc2.bias.detach().numpy().astype(np.float32)
    return T


def plain_torch_net(T, dev=None):
    """Folded (BN-free) torch module computing exactly the public network; used for inversions and fast features."""
    torch = torch_mod()
    K = T["fc2_w"].shape[0]
    net = build_torch_net(K, bn=False)
    with torch.no_grad():
        for k, (name, *_r) in enumerate(CONVS):
            net.convs[k].weight.copy_(torch.tensor(T[name + "_w"]))
            net.convs[k].bias.copy_(torch.tensor(T[name + "_b"]))
        net.q.copy_(torch.tensor(T["attn_q"]))
        net.fc1.weight.copy_(torch.tensor(T["fc1_w"]))
        net.fc1.bias.copy_(torch.tensor(T["fc1_b"]))
        net.fc2.weight.copy_(torch.tensor(T["fc2_w"]))
        net.fc2.bias.copy_(torch.tensor(T["fc2_b"]))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(dev or device())


def features_torch(T, X_input, bs=512):
    """Fast (MPS) pooled features of standardised inputs [N,3,64,64]; for the privileged oracle fit only."""
    torch = torch_mod()
    dev = device()
    net = plain_torch_net(T, dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(X_input), bs):
            out.append(net.feat(torch.tensor(X_input[i:i + bs]).to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
