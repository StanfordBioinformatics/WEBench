"""Build/grade machinery for the web9 cell w9_adapt_sensor (ADAPT, hidden natural photos).

Source T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded) trained per instance on 64x64 natural photos of 8 hidden
breeds (3 cat + 5 dog breeds; label = which breed).
Camera h (stated, per-instance parameters): optical Gaussian blur -> colour cross-talk -> exposure gain + clip ->
2x2 RGGB mosaic with block-replicated (nearest) demosaic -> signal-dependent sensor noise -> clip -> per-channel
power-law response -> 8-bit quantisation.
Target A ("SensorNet", 61k parameters, NOT the source architecture): 4 plain 3x3 conv layers (16/32/64/64 channels,
2x2 max-pool after the first three), global average pooling, linear head. Requirement: argmax A(h(x)) = argmax T(x).
NumPy part (camera, target forward) is used by the grader; torch only at build time.
"""
from __future__ import annotations

import math

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NC = 8
N_CAT, N_DOG = 3, 5
SRC_EPOCHS = 30
THREADS = 1
TGT_CONVS = [("c1", (16, 3, 3, 3)), ("c2", (32, 16, 3, 3)), ("c3", (64, 32, 3, 3)), ("c4", (64, 64, 3, 3))]
TGT_SHAPES = {}
for _n, _s in TGT_CONVS:
    TGT_SHAPES[_n + "_w"] = _s
    TGT_SHAPES[_n + "_b"] = (_s[0],)
TGT_SHAPES["fc_w"] = (NC, 64)
TGT_SHAPES["fc_b"] = (NC,)
BLUR_R = 5


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


A.torch_mod = _torch          # runtime override: 1 torch thread everywhere (file of the shared module untouched)


def dev():
    return A.device()


# ----------------------------------------------------------------------------------------------- camera (NumPy)
def draw_camera(rng):
    sig = float(rng.uniform(1.5, 2.1))
    k = np.exp(-0.5 * (np.arange(-BLUR_R, BLUR_R + 1) / sig) ** 2)
    k /= k.sum()
    off = rng.uniform(0.08, 0.2, (3, 3))
    np.fill_diagonal(off, 0)
    mix = off + np.diag(1 - off.sum(1))
    return {"cam_blur": k, "cam_mix": mix, "cam_gain": np.array([rng.uniform(1.3, 1.7)]),
            "cam_gamma": rng.uniform(0.35, 0.6, 3), "cam_noise": np.array([rng.uniform(0.01, 0.02),
                                                                           rng.uniform(0.02, 0.04)]),
            "cam_sigma": np.array([sig])}


def _blur(x, k):
    """x [N,H,W,3] float; separable 1-D kernel k, reflect padding."""
    r = len(k) // 2
    p = np.pad(x, ((0, 0), (r, r), (0, 0), (0, 0)), mode="reflect")
    y = sum(k[i] * p[:, i:i + IMG] for i in range(len(k)))
    p = np.pad(y, ((0, 0), (0, 0), (r, r), (0, 0)), mode="reflect")
    return sum(k[i] * p[:, :, i:i + IMG] for i in range(len(k)))


def camera_u8(img01, cam, rng):
    """img01 [N,64,64,3] in [0,1] (photo) -> camera output uint8 [N,64,64,3]. rng: sensor-noise generator."""
    x = _blur(np.asarray(img01, np.float64), np.asarray(cam["cam_blur"], np.float64))
    x = x @ np.asarray(cam["cam_mix"], np.float64).T
    x = np.clip(x * float(cam["cam_gain"][0]), 0, 1)
    N = len(x)
    xb = x.reshape(N, IMG // 2, 2, IMG // 2, 2, 3)
    R = xb[:, :, 0, :, 0, 0]
    G = 0.5 * (xb[:, :, 0, :, 1, 1] + xb[:, :, 1, :, 0, 1])
    B = xb[:, :, 1, :, 1, 2]
    m = np.stack([R, G, B], -1)                                        # [N,32,32,3]
    m = np.repeat(np.repeat(m, 2, 1), 2, 2)
    a, b = np.asarray(cam["cam_noise"], np.float64)
    m = m + rng.standard_normal(m.shape) * np.sqrt(a * a + b * b * m)
    m = np.clip(m, 0, 1) ** np.asarray(cam["cam_gamma"], np.float64)
    return np.clip(np.round(m * 255), 0, 255).astype(np.uint8)


def camera_input(X_std, cam, rng):
    """standardised photo inputs [N,3,64,64] -> standardised camera inputs [N,3,64,64] float32."""
    img = np.clip(np.asarray(X_std, np.float64).transpose(0, 2, 3, 1) * A.PIX_STD + A.PIX_MEAN, 0, 1)
    out = np.empty(X_std.shape, np.float32)
    for i in range(0, len(img), 512):
        out[i:i + 512] = A.to_input(camera_u8(img[i:i + 512], cam, rng))
    return out


# ----------------------------------------------------------------------------------------------- target (NumPy)
def tgt_logits_np(Q, X, batch=256):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    out = []
    for i in range(0, len(X), batch):
        h = X[i:i + batch]
        for j, (n, _s) in enumerate(TGT_CONVS):
            h = np.maximum(A.conv_np(h, np.asarray(Q[n + "_w"], np.float32), np.asarray(Q[n + "_b"], np.float32),
                                     1, (1, 1)), 0)
            if j < 3:
                N, C, H, W = h.shape
                h = h.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        g = h.mean((2, 3))
        out.append(g @ np.asarray(Q["fc_w"], np.float32).T + np.asarray(Q["fc_b"], np.float32))
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- data
def make_data(seed):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    cats = rng.choice(A.CATS, N_CAT, replace=False)
    dogs = rng.choice(A.DOGS, N_DOG, replace=False)
    breeds = np.sort(np.concatenate([cats, dogs]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    other = (~m) & (d["split"] == 0)
    return {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]], "other_u8": d["images"][other]}


# ----------------------------------------------------------------------------------------------- torch target
class Student:
    def __init__(self, seed, device):
        torch = _torch()
        self.torch = torch
        g = torch.Generator().manual_seed(int(seed))
        p = {}
        for n, s in TGT_CONVS:
            fan = s[1] * 9
            p[n + "_w"] = torch.randn(*s, generator=g) * math.sqrt(2.0 / fan)
            p[n + "_b"] = torch.zeros(s[0])
        p["fc_w"] = torch.randn(NC, 64, generator=g) / 8.0
        p["fc_b"] = torch.zeros(NC)
        self.p = {k: v.to(device).requires_grad_() for k, v in p.items()}
        self.hint = torch.zeros(128, 64).to(device).requires_grad_()

    def feat(self, x):
        F = self.torch.nn.functional
        h = x
        for j, (n, _s) in enumerate(TGT_CONVS):
            h = F.relu(F.conv2d(h, self.p[n + "_w"], self.p[n + "_b"], padding=1))
            if j < 3:
                h = F.max_pool2d(h, 2)
        return h.mean((2, 3))

    def __call__(self, x):
        return self.feat(x) @ self.p["fc_w"].T + self.p["fc_b"]

    def params(self):
        return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in self.p.items()}


def src_logits_torch(T, X, bs=512, feats=False):
    torch = _torch()
    d = dev()
    net = A.plain_torch_net(T, d)
    out, fo = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)
            g = net.feat(x)
            out.append(net.head(g).cpu().numpy())
            fo.append(g.cpu().numpy())
    L = np.concatenate(out)
    return (L, np.concatenate(fo)) if feats else L


def augmented_pool(X, seed, copies=3, mix_frac=0.0):
    """Copy 0 = X; later copies: random flip + shift (edge pad 4), a fraction convex-mixed with another pool image."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    out = [X]
    n = len(X)
    for c in range(1, copies):
        Y = X.copy()
        fl = rng.random(n) < 0.5
        Y[fl] = Y[fl][..., ::-1]
        P = np.pad(Y, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="edge")
        for g in range(0, n, 256):
            i, j = rng.integers(0, 9, 2)
            Y[g:g + 256] = P[g:g + 256, :, i:i + IMG, j:j + IMG]
        if mix_frac:
            m = rng.random(n) < mix_frac
            lam = rng.random((int(m.sum()), 1, 1, 1)).astype(np.float32)
            Y[m] = lam * Y[m] + (1 - lam) * X[rng.integers(0, n, int(m.sum()))]
        out.append(Y)
    return np.concatenate(out)


def distill_cam(T, Xclean, cam, seed, steps=3000, bs=128, lr=3e-3, hint=0.0, apply_cam=True, log=None):
    """KL distillation: student input = h(x) (noise drawn once per pool item), teacher target = T(x).
    hint > 0 adds a FitNets-style feature loss ||W f_A(h(x)) - g_T(x)||^2 / 128 (W learned)."""
    torch = _torch()
    d = dev()
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    Xclean = np.clip(np.asarray(Xclean, np.float32), -A.PIX_MEAN / A.PIX_STD, (1 - A.PIX_MEAN) / A.PIX_STD)
    L, G = src_logits_torch(T, Xclean, feats=True)
    Pt = torch.softmax(torch.tensor(L), 1).to(d)
    Gt = torch.tensor(G).to(d)
    Xin = camera_input(Xclean, cam, np.random.default_rng(seed + 7)) if apply_cam else np.asarray(Xclean, np.float32)
    Xt = torch.tensor(Xin).to(d)
    st = Student(seed, d)
    ps = list(st.p.values()) + ([st.hint] if hint else [])
    opt = torch.optim.Adam(ps, lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for k in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        f = st.feat(Xt[b])
        lo = f @ st.p["fc_w"].T + st.p["fc_b"]
        loss = -(Pt[b] * torch.log_softmax(lo, 1)).sum(1).mean()
        if hint:
            loss = loss + hint * ((f @ st.hint.T - Gt[b]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if log and k % 1000 == 0:
            log(f"    step {k}/{steps} loss {float(loss):.4f}")
    out = st.params()
    del Xt, Pt, Gt
    return out


def invert_camera_approx(u8, cam):
    """Approximate inverse of the stated camera on camera images (no deblurring): undo the response curve, the gain
    and the colour cross-talk; returns standardised [N,3,64,64] photo estimates."""
    y = (np.asarray(u8, np.float64) / 255.0) ** (1.0 / np.asarray(cam["cam_gamma"], np.float64))
    y = y / float(cam["cam_gain"][0])
    y = y @ np.linalg.inv(np.asarray(cam["cam_mix"], np.float64)).T
    return ((np.clip(y, 0, 1) - A.PIX_MEAN) / A.PIX_STD).transpose(0, 3, 1, 2).astype(np.float32)


def shots_pool(shots_u8, cam, n, seed):
    """Heavy augmentation of the approximately inverted shots: random crops (scale 0.5-1) resized to 64, flips,
    colour jitter, pairwise mixup."""
    rng = np.random.default_rng(seed)
    X = invert_camera_approx(shots_u8, cam)
    out = np.empty((n, 3, IMG, IMG), np.float32)
    for i in range(n):
        x = X[rng.integers(len(X))]
        s = int(rng.integers(32, 65))
        r0, c0 = rng.integers(0, IMG - s + 1, 2)
        crop = x[:, r0:r0 + s, c0:c0 + s]
        idx = (np.arange(IMG) * s / IMG).astype(int)
        y = crop[:, idx][:, :, idx]
        if rng.random() < 0.5:
            y = y[:, :, ::-1]
        y = y * rng.uniform(0.85, 1.15, (3, 1, 1)) + rng.normal(0, 0.15, (3, 1, 1))
        out[i] = y
    m = rng.random(n) < 0.3
    lam = rng.random((int(m.sum()), 1, 1, 1)).astype(np.float32)
    out[m] = lam * out[m] + (1 - lam) * out[rng.integers(0, n, int(m.sum()))]
    return out
