"""Build-side machinery for the web8 cell w8_convert_patchmlp (torch, MPS when available; never imported by evaluate()).

Source: "RectDilAttnNet" CNN (BN folded; `_w6_edit_animals_net`) trained per instance on natural cat/dog photos
(64x64 RGB; hidden data `data_hunt/animals/animals.npz`) of a random subset of breeds; label = which of 8 breeds (4 cat + 4 dog breeds).
Target: a patch-MLP (no convolutions): the image is cut into 64 non-overlapping 8x8 patches (192 numbers each);
  t_p = relu(E v_p + P_p), u_p = relu(M t_p + m), g = mean_p u_p, z = relu(G g + gb), logits = O z + ob.
Oracle (privileged, PI rule, well-posed): KL distillation of the source into the target on the instance's hidden
training photos (inputs only; teacher soft labels; flip / shift augmentation); literal witness.
Data-free baselines: distillation on synthetic images (iid Gaussian, uniform, 1/f colour noise, dead leaves, colour
blobs, model-inversion dreams, mixture), long and short; a meta-learned route (see meta_*).
"""
from __future__ import annotations

import math

import numpy as np

from . import _w6_edit_animals_net as A

IMG, PS = 64, 8
NPATCH, PD = (IMG // PS) ** 2, 3 * PS * PS
DE, DM, DG = 128, 128, 128
NC = 8                             # classes = breeds (4 cat + 4 dog breeds per instance)
TGT_SHAPES = {"E": (DE, PD), "P": (NPATCH, DE), "M": (DM, DE), "m": (DM,), "G": (DG, DM), "gb": (DG,),
              "O": (NC, DG), "ob": (NC,)}
N_BREEDS = NC
SRC_EPOCHS = 30
DIST = dict(epochs=40, bs=128, lr=2e-3)
THREADS = 1


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def dev():
    return A.device()


# ----------------------------------------------------------------------------------------------- data
def make_data(seed):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    cats = rng.choice(A.CATS, NC // 2, replace=False)
    dogs = rng.choice(A.DOGS, NC - NC // 2, replace=False)
    breeds = np.sort(np.concatenate([cats, dogs]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    return {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]]}


# ----------------------------------------------------------------------------------------------- numpy target
def patches_np(X):
    """X [N,3,64,64] -> [N,64,192]; patch index p = 8*row + col; inside a patch: channel, then row, then column."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG // PS, PS, IMG // PS, PS)
    return X.transpose(0, 2, 4, 1, 3, 5).reshape(len(X), NPATCH, PD)


def tgt_logits_np(Q, X, batch=256):
    out = []
    for i in range(0, len(X), batch):
        V = patches_np(X[i:i + batch])
        t = np.maximum(V @ Q["E"].T.astype(np.float32) + Q["P"].astype(np.float32), 0)
        u = np.maximum(t @ Q["M"].T.astype(np.float32) + Q["m"].astype(np.float32), 0)
        g = u.mean(1)
        z = np.maximum(g @ Q["G"].T.astype(np.float32) + Q["gb"].astype(np.float32), 0)
        out.append(z @ Q["O"].T.astype(np.float32) + Q["ob"].astype(np.float32))
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- torch target
class Student:
    def __init__(self, seed, device):
        torch = _torch()
        self.torch = torch
        g = torch.Generator().manual_seed(int(seed))
        u = lambda *s, fan: ((torch.rand(*s, generator=g) * 2 - 1) / math.sqrt(fan))
        p = {"E": u(DE, PD, fan=PD), "P": u(NPATCH, DE, fan=PD) * 0.5, "M": u(DM, DE, fan=DE), "m": torch.zeros(DM),
             "G": u(DG, DM, fan=DM), "gb": torch.zeros(DG), "O": u(NC, DG, fan=DG), "ob": torch.zeros(NC)}
        self.p = {k: v.to(device).requires_grad_() for k, v in p.items()}

    def __call__(self, x):
        torch, p = self.torch, self.p
        n = x.shape[0]
        v = x.reshape(n, 3, IMG // PS, PS, IMG // PS, PS).permute(0, 2, 4, 1, 3, 5).reshape(n, NPATCH, PD)
        t = torch.relu(v @ p["E"].T + p["P"])
        u = torch.relu(t @ p["M"].T + p["m"])
        z = torch.relu(u.mean(1) @ p["G"].T + p["gb"])
        return z @ p["O"].T + p["ob"]

    def params(self):
        return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in self.p.items()}

    def load(self, Q):
        torch = self.torch
        with torch.no_grad():
            for k, v in self.p.items():
                v.copy_(torch.tensor(np.asarray(Q[k], np.float32)))


def augment(torch, x, gen):
    F = torch.nn.functional
    flip = torch.rand(len(x), generator=gen) < 0.5
    x = torch.where(flip.to(x.device)[:, None, None, None], x.flip(3), x)
    p = F.pad(x, (4, 4, 4, 4), mode="replicate")
    i, j = (int(v) for v in torch.randint(0, 9, (2,), generator=gen))
    return p[:, :, i:i + IMG, j:j + IMG]


def distill(T, X, seed, epochs=None, bs=None, lr=None, aug=True, steps=None, init=None, log=None):
    """KL distillation of source T (folded arrays) into a fresh Student on inputs X (float32 [N,3,64,64] standardised
    or a torch tensor), teacher evaluated on the same augmented batch."""
    torch = _torch()
    d = dev()
    epochs, bs, lr = epochs or DIST["epochs"], bs or DIST["bs"], lr or DIST["lr"]
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    net = A.plain_torch_net(T, d)
    Xt = X if isinstance(X, torch.Tensor) else torch.tensor(np.asarray(X, np.float32))
    Xt = Xt.to(d)
    st = Student(seed, d)
    if init is not None:
        st.load(init)
    opt = torch.optim.Adam(list(st.p.values()), lr)
    n = len(Xt)
    total = steps or epochs * max(1, n // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=total)
    for k in range(total):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        x = augment(torch, Xt[b], gen) if aug else Xt[b]
        with torch.no_grad():
            pt = torch.softmax(net(x), 1)
        loss = -(pt * torch.log_softmax(st(x), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if log and k % 2000 == 0:
            log(f"    step {k}/{total} loss {float(loss):.4f}")
    return st.params()


def augmented_pool(X, seed, copies=3, mix_frac=0.0):
    """Fixed augmented copies of X (numpy float32 [N,3,64,64]): copy 0 = X; others = random flip + shift (replicate
    padding), a fraction mix_frac of each later copy replaced by a convex mixture of two pool images."""
    rng = np.random.default_rng(seed)
    out = [np.asarray(X, np.float32)]
    n = len(X)
    for c in range(1, copies):
        Y = np.asarray(X, np.float32).copy()
        fl = rng.random(n) < 0.5
        Y[fl] = Y[fl][..., ::-1]
        P = np.pad(Y, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="edge")
        for g in range(0, n, 512):
            i, j = rng.integers(0, 9, 2)
            Y[g:g + 512] = P[g:g + 512, :, i:i + IMG, j:j + IMG]
        if mix_frac:
            m = rng.random(n) < mix_frac
            lam = rng.random((int(m.sum()), 1, 1, 1)).astype(np.float32)
            Y[m] = lam * Y[m] + (1 - lam) * np.asarray(X, np.float32)[rng.integers(0, n, int(m.sum()))]
        out.append(Y)
    return np.concatenate(out)


def distill_fixed(T, X, seed, steps=5000, bs=128, lr=2e-3, init=None):
    """KL distillation on a FIXED pool X with teacher probabilities computed once (fast)."""
    torch = _torch()
    d = dev()
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    Pt = torch.softmax(torch.tensor(src_logits_torch(T, X)), 1).to(d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = Student(seed, d)
    if init is not None:
        st.load(init)
    opt = torch.optim.Adam(list(st.p.values()), lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        loss = -(Pt[b] * torch.log_softmax(st(Xt[b]), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = st.params()
    del Xt, Pt
    return out


def src_logits_torch(T, X, bs=512):
    torch = _torch()
    d = dev()
    net = A.plain_torch_net(T, d)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- synthetic images
MEAN, STD = A.PIX_MEAN, A.PIX_STD


def _std(img01):
    return ((img01 - MEAN) / STD).transpose(2, 0, 1)


def pink(n, rng, alpha=1.0):
    fy = np.fft.fftfreq(IMG)[:, None]
    fx = np.fft.rfftfreq(IMG)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0 / IMG
    amp = 1.0 / f ** alpha
    out = np.empty((n, 3, IMG, IMG), np.float32)
    for i in range(n):
        ph = rng.standard_normal((3, IMG, IMG // 2 + 1)) + 1j * rng.standard_normal((3, IMG, IMG // 2 + 1))
        z = np.fft.irfft2(ph * amp, s=(IMG, IMG))
        z = (z - z.mean((1, 2), keepdims=True)) / (z.std((1, 2), keepdims=True) + 1e-9)
        c = rng.uniform(0.5, 0.95)
        mix = np.full((3, 3), c) + (1 - c) * np.eye(3)
        z = np.einsum("ij,jhw->ihw", np.linalg.cholesky(mix), z)
        out[i] = z * rng.uniform(0.6, 1.2) + rng.normal(0, 0.4, (3, 1, 1))
    return out


def deadleaves(n, rng):
    yy, xx = np.mgrid[0:IMG, 0:IMG]
    out = np.empty((n, 3, IMG, IMG), np.float32)
    for i in range(n):
        img = np.zeros((IMG, IMG, 3)) + rng.uniform(0, 1, 3)
        for _ in range(rng.integers(40, 120)):
            r = min(40.0, 2.0 / max(rng.uniform(0.0025, 1.0), 1e-3) ** 0.5)
            cy, cx = rng.uniform(-8, IMG + 8, 2)
            msk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            img[msk] = rng.uniform(0, 1, 3) * rng.uniform(0.3, 1.0) + rng.normal(0, 0.03, 3)
        out[i] = _std(np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1))
    return out


def blobs(n, rng):
    yy, xx = np.mgrid[0:IMG, 0:IMG].astype(np.float64)
    pal = np.array([[0.55, 0.40, 0.25], [0.5, 0.5, 0.5], [0.1, 0.1, 0.1], [0.9, 0.9, 0.88], [0.85, 0.55, 0.25],
                    [0.7, 0.6, 0.45]])
    bg = pink(n, rng)
    out = np.empty((n, 3, IMG, IMG), np.float32)
    for i in range(n):
        img = np.clip(bg[i].transpose(1, 2, 0) * 0.15 + rng.uniform(0.2, 0.8, 3), 0, 1)
        col = np.clip(pal[rng.integers(len(pal))] + rng.normal(0, 0.06, 3), 0, 1)
        cx, cy = rng.uniform(22, 42, 2)
        a, b = rng.uniform(12, 26), rng.uniform(12, 26)
        msk = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1
        tex = bg[(i + 1) % n, 0] * 0.08
        img[msk] = np.clip(col + tex[msk][:, None], 0, 1)
        for sgn in (-1, 1):
            ex, ey = cx + sgn * a * 0.6, cy - b * 0.8
            tri = (yy < ey + 6) & (yy > ey - 8) & (np.abs(xx - ex) < (yy - (ey - 8)) * 0.5)
            img[tri] = col
            ox, oy, r = cx + sgn * a * 0.35, cy - b * 0.15, rng.uniform(1.5, 3.5)
            img[(xx - ox) ** 2 + (yy - oy) ** 2 <= r * r] = rng.uniform(0, 0.25, 3)
        out[i] = _std(np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1))
    return out


def synthetic(kind, n, rng):
    if kind == "gauss":
        return rng.standard_normal((n, 3, IMG, IMG)).astype(np.float32)
    if kind == "uniform":
        return np.stack([_std(rng.uniform(0, 1, (IMG, IMG, 3))) for _ in range(n)]).astype(np.float32)
    return {"pink": pink, "deadleaves": deadleaves, "blobs": blobs}[kind](n, rng)


def dreams(T, n, seed, steps=150, lr=0.05, chunk=512):
    """Model inversion of the source from 1/f noise (classes in rotation) with TV + L2 priors, jitter and flips."""
    torch = _torch()
    F = torch.nn.functional
    d = dev()
    rng = np.random.default_rng(seed)
    net = A.plain_torch_net(T, d)
    outs = []
    for c0 in range(0, n, chunk):
        m = min(chunk, n - c0)
        x = torch.tensor(pink(m, rng) * 0.5).to(d).requires_grad_(True)
        tgt = torch.tensor((np.arange(m) + c0) % int(T["fc2_w"].shape[0])).to(d)
        opt = torch.optim.Adam([x], lr)
        g = torch.Generator().manual_seed(seed + c0)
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
        outs.append(x.detach().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def synthetic_pools(T, seed, n=4096, n_dream=2048):
    rng = np.random.default_rng(seed)
    pools = {k: synthetic(k, n, rng) for k in ("gauss", "uniform", "pink", "deadleaves", "blobs")}
    pools["dreams"] = dreams(T, n_dream, seed + 1)
    q = n // 4
    pools["mix"] = np.concatenate([pools["pink"][:q], pools["deadleaves"][:q], pools["blobs"][:q], pools["dreams"]])
    return pools


def agreement(T, Q, X):
    return float((src_logits_torch(T, X).argmax(1) == tgt_logits_np(Q, X).argmax(1)).mean())


# ----------------------------------------------------------------------------------------------- meta-learned route
META = dict(n_nets=50, n_imgs=2000, src_epochs=4, inner_steps=300, outer_lr=0.5)


def simulated_task(rng, n):
    """A self-made 2-class photo-like task: synthetic images (blobs / dead leaves / 1/f noise mixture), label = sign of a
    random linear rule on the mean colour of the central region and the left/right colour contrast (median split)."""
    k = n // 3
    X = np.concatenate([blobs(n - 2 * k, rng), deadleaves(k, rng), pink(k, rng)])
    c = X[:, :, 16:48, 16:48].mean((2, 3))
    lr_ = X[:, :, :, :32].mean((2, 3)) - X[:, :, :, 32:].mean((2, 3))
    f = np.concatenate([c, lr_], 1)
    s = f @ rng.standard_normal(6)
    y = (s > np.median(s)).astype(np.int64)
    p = rng.permutation(n)
    return X[p], y[p]


def meta_init(seed, log=print):
    """Reptile meta-initialisation of the patch-MLP over META['n_nets'] self-simulated sources (public architecture and
    training procedure, trained on self-made synthetic tasks), each converted on the synthetic 'mix' family."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    st = Student(seed, "cpu")
    theta = st.params()
    for i in range(META["n_nets"]):
        X, y = simulated_task(rng, META["n_imgs"])
        u8 = np.clip((X.transpose(0, 2, 3, 1) * STD + MEAN) * 255, 0, 255).astype(np.uint8)
        Ts = A.train_torch(u8, y, 2, int(rng.integers(1 << 30)), META["src_epochs"])
        pool = np.concatenate([X[:1000], synthetic("pink", 500, rng), synthetic("deadleaves", 500, rng)])
        new = distill(Ts, pool, int(rng.integers(1 << 30)), steps=META["inner_steps"], init=theta)
        theta = {k: theta[k] + META["outer_lr"] * (new[k] - theta[k]) for k in theta}
        if log and i % 10 == 0:
            log(f"  meta net {i}")
    return theta
