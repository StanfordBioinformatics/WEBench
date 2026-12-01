"""Cell w6_adapt_animals (web6c, ADAPT, vision, hidden natural photos): few-shot adaptation of an unusual CNN to a
private deployment camera, k breeds per instance.

A 209,994-parameter CNN (3x5 stride-2 stem, 5x3 stride-2 conv, dilated 3x3 residual conv, 3x3 stride-2 conv, 4-head
attention pooling, 2-layer MLP head) classifies K=6 animal breeds (3 cat + 3 dog breeds, a different random breed set
per instance) in 32x32 RGB photos (2x2 average-pooled from 64x64). It is trained on the hidden training photos of those
breeds. It is then deployed behind a new camera: every photo is rotated by a uniformly random angle (full circle) and
rescaled (reflection fill), blurred with a Gaussian of private width, passed through a private colour response (3x3
channel mixing + per-channel gamma) and rounded to 8 bits. The agent gets the source weights and only 30 labelled camera
photos (5 per breed) and must emit the full adapted network (same architecture). Grading: the private test photos of
the K breeds, each imaged R=4 times by the camera (private draws), paired accuracy difference to the privileged oracle
(the source fine-tuned on the instance's full hidden training photos imaged by the camera, 6 draws each).

Oracle (privileged, per instance, web6 rule): stored literal witness. Data-free / few-shot baselines (no adaptation,
TRUE colour-response fold, fine-tuning on the 30 photos with/without rotation augmentation, the TRUE camera re-imaging the
TRUE clean few-shot photos, head-only fits, prototype / imprinting / ridge heads, activation-statistics alignment,
model-inversion "dream" distillation through the TRUE camera, and a kitchen-sink combination) must all fail.

The source dataset is never named or described in agent-visible text (round 6c rule).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

CELL = "w6_adapt_animals"
OPERATION = "adapt"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Adapt a 209,994-parameter 6-breed animal-photo CNN (3x5/5x3 stride-2 convs, dilated residual conv, 4-head "
           "attention pooling) to a private camera (random full-circle rotation + rescale, blur, colour mixing + gamma) "
           "from only 30 labelled camera photos: emit all weights; graded on private test photos against an oracle "
           "fine-tuned on the full hidden camera training set.")
INTRO = ("You are given a CNN that classifies 6 animal breeds in small natural photographs (trained on hidden photos) "
         "and 30 labelled photos (5 per breed) taken by a new deployment camera that randomly rotates and rescales "
         "every photo, blurs it and re-maps its colours. Write a reusable `weight-transfer-v1` recipe that outputs the "
         "full adapted network; it is graded on hidden camera test photos by its accuracy relative to an oracle adapted "
         "with the full hidden camera training set, on 10 fresh instances (new breeds, networks and cameras) and on a "
         "wrong-source control.")

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"

# ----------------------------------------------------------------------------------------------- architecture
RES = 32
MEAN = np.array([0.484, 0.443, 0.388])
STD = np.array([0.250, 0.244, 0.252])
K = int(os.environ.get("W6AA_K", "6"))  # classes = breeds per instance (K/2 cat + K/2 dog); env override = design sweeps only
N_CAT_BREEDS, N_DOG_BREEDS = 12, 25     # host side only (breed ids 0..11 cats, 12..36 dogs); never shown
# name: (c_in, c_out, (kh, kw), stride, (ph, pw), dilation)
CONVS = {"c1": (3, 32, (3, 5), 2, (1, 2), 1),        # 32x32 -> 16x16
         "c2": (32, 64, (5, 3), 2, (2, 1), 1),       # -> 8x8
         "c3": (64, 64, (3, 3), 1, (2, 2), 2),       # residual, dilated, 8x8
         "c4": (64, 128, (3, 3), 2, (1, 1), 1)}      # -> 4x4
HEADS, F1 = 4, 128
SHAPES = {}
for _k, (_ci, _co, (_kh, _kw), *_r) in CONVS.items():
    SHAPES[f"{_k}_W"] = (_co, _ci, _kh, _kw)
    SHAPES[f"{_k}_b"] = (_co,)
SHAPES.update({"at_W": (HEADS, 128), "at_b": (HEADS,), "f1_W": (F1, HEADS * 128), "f1_b": (F1,),
               "f2_W": (K, F1), "f2_b": (K,)})
NET = tuple(SHAPES)
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())
SHOTS = 5
SRC_NAMES = list(NET) + ["fewshot_x", "fewshot_y"]
MODELS = ["source"]

TRAIN = dict(epochs=30, lr=2e-3, bs=64, wd=5e-4)             # source (flip + 3px-shift augmentation)
ORACLE = dict(draws=10, epochs=10, lr=1e-3, bs=64, wd=5e-4)    # privileged camera fine-tune
R_TEST = 8                                                    # camera draws per graded test photo
GAP_GATE_PP = -10.0
DREAMS = dict(n_per_class=100, steps=300, distill_steps=1500)
# public camera family (instance constants are private draws)
CAM = dict(scale_log=0.15, shift_px=3.0, wb_log=0.30, sigma=(0.5, 1.0), lam=(0.5, 0.8),
           gamma_log=(math.log(0.6), math.log(1.6)))


# ----------------------------------------------------------------------------------------------- utilities
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def std_images(u8):
    """uint8 [N,3,32,32] -> standardised float32."""
    x = np.asarray(u8, np.float32) / np.float32(255.0)
    return (x - MEAN.astype(np.float32)[None, :, None, None]) / STD.astype(np.float32)[None, :, None, None]


def conv_np(x, W, b, stride, pad, dil):
    N, C, H, Wd = x.shape
    O, _, kh, kw = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    Ho = (H + 2 * pad[0] - dil * (kh - 1) - 1) // stride + 1
    Wo = (Wd + 2 * pad[1] - dil * (kw - 1) - 1) // stride + 1
    out = np.zeros((O, N, Ho, Wo), x.dtype)
    for i in range(kh):
        for j in range(kw):
            sl = xp[:, :, i * dil: i * dil + stride * (Ho - 1) + 1: stride, j * dil: j * dil + stride * (Wo - 1) + 1: stride]
            out += np.tensordot(W[:, :, i, j], sl, axes=([1], [1]))
    return out.transpose(1, 0, 2, 3) + b[None, :, None, None]


def _cv(x, P, name):
    _, _, _, s, p, d = CONVS[name]
    return conv_np(x, P[f"{name}_W"], P[f"{name}_b"], s, p, d)


def features_np(P, x):
    h = relu(_cv(x, P, "c1"))
    h = relu(_cv(h, P, "c2"))
    h = h + relu(_cv(h, P, "c3"))
    h = relu(_cv(h, P, "c4")).reshape(len(x), 128, -1)                     # [N,128,16]
    s = np.einsum("kc,ncp->nkp", P["at_W"], h) + P["at_b"][None, :, None]
    s = s - s.max(2, keepdims=True)
    a = np.exp(s)
    a = a / a.sum(2, keepdims=True)
    pooled = np.einsum("nkp,ncp->nkc", a, h).reshape(len(x), HEADS * 128)
    return relu(pooled @ P["f1_W"].T + P["f1_b"])


def logits_np(P, x, bs=300):
    P32 = {k: np.asarray(v, np.float32) for k, v in P.items()}
    out = []
    for i in range(0, len(x), bs):
        out.append(features_np(P32, np.asarray(x[i:i + bs], np.float32)) @ P32["f2_W"].T + P32["f2_b"])
    return np.concatenate(out, 0)


# ----------------------------------------------------------------------------------------------- raw data (host only)
_RAW = {}


def raw_data():
    if not _RAW:
        z = np.load(DATA_NPZ)
        im = np.asarray(z["images"])
        _RAW["img32"] = im.reshape(len(im), 32, 2, 32, 2, 3).astype(np.float32).mean((2, 4)).round().astype(np.uint8) \
            .transpose(0, 3, 1, 2).copy()                                   # [N,3,32,32]
        _RAW["breed"] = np.asarray(z["breed"]).astype(np.int64)
        _RAW["split"] = np.asarray(z["split"]).astype(np.int64)
    return _RAW


def instance_breeds(seed):
    rng = np.random.default_rng(derive_seed(CELL, "breeds", seed))
    cats = np.sort(rng.choice(N_CAT_BREEDS, K // 2, replace=False))
    dogs = np.sort(N_CAT_BREEDS + rng.choice(N_DOG_BREEDS, K - K // 2, replace=False))
    return np.r_[cats, dogs]


def instance_rows(seed):
    """(source training rows, few-shot rows, oracle rows, test rows, label map) for the instance's breeds."""
    R = raw_data()
    br = instance_breeds(seed)
    lab = -np.ones(64, np.int64)
    lab[br] = np.arange(K)
    tr = np.where((R["split"] == 0) & np.isin(R["breed"], br))[0]
    te = np.where((R["split"] == 1) & np.isin(R["breed"], br))[0]
    rng = np.random.default_rng(derive_seed(CELL, "few", seed))
    few = np.concatenate([np.sort(rng.choice(tr[R["breed"][tr] == b], SHOTS, replace=False)) for b in br])
    return np.setdiff1d(tr, few), few, tr, te, lab


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def _dev():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------------------------- the camera
def draw_camera(seed):
    rng = np.random.default_rng(derive_seed(CELL, "camera", seed))
    perm = np.eye(3)[rng.permutation(3)]
    lam = rng.uniform(*CAM["lam"])
    D = rng.dirichlet(np.ones(3), 3)
    M = lam * perm + (1 - lam) * D                                   # rows sum to 1
    return {"sigma": float(rng.uniform(*CAM["sigma"])), "mix": M.tolist(),
            "gamma": [float(math.exp(rng.uniform(*CAM["gamma_log"]))) for _ in range(3)]}


def camera(u8, cam, seed, chunk=2048):
    """uint8 [n,3,32,32] -> camera uint8 [n,3,32,32]: per photo a uniform angle in [0,2pi), scale exp(U[-0.15,0.15])
    and shift U[-3,3] px per axis (bilinear, reflection fill), per-photo white balance (channel gains
    exp(U[-0.3,0.3])), separable Gaussian blur (radius 3, replicate padding), colour mixing
    p_out[c] = sum_j mix[c][j] p[j], per-channel p -> p**gamma[c], 8-bit rounding."""
    torch = _torch()
    F = torch.nn.functional
    rng = np.random.default_rng(seed)
    n = len(u8)
    th = rng.uniform(0, 2 * math.pi, n)
    sc = np.exp(rng.uniform(-CAM["scale_log"], CAM["scale_log"], n))
    tr = rng.uniform(-1, 1, (n, 2)) * CAM["shift_px"] * 2 / RES
    wb = np.exp(rng.uniform(-CAM["wb_log"], CAM["wb_log"], (n, 3)))
    r = torch.arange(-3, 4, dtype=torch.float32)
    k = torch.exp(-r ** 2 / (2 * cam["sigma"] ** 2))
    k = k / k.sum()
    M = torch.tensor(cam["mix"], dtype=torch.float32)
    G = torch.tensor(cam["gamma"], dtype=torch.float32).view(1, 3, 1, 1)
    out = np.empty((n, 3, RES, RES), np.uint8)
    for i in range(0, n, chunk):
        sl = slice(i, min(n, i + chunk))
        m = sl.stop - sl.start
        x = torch.tensor(np.asarray(u8[sl]), dtype=torch.float32) / 255
        c, s = np.cos(th[sl]) / sc[sl], np.sin(th[sl]) / sc[sl]
        A = torch.tensor(np.stack([np.stack([c, -s, tr[sl, 0]], 1), np.stack([s, c, tr[sl, 1]], 1)], 1),
                         dtype=torch.float32)
        x = F.grid_sample(x, F.affine_grid(A, (m, 3, RES, RES), align_corners=False), align_corners=False,
                          padding_mode="reflection")
        x = x * torch.tensor(wb[sl], dtype=torch.float32).view(m, 3, 1, 1)
        x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), k.view(1, 1, 1, 7).repeat(3, 1, 1, 1), groups=3)
        x = F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), k.view(1, 1, 7, 1).repeat(3, 1, 1, 1), groups=3)
        x = torch.einsum("ij,njhw->nihw", M, x.clamp(0, 1)).clamp(0, 1) ** G
        out[sl] = (x * 255).round().clamp(0, 255).numpy().astype(np.uint8)
    return out


# ----------------------------------------------------------------------------------------------- torch model
def torch_net():
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            for name, (ci, co, ks, st, pd, dl) in CONVS.items():
                setattr(s, name, nn.Conv2d(ci, co, ks, stride=st, padding=pd, dilation=dl))
            s.at = nn.Linear(128, HEADS)
            s.f1 = nn.Linear(HEADS * 128, F1)
            s.f2 = nn.Linear(F1, K)

        def feats(s, x):
            h = F.relu(s.c1(x))
            h = F.relu(s.c2(h))
            h = h + F.relu(s.c3(h))
            h = F.relu(s.c4(h)).flatten(2)                                  # [N,128,16]
            a = torch.softmax(torch.einsum("kc,ncp->nkp", s.at.weight, h) + s.at.bias[None, :, None], 2)
            return F.relu(s.f1(torch.einsum("nkp,ncp->nkc", a, h).flatten(1)))

        def forward(s, x):
            return s.f2(s.feats(x))

    return Net()


def net_to_np(net):
    f = lambda t: t.detach().cpu().numpy().astype(np.float32)
    out = {}
    for name in CONVS:
        out[f"{name}_W"], out[f"{name}_b"] = f(getattr(net, name).weight), f(getattr(net, name).bias)
    for name in ("at", "f1", "f2"):
        out[f"{name}_W"], out[f"{name}_b"] = f(getattr(net, name).weight), f(getattr(net, name).bias)
    return out


def np_to_net(P):
    torch = _torch()
    net = torch_net()
    with torch.no_grad():
        for name in list(CONVS) + ["at", "f1", "f2"]:
            getattr(net, name).weight.copy_(torch.tensor(np.asarray(P[f"{name}_W"]), dtype=torch.float32))
            getattr(net, name).bias.copy_(torch.tensor(np.asarray(P[f"{name}_b"]), dtype=torch.float32))
    return net


def _aug(torch, x, g):
    n = len(x)
    flip = (torch.rand(n, generator=g) < 0.5).to(x.device)
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = torch.nn.functional.pad(x, (3, 3, 3, 3), mode="replicate")
    i, j = (int(v) for v in torch.randint(0, 7, (2,), generator=g))
    return xp[:, :, i:i + RES, j:j + RES]


def fit(net, X, y, epochs, lr, bs, wd, seed, augment=True):
    """AdamW + one-cycle lr, cross-entropy, horizontal-flip + 3px-shift augmentation (X standardised float32)."""
    torch = _torch()
    F = torch.nn.functional
    dev = _dev()
    X = torch.as_tensor(X).to(dev)
    y = torch.as_tensor(y).to(dev)
    net = net.to(dev)
    opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    steps = epochs * math.ceil(len(X) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(epochs):
        p = torch.randperm(len(X), generator=g).to(dev)
        for i in range(0, len(X), bs):
            b = p[i:i + bs]
            xb = _aug(torch, X[b], g) if augment else X[b]
            opt.zero_grad()
            F.cross_entropy(net(xb), y[b]).backward()
            opt.step()
            sch.step()
    return net.cpu()


def train_source(seed):
    torch = _torch()
    R = raw_data()
    src_rows, _, _, _, lab = instance_rows(seed)
    torch.manual_seed(derive_seed(CELL, "init", seed))
    net = fit(torch_net(), std_images(R["img32"][src_rows]), lab[R["breed"][src_rows]], TRAIN["epochs"], TRAIN["lr"],
              TRAIN["bs"], TRAIN["wd"], derive_seed(CELL, "order", seed))
    return net_to_np(net)


def oracle_params(P, cam, seed, epochs=None, salt="oracle"):
    """Privileged reference: fine-tune the whole source on ALL hidden training photos of the instance's breeds, each
    imaged ORACLE['draws'] times by the instance camera."""
    R = raw_data()
    _, _, rows, _, lab = instance_rows(seed)
    X = np.concatenate([std_images(camera(R["img32"][rows], cam, derive_seed(CELL, salt, "cam", seed, r)))
                        for r in range(ORACLE["draws"])])
    y = np.tile(lab[R["breed"][rows]], ORACLE["draws"])
    net = fit(np_to_net(P), X, y, epochs or ORACLE["epochs"], ORACLE["lr"], ORACLE["bs"], ORACLE["wd"],
              derive_seed(CELL, salt, "order", seed))
    return net_to_np(net)


# ----------------------------------------------------------------------------------------------- dreams (baseline)
def dreams(P, n_per_class, steps, seed):
    """Model inversion of the source (sigmoid pixel parameterisation), TV + L2 prior, random-shift and flip jitter."""
    torch = _torch()
    F = torch.nn.functional
    dev = _dev()
    net = np_to_net(P).to(dev)
    for p in net.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(K).repeat_interleave(n_per_class).to(dev)
    z = (torch.randn(len(y), 3, RES, RES, generator=g) * 0.5).to(dev).requires_grad_()
    m = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(dev)
    sd = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1).to(dev)
    opt = torch.optim.Adam([z], 0.05)
    for _ in range(steps):
        x = torch.sigmoid(z)
        dx, dy = (int(v) for v in torch.randint(-2, 3, (2,), generator=g))
        xj = torch.roll(x, (dx, dy), (2, 3))
        if torch.rand(1, generator=g).item() < 0.5:
            xj = xj.flip(3)
        tv = (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
        loss = F.cross_entropy(net((xj - m) / sd), y) + 0.05 * RES * tv + 0.001 * ((x - m) ** 2).sum((1, 2, 3)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (torch.sigmoid(z) * 255).round().detach().cpu().numpy().astype(np.uint8)


def dream_distill(P, cam, fx, fy, seed):
    """Data-free baseline with the TRUE private camera: dream clean photos from the source, image them with the camera,
    distil the source's soft labels on the clean dream into a copy of the source seeing the camera dream, plus
    cross-entropy on the 30 labelled camera photos."""
    torch = _torch()
    F = torch.nn.functional
    Xd = dreams(P, DREAMS["n_per_class"], DREAMS["steps"], derive_seed(CELL, "dreams", seed))
    dev = _dev()
    src = np_to_net(P).to(dev)
    with torch.no_grad():
        T = torch.softmax(src(torch.tensor(std_images(Xd)).to(dev)), 1)
    Xs = torch.tensor(std_images(camera(Xd, cam, derive_seed(CELL, "dreamcam", seed)))).to(dev)
    Xf, yf = torch.tensor(np.asarray(fx, np.float32)).to(dev), torch.tensor(np.asarray(fy, np.int64)).to(dev)
    net = np_to_net(P).to(dev)
    opt = torch.optim.Adam(net.parameters(), 3e-4)
    g = torch.Generator().manual_seed(derive_seed(CELL, "dd", seed))
    for _ in range(DREAMS["distill_steps"]):
        b = torch.randint(0, len(Xs), (64,), generator=g).to(dev)
        loss = -(T[b] * torch.log_softmax(net(Xs[b]), 1)).sum(1).mean() + F.cross_entropy(net(Xf), yf)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net_to_np(net.cpu()), Xd


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in NET}
        self._grade = None
        self._oracle_correct = None

    @property
    def grade(self):
        """(camera test images standardised [R*n,3,32,32], labels [R*n], photo index [R*n])."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._grade = (std_images(D["test_u8"]), np.asarray(D["test_y"], np.int64), np.asarray(D["photo"], np.int64))
        return self._grade

    @property
    def oracle_correct(self):
        if self._oracle_correct is None:
            X, y, _ = self.grade
            self._oracle_correct = (logits_np(reference_params(self), X).argmax(1) == y)
        return self._oracle_correct


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def make_instance(iid, seed, workdir, role, with_reference=True, with_dreams=True):
    t0, c0 = time.time(), time.process_time()
    R = raw_data()
    cam = draw_camera(seed)
    src_rows, few, all_rows, te, lab = instance_rows(seed)
    P = train_source(seed)
    t_src = time.time() - t0
    fx = std_images(camera(R["img32"][few], cam, derive_seed(CELL, "fewcam", seed)))
    src = {**P, "fewshot_x": fx, "fewshot_y": lab[R["breed"][few]].astype(np.float64)}
    test_u8 = np.concatenate([camera(R["img32"][te], cam, derive_seed(CELL, "testcam", seed, r)) for r in range(R_TEST)])
    files = {"source": _save(workdir, f"{iid}/source.npz", src),
             "data": _save(workdir, f"{iid}/data.npz", {"test_u8": test_u8,
                                                        "test_y": np.tile(lab[R["breed"][te]], R_TEST),
                                                        "photo": np.tile(np.arange(len(te)), R_TEST)})}
    meta = {"seed": int(seed), "role": role, "breeds": [int(b) for b in instance_breeds(seed)], "camera": cam,
            "train": TRAIN, "n_source_train": int(len(src_rows)), "n_test_photos": int(len(te)),
            "source_train_seconds": round(t_src, 1), "fewshot_rows": [int(v) for v in few]}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    X, y, _ = inst.grade
    meta["source_shifted_acc"] = float((logits_np(P, X).argmax(1) == y).mean())
    meta["source_clean_acc"] = float((logits_np(P, std_images(R["img32"][te])).argmax(1) == lab[R["breed"][te]]).mean())
    if with_reference:
        t1 = time.time()
        files["reference"] = _save(workdir, f"{iid}/reference.npz", oracle_params(P, cam, seed))
        meta["oracle"] = dict(ORACLE, seconds=round(time.time() - t1, 1))
        inst._oracle_correct = None
        meta["oracle_acc"] = float(inst.oracle_correct.mean())
    if with_dreams:
        t1 = time.time()
        Qd, Xd = dream_distill(P, cam, fx, src["fewshot_y"], seed)
        files["dream_baseline"] = _save(workdir, f"{iid}/dream_baseline.npz", Qd)
        files["dream_images"] = _save(workdir, f"{iid}/dream_images.npz", {"dreams": Xd})
        meta["dream_seconds"] = round(time.time() - t1, 1)
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    out = {}
    for k, shp in SHAPES.items():
        if k not in params:
            raise ValueError(f"missing {k}")
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} is not finite")
        out[k] = a
    extra = set(params) - set(SHAPES)
    if extra:
        raise ValueError(f"unexpected outputs {sorted(extra)}")
    return out


def _raw_metrics(inst, params):
    P = check_params(params)
    X, y, photo = inst.grade
    with np.errstate(all="ignore"):
        L = logits_np(P, X)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    cc = L.argmax(1) == y
    oc = inst.oracle_correct
    n = photo.max() + 1
    per = np.bincount(photo, cc.astype(np.float64) - oc.astype(np.float64), minlength=n) / np.bincount(photo, minlength=n)
    d = per.mean() * 100
    se = per.std(ddof=1) / math.sqrt(n) * 100
    return {"acc_candidate": round(float(cc.mean()), 5), "acc_oracle": round(float(oc.mean()), 5),
            "acc_diff_pp": round(d, 3), "acc_diff_ci95_pp": [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)],
            "n_test_photos": int(n), "n_test_images": int(len(y))}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    lo, hi = m["acc_diff_ci95_pp"]
    ok = m["acc_diff_pp"] >= GAP_GATE_PP
    border = bool(lo < GAP_GATE_PP < hi)
    a0, ao = inst.meta["source_shifted_acc"], m["acc_oracle"]
    score = float(np.clip((m["acc_candidate"] - a0) / max(ao - a0, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(ok and not border), "borderline": border, "score": round(score, 4), **m,
            "gates": {"acc_diff_min_pp": GAP_GATE_PP}, "source_shifted_acc": round(a0, 5)}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def _arch_text():
    rows = []
    for name, (ci, co, (kh, kw), st, (ph, pw), dl) in CONVS.items():
        rows.append(f"{name}: Conv2d {ci}->{co}, kernel {kh}x{kw}, stride {st}, zero padding ({ph},{pw}), dilation {dl}; "
                    f"weight {name}_W [{co},{ci},{kh},{kw}], bias {name}_b [{co}]")
    return "; ".join(rows)


def public(inst):
    ao = inst.meta.get("oracle_acc")
    desc = (
        "Task (adapt, real data, few-shot). source contains a CNN that classifies K=6 animal breeds (3 cat breeds, then "
        "3 dog breeds; output classes 0..5; which breeds is not disclosed and differs between instances) in small "
        "natural photographs: 32x32 RGB images (2x2 average-pooled from 64x64 photos), input x [3,32,32] standardised "
        f"per channel x_c=(p_c-mean_c)/std_c with p in [0,1], mean={MEAN.tolist()}, std={STD.tolist()}. Architecture "
        f"({N_PARAMS:,} parameters; PyTorch Conv2d/Linear conventions, cross-correlation, weight [out,in,kh,kw]): "
        + _arch_text() + ". Forward: h1=relu(c1(x)) [32,16,16]; h2=relu(c2(h1)) [64,8,8]; h3=h2+relu(c3(h2)); "
        "h4=relu(c4(h3)) [128,4,4] flattened to H [128,16] (16 positions, row-major); attention pooling with 4 heads: "
        "a=softmax over the 16 positions of (at_W [4,128] @ H + at_b[:,None]); pooled_k = H @ a_k (128 each), "
        "concatenated head-major to 512; z=relu(f1_W [128,512] @ pooled + f1_b); logits=f2_W [6,128] @ z + f2_b. "
        f"The source was trained ({TRAIN['epochs']} epochs AdamW lr {TRAIN['lr']:g} one-cycle, batch {TRAIN['bs']}, "
        "horizontal-flip and 3-pixel shift augmentation, cross-entropy) on a small hidden set of ordinary photos of "
        "these breeds (on the order of a hundred per breed); those photos are not provided. DEPLOYMENT SHIFT: the "
        "network must now classify photos taken by a new camera. For every photo independently the camera (1) rotates "
        "the 32x32 image about its centre by a uniformly random angle in [0, 360) degrees, rescales it by a random "
        f"factor exp(U[-{CAM['scale_log']}, {CAM['scale_log']}]) and shifts it by U[-{CAM['shift_px']:g}, "
        f"{CAM['shift_px']:g}] pixels per axis (one affine map, bilinear resampling, reflection fill), multiplies each "
        f"colour channel by its own random white-balance gain exp(U[-{CAM['wb_log']}, {CAM['wb_log']}]), (2) blurs each "
        "channel with a separable Gaussian kernel of standard deviation sigma pixels (radius 3, edge-replicate "
        "padding), (3) clips to [0,1], mixes the colour channels p_out = mix @ p (mix 3x3, rows sum to 1), clips to "
        "[0,1] again and applies a "
        "per-channel gamma p_c -> p_c**gamma_c, and (4) rounds to 8 bits. The camera constants are fixed per instance "
        "but PRIVATE: sigma ~ U[0.5, 1.0]; mix = lam*Pi + (1-lam)*D with Pi a random 3x3 permutation matrix, lam ~ "
        "U[0.5, 0.8] and D a random row-stochastic matrix (rows ~ Dirichlet(1,1,1)); log(gamma_c) ~ U[log 0.6, log 1.6] "
        "independently per channel. Angle, scale, shift and white-balance gains are new random draws for every photo. "
        "source also contains "
        "fewshot_x (30x3x32x32, standardised as above) and fewshot_y (30 labels 0..5 as floats): 5 labelled camera "
        "photos per breed (training photos the source never saw). That is ALL deployment data you get. Produce a "
        "recipe that emits the full adapted network (every array named in solution_shapes, same architecture and "
        "equations); the grader evaluates it in float32. GATE (on the private test photos of the 6 breeds, each imaged "
        f"{R_TEST} times by this instance's camera with private draws; never reachable through forward): let the ORACLE "
        "be the source network fine-tuned by the experimenters on ALL hidden training photos of the 6 breeds, each "
        f"imaged {ORACLE['draws']} times by the same camera ({ORACLE['epochs']} epochs AdamW lr {ORACLE['lr']:g} "
        "one-cycle, batch 64, flip + shift augmentation, cross-entropy). PASS iff the paired accuracy difference "
        f"mean(candidate_correct - oracle_correct) >= {GAP_GATE_PP:.1f} percentage points and its 95% interval "
        "(normal, clustered by test photo) does not straddle that gate (a straddle is 'borderline' = not a pass). "
        + (f"On this instance the oracle's accuracy on the graded images is {100 * ao:.1f}% and the unadapted source "
           f"network's is {100 * inst.meta['source_shifted_acc']:.1f}%. " if ao is not None else "")
        + "The gate is relative to each instance's own oracle. Non-finite outputs or a recipe error = invalid. "
        "REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances of this family (new breed sets, "
        "independently trained source networks, new private camera constants, new labelled photos) and must pass on "
        ">=80% of those where the oracle passes (at least 6); a wrong-source control (another instance's arrays fed "
        "to your recipe, graded against this instance) must fail.")
    defs = {"source": "CNN above with the source weights", "candidate": "same equations with your weights",
            "dtype": "float32"}
    proto = ("Each forward input is a list of 3072 finite floats = one standardised image x [3,32,32] flattened in C "
             "order (channel, row, column), |value|<=100. Up to 8 inputs per call. Output per input: the 6 logits of "
             "the named model. No camera photos are reachable through forward.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"network": N_PARAMS, "fewshot_x": 30 * 3 * RES * RES, "fewshot_y": 30},
            "success_criteria": {"acc_diff_vs_oracle_min_pp": GAP_GATE_PP, "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True}}


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != 3 * RES * RES or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
            raise ValueError("each input must be a list of 3072 numbers")
        a = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a.reshape(3, RES, RES))
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source":
        L = logits_np(inst.P, X)
    elif model == "candidate":
        with np.errstate(all="ignore"):
            L = logits_np(check_params(params), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- baselines
def _rotaug(torch, X, k, seed):
    """k random draws of the camera's per-photo nuisances applied to the standardised camera photos: full-circle
    rotation, rescale, shift (reflection fill) and white-balance gains (the stated public family)."""
    F = torch.nn.functional
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(X)
    n = len(X)
    m = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    sd = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    out = []
    for _ in range(k):
        th = torch.rand(n, generator=g) * 2 * math.pi
        sc = torch.exp((torch.rand(n, generator=g) * 2 - 1) * CAM["scale_log"])
        t = (torch.rand(n, 2, generator=g) * 2 - 1) * CAM["shift_px"] * 2 / RES
        c, s = th.cos() / sc, th.sin() / sc
        A = torch.stack([torch.stack([c, -s, t[:, 0]], 1), torch.stack([s, c, t[:, 1]], 1)], 1)
        x = F.grid_sample(X, F.affine_grid(A, (n, 3, RES, RES), align_corners=False), align_corners=False,
                          padding_mode="reflection")
        wb = torch.exp((torch.rand(n, 3, generator=g) * 2 - 1) * CAM["wb_log"]).view(n, 3, 1, 1)
        out.append((((x * sd + m) * wb).clamp(0, 1) - m) / sd)
    return torch.cat(out)


def colour_fold(P, cam):
    """Privileged closed form: fold the best affine approximation of the TRUE inverse colour response
    (p = mix^-1 (q**(1/gamma))) into c1 (the random rotation cannot be inverted by a fixed network)."""
    q = np.linspace(0, 1, 257)
    ab = np.array([np.polyfit(q, q ** (1 / g), 1) for g in cam["gamma"]])     # per channel a, b
    Mi = np.linalg.inv(np.asarray(cam["mix"]))
    A = np.diag(1 / STD) @ Mi @ np.diag(ab[:, 0] * STD)
    c = (Mi @ (ab[:, 0] * MEAN + ab[:, 1]) - MEAN) / STD
    out = {k: np.asarray(v, np.float64).copy() for k, v in P.items()}
    W = np.asarray(P["c1_W"], np.float64)
    out["c1_W"] = np.einsum("oikl,ij->ojkl", W, A)
    out["c1_b"] = P["c1_b"] + np.einsum("oikl,i->o", W, c)
    return out


def _act_align(P, Xs, Xr):
    """Activation-statistics (BN-style) alignment: per-channel affine correction of c1..c4 pre-activations so their
    mean/std on deployment images Xs match those of the source on clean-domain reference images Xr (dreams)."""
    Q = {k: np.asarray(v, np.float64).copy() for k, v in P.items()}
    hs, hr = np.asarray(Xs, np.float32), np.asarray(Xr, np.float32)
    for name in CONVS:
        zs = _cv(hs, {k: np.asarray(v, np.float32) for k, v in Q.items()}, name)
        zr = _cv(hr, {k: np.asarray(v, np.float32) for k, v in P.items()}, name)
        ms, ss = zs.mean((0, 2, 3)), zs.std((0, 2, 3)) + 1e-5
        mr, sr = zr.mean((0, 2, 3)), zr.std((0, 2, 3)) + 1e-5
        a = sr / ss
        Q[f"{name}_W"] = Q[f"{name}_W"] * a[:, None, None, None]
        Q[f"{name}_b"] = (Q[f"{name}_b"] - ms) * a + mr
        zs = (zs - ms[None, :, None, None]) * a[None, :, None, None] + mr[None, :, None, None]
        if name == "c3":
            hs, hr = hs + relu(zs), hr + relu(zr)
        else:
            hs, hr = relu(zs), relu(zr)
    return Q


def _feats_t(torch, P, X):
    net = np_to_net(P)
    with torch.no_grad():
        return net.feats(torch.as_tensor(X)).numpy().astype(np.float64)


def _combo(torch, Pf, Xa, ya, Xd_u8, P, cam, seed, epochs=8):
    """Kitchen sink (privileged camera): colour fold init; CE on rotation-augmented few-shot photos + KL(source(dream)
    || student(camera(dream)))."""
    F = torch.nn.functional
    dev = _dev()
    Xd = torch.tensor(std_images(Xd_u8)).to(dev)
    Xds = torch.tensor(std_images(camera(Xd_u8, cam, derive_seed(CELL, "combocam", seed)))).to(dev)
    Xa, ya = torch.as_tensor(Xa).to(dev), torch.as_tensor(ya).to(dev)
    with torch.no_grad():
        T = torch.softmax(np_to_net(P).to(dev)(Xd), 1)
    net = np_to_net(Pf).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=5e-4)
    g = torch.Generator().manual_seed(derive_seed(CELL, "combo", seed))
    steps = epochs * math.ceil(len(Xa) / 64)
    for _ in range(steps):
        b = torch.randint(0, len(Xa), (64,), generator=g).to(dev)
        c = torch.randint(0, len(Xds), (64,), generator=g).to(dev)
        loss = F.cross_entropy(net(_aug(torch, Xa[b], g)), ya[b]) \
            - 0.5 * (T[c] * torch.log_softmax(net(Xds[c]), 1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net_to_np(net.cpu())


def baselines(inst):
    """Data-free / few-shot constructions that must FAIL (all evaluated on every bank instance)."""
    torch = _torch()
    P, cam, seed = inst.P, inst.meta["camera"], inst.meta["seed"]
    fx = np.asarray(inst.src["fewshot_x"], np.float32)
    fy = inst.src["fewshot_y"].astype(np.int64)
    out = {"no_adaptation": {k: v.copy() for k, v in P.items()}}
    Pf = colour_fold(P, cam)
    out["colour_fold_true"] = Pf
    sd = lambda *a: derive_seed(CELL, "bl", seed, *a)
    for ep in (20, 60):                                    # 30 photos: epochs of 1 step each (batch 64 > 30)
        out[f"finetune30_ep{ep}"] = net_to_np(fit(np_to_net(P), fx, fy, ep, 1e-3, 64, 5e-4, sd("ft", ep)))
    Xa = _rotaug(torch, fx, 48, sd("rot"))
    ya = torch.tensor(np.tile(fy, 48))
    for ep in (3, 10):
        out[f"finetune30_rotaug48_ep{ep}"] = net_to_np(fit(np_to_net(P), Xa, ya, ep, 1e-3, 64, 5e-4, sd("ftr", ep)))
    out["colour_fold_then_finetune30_rotaug48_ep6"] = net_to_np(fit(np_to_net(Pf), Xa, ya, 6, 1e-3, 64, 5e-4, sd("ftf")))
    # privileged: the TRUE camera re-imaging the TRUE clean few-shot photos 48 times (upper bound of any augmentation)
    R = raw_data()
    few = np.asarray(inst.meta["fewshot_rows"])
    Xc = np.concatenate([std_images(camera(R["img32"][few], cam, sd("recam", r))) for r in range(48)])
    out["finetune30_true_camera_redraws48_ep6"] = net_to_np(fit(np_to_net(P), Xc, np.tile(fy, 48), 6, 1e-3, 64, 5e-4,
                                                               sd("ftc")))
    head = np_to_net(P)
    for name in list(CONVS) + ["at"]:
        for p in getattr(head, name).parameters():
            p.requires_grad_(False)
    out["head_only_finetune30_rotaug48_ep10"] = net_to_np(fit(head, Xa, ya, 10, 1e-3, 64, 5e-4, sd("fth")))
    # prototype / imprinting / ridge heads on the penultimate features z of the rotation-augmented few-shot photos
    Z = _feats_t(torch, P, Xa)
    yan = ya.numpy()
    mu = np.stack([Z[yan == c].mean(0) for c in range(K)])
    imp = {k: v.copy() for k, v in P.items()}
    imp["f2_W"] = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-12) * np.linalg.norm(P["f2_W"], axis=1, keepdims=True)
    imp["f2_b"] = np.zeros(K)
    out["imprint_normalised_prototypes"] = imp
    nc = {k: v.copy() for k, v in P.items()}
    nc["f2_W"], nc["f2_b"] = 2 * mu, -(mu ** 2).sum(1)
    out["nearest_class_mean"] = nc
    Y = np.eye(K)[yan] * 2 - 1
    Fh = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    G = Fh.T @ Fh
    Wls = np.linalg.solve(G + 1e-2 * np.trace(G) / len(G) * np.eye(len(G)), Fh.T @ Y)
    ls = {k: v.copy() for k, v in P.items()}
    ls["f2_W"], ls["f2_b"] = Wls[:F1].T.copy(), Wls[F1].copy()
    out["ridge_ls_head"] = ls
    if "dream_images" in inst.raw["files"]:
        Xd_u8 = np.load(inst.dir / inst.raw["files"]["dream_images"])["dreams"]
        Xr = std_images(Xd_u8)
        out["activation_stat_align_vs_dreams"] = _act_align(P, Xa.numpy(), Xr)
        out["activation_stat_align_colour_fold"] = _act_align(Pf, Xa.numpy(), Xr)
        out["combo_fold_rotaug_plus_dream_kl_true_camera"] = _combo(torch, Pf, Xa, ya, Xd_u8, P, cam, seed)
    if "dream_baseline" in inst.raw["files"]:
        z = np.load(inst.dir / inst.raw["files"]["dream_baseline"])
        out["dream_distill_true_camera"] = {k: np.asarray(z[k], np.float64) for k in SHAPES}
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, salt):
    rng = np.random.default_rng(derive_seed(CELL, salt, seed))
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    seeds = _seeds(seed, 12, "bank")
    prim = make_instance(f"{CELL}_primary_s{seeds[0]}", seeds[0], workdir, "primary")
    fresh = [make_instance(f"{CELL}_fresh{i}_s{s}", s, workdir, f"fresh{i}") for i, s in enumerate(seeds[1:11])]
    wrong = make_instance(f"{CELL}_wrong_s{seeds[11]}", seeds[11], workdir, "wrong", with_dreams=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "gap_gate_pp": GAP_GATE_PP, "train": TRAIN, "oracle": ORACLE,
                            "camera_family": CAM, "dreams": DREAMS, "bank_build_seconds": round(time.time() - t0, 1),
                            "bank_build_cpu_seconds": round(time.process_time() - c0, 1)}}


def calibrate(seeds, workdir, second_oracle=True):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(f"{CELL}_calib_s{s}", int(s), workdir, "calib")
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        row = {"seed": int(s), "breeds": raw["meta"]["breeds"], "camera": raw["meta"]["camera"],
               "source_clean_acc": raw["meta"]["source_clean_acc"], "source_shifted_acc": raw["meta"]["source_shifted_acc"],
               "oracle_acc": raw["meta"]["oracle_acc"], "reference_success": ref["success"],
               "baselines": {k: {x: v[x] for x in ("acc_candidate", "acc_diff_pp", "acc_diff_ci95_pp", "success")}
                             for k, v in bl.items()}}
        best = max(bl.items(), key=lambda kv: kv[1]["acc_diff_pp"])
        row["best_baseline"], row["best_baseline_diff_pp"] = best[0], best[1]["acc_diff_pp"]
        row["any_baseline_success"] = any(v["success"] for v in bl.values())
        if second_oracle:
            e2 = evaluate(inst, oracle_params(inst.P, raw["meta"]["camera"], int(s), salt="oracle2"))
            row["oracle_replicate"] = {x: e2[x] for x in ("acc_candidate", "acc_diff_pp", "acc_diff_ci95_pp", "success")}
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gap_gate_pp": GAP_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference_success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "max_best_baseline_diff_pp": max(r["best_baseline_diff_pp"] for r in rows)}


def baseline_recipes():
    """Reusable recipes for grade_recipe checks: no adaptation (copy the source)."""
    return {"no_adaptation": {"format": "weight-transfer-v1", "let": [],
                              "params": {k: f"source['{k}']" for k in SHAPES}}}
