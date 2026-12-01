"""Cell w6_adapt_fmnist (web6b, ADAPT, real data): few-shot adaptation of a Fashion-MNIST MLP to a camera shift.

A ReLU MLP 784-512-256-10 (535,818 parameters, public) is trained on a hidden 50,000-image subset of the clean
Fashion-MNIST training split. It is deployed behind a new "camera": every image is rotated by a uniformly random angle
(full circle) and slightly rescaled, blurred with a Gaussian of private width, then passed through a private intensity
curve (gamma, optional inversion, contrast range) and quantised to 8 bits. The agent receives the source weights and
only 50 labelled deployment images (5 per class) and must emit a full set of adapted weights (same architecture).
Grading: 10,000 shifted Fashion-MNIST TEST images (private per-image transform draws, never reachable through
forward) by the paired accuracy difference to the privileged oracle, i.e. the source network fine-tuned with the full
hidden shifted training set (the instance's 50,000 training images passed through the same camera).

Oracle (privileged, per instance, web6 rule): stored literal witness (reference.npz, float32). The data-free and
few-shot baselines (no adaptation, intensity-curve fold, fine-tuning on the 50 images with/without rotation
augmentation, head-only fits, prototype/imprinting heads, BN-style statistics alignment, model-inversion "dream"
distillation through the TRUE private camera) all fail by a wide margin.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LC

CELL = "w6_adapt_fmnist"
OPERATION = "adapt"
DOMAIN = "vision"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Adapt a Fashion-MNIST 784-512-256-10 ReLU MLP (trained on hidden clean images) to a private camera shift "
           "(random full-circle rotation + rescale, Gaussian blur, intensity curve) from only 50 labelled shifted "
           "images: emit all 535,818 weights; graded on 10,000 shifted test images against an oracle fine-tuned on "
           "the full hidden shifted training set.")
INTRO = ("You are given a Fashion-MNIST classifier (784-512-256-10 ReLU MLP, trained on hidden clean images) and 50 "
         "labelled images (5 per class) from a new deployment camera that randomly rotates, rescales, blurs and "
         "re-maps the intensities of every image. Write a reusable `weight-transfer-v1` recipe that outputs the full "
         "adapted network; it is graded on 10,000 hidden shifted test images by its accuracy relative to an oracle "
         "adapted with the full hidden shifted training set, on 10 fresh instances and on a wrong-source control.")

DIN, H1, H2, C = 784, 512, 256, 10
NET = ("W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"W1": (H1, DIN), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (C, H2), "b3": (C,)}
SRC_NAMES = list(NET) + ["fewshot_x", "fewshot_y"]
MODELS = ["source"]
TRAIN = dict(n_rows=50000, epochs=8, lr=1e-3, bs=128)        # source model on clean hidden images
ORACLE = dict(epochs=10, lr=1e-3, bs=128)                     # privileged: full fine-tune on the shifted training set
SHOTS = 5                                                     # labelled deployment images per class
GAP_GATE_PP = -6.0                                            # paired accuracy difference to the oracle (pp)
POOL_ROWS = 53000             # train rows 0..52,999: hidden training pool (source subset + oracle data)
FEW_POOL = (53000, 59000)     # few-shot examples drawn here (disjoint from every training subset)
PRACTICE = (59000, 59200)     # 200 unlabelled shifted practice images (forward only)
DREAMS = dict(n_per_class=150, steps=300, distill_steps=2000)  # model-inversion baseline (cached at build)

# public camera family (instance parameters are private draws from these ranges)
CAM = dict(scale_log=0.10, sigma=(0.6, 1.2), gamma_log=(math.log(0.6), math.log(1.6)), lo=(0.0, 0.15),
           hi=(0.80, 1.00), p_invert=0.5)


# ----------------------------------------------------------------------------------------------- utilities
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def std_pixels(u):
    """uint8 pixels -> standardised float64 (identical to _lowrank_common.load_fmnist, float32 then float64)."""
    return (((np.asarray(u).astype(np.float32) / np.float32(255.0)) - np.float32(LC.FM_MEAN))
            / np.float32(LC.FM_STD)).astype(np.float64).reshape(len(u), DIN)


def mlp_logits(P, X):
    return relu(relu(X @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]


_RAW = {}


def raw_fmnist():
    if not _RAW:
        d = LC.DATA / "fmnist"
        _RAW["train_u8"] = LC._idx(d / "train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
        _RAW["train_y"] = LC._idx(d / "train-labels-idx1-ubyte.gz", 8).astype(np.int64)
        _RAW["test_u8"] = LC._idx(d / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
        _RAW["test_y"] = LC._idx(d / "t10k-labels-idx1-ubyte.gz", 8).astype(np.int64)
    return _RAW


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


# ----------------------------------------------------------------------------------------------- the camera
def draw_camera(seed):
    rng = np.random.default_rng(derive_seed(CELL, "camera", seed))
    return {"sigma": float(rng.uniform(*CAM["sigma"])), "gamma": float(math.exp(rng.uniform(*CAM["gamma_log"]))),
            "lo": float(rng.uniform(*CAM["lo"])), "hi": float(rng.uniform(*CAM["hi"])),
            "invert": bool(rng.uniform() < CAM["p_invert"])}


def camera(u8, cam, seed, chunk=4096):
    """Apply the deployment camera to uint8 images (n,28,28): per image a uniform random angle in [0, 2pi) and scale
    exp(U[-0.1,0.1]) about the image centre (bilinear, zero fill), separable Gaussian blur (radius 4), clip to [0,1],
    p -> p**gamma, optional p -> 1-p, p -> lo + (hi-lo) p, round to 8 bits."""
    torch = _torch()
    F = torch.nn.functional
    rng = np.random.default_rng(seed)
    n = len(u8)
    th = rng.uniform(0, 2 * math.pi, n)
    sc = np.exp(rng.uniform(-CAM["scale_log"], CAM["scale_log"], n))
    r = np.arange(-4, 5)
    k = np.exp(-r ** 2 / (2 * cam["sigma"] ** 2))
    kt = torch.tensor(k / k.sum(), dtype=torch.float32)
    out = np.empty((n, 28, 28), np.uint8)
    for i in range(0, n, chunk):
        sl = slice(i, min(n, i + chunk))
        m = sl.stop - sl.start
        x = torch.tensor(np.asarray(u8[sl]), dtype=torch.float32)[:, None] / 255
        c, s = np.cos(th[sl]) / sc[sl], np.sin(th[sl]) / sc[sl]
        A = torch.tensor(np.stack([np.stack([c, -s, np.zeros(m)], 1), np.stack([s, c, np.zeros(m)], 1)], 1),
                         dtype=torch.float32)
        x = F.grid_sample(x, F.affine_grid(A, (m, 1, 28, 28), align_corners=False), align_corners=False)
        x = F.conv2d(F.pad(x, (4, 4, 0, 0)), kt.view(1, 1, 1, 9))
        x = F.conv2d(F.pad(x, (0, 0, 4, 4)), kt.view(1, 1, 9, 1))
        x = x.clamp(0, 1) ** cam["gamma"]
        if cam["invert"]:
            x = 1 - x
        x = cam["lo"] + (cam["hi"] - cam["lo"]) * x
        out[sl] = (x[:, 0] * 255).round().clamp(0, 255).numpy().astype(np.uint8)
    return out


# ----------------------------------------------------------------------------------------------- training (host)
def train_rows(seed):
    rng = np.random.default_rng(derive_seed(CELL, "rows", seed))
    return np.sort(rng.choice(POOL_ROWS, TRAIN["n_rows"], replace=False))


def few_rows(seed):
    R = raw_fmnist()
    rng = np.random.default_rng(derive_seed(CELL, "few", seed))
    pool = np.arange(*FEW_POOL)
    return np.concatenate([np.sort(rng.choice(pool[R["train_y"][pool] == k], SHOTS, replace=False)) for k in range(C)])


def _net(torch):
    return torch.nn.Sequential(torch.nn.Linear(DIN, H1), torch.nn.ReLU(), torch.nn.Linear(H1, H2), torch.nn.ReLU(),
                               torch.nn.Linear(H2, C))


def _to_np(net):
    f = lambda t: t.detach().numpy().astype(np.float32).astype(np.float64)
    return {"W1": f(net[0].weight), "b1": f(net[0].bias), "W2": f(net[2].weight), "b2": f(net[2].bias),
            "W3": f(net[4].weight), "b3": f(net[4].bias)}


def _from_np(torch, P):
    net = _net(torch)
    with torch.no_grad():
        for i, (w, b) in zip((0, 2, 4), (("W1", "b1"), ("W2", "b2"), ("W3", "b3"))):
            net[i].weight.copy_(torch.tensor(P[w], dtype=torch.float32))
            net[i].bias.copy_(torch.tensor(P[b], dtype=torch.float32))
    return net


def _fit(torch, net, X, y, epochs, lr, bs, seed, cosine):
    F = torch.nn.functional
    opt = torch.optim.Adam(net.parameters(), lr)
    n = len(X)
    steps = epochs * math.ceil(n / bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cosine else None
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = p[i:i + bs]
            opt.zero_grad()
            F.cross_entropy(net(X[b]), y[b]).backward()
            opt.step()
            if sch:
                sch.step()
    return net


def train_source(seed):
    torch = _torch()
    R = raw_fmnist()
    rows = train_rows(seed)
    X = torch.tensor(std_pixels(R["train_u8"][rows]), dtype=torch.float32)
    y = torch.tensor(R["train_y"][rows])
    torch.manual_seed(derive_seed(CELL, "init", seed))
    net = _fit(torch, _net(torch), X, y, TRAIN["epochs"], TRAIN["lr"], TRAIN["bs"], derive_seed(CELL, "order", seed),
               False)
    return _to_np(net)


def oracle_params(P, cam, seed, epochs=None, salt="oracle"):
    """Privileged reference: fine-tune the whole source network on the instance's 50,000 hidden training images passed
    once through the instance camera (cross-entropy, Adam, cosine lr)."""
    torch = _torch()
    R = raw_fmnist()
    rows = train_rows(seed)
    Xs = camera(R["train_u8"][rows], cam, derive_seed(CELL, salt, "camera", seed))
    X = torch.tensor(std_pixels(Xs), dtype=torch.float32)
    y = torch.tensor(R["train_y"][rows])
    net = _fit(torch, _from_np(torch, P), X, y, epochs or ORACLE["epochs"], ORACLE["lr"], ORACLE["bs"],
               derive_seed(CELL, salt, "order", seed), True)
    return {k: v.astype(np.float32) for k, v in _to_np(net).items()}


# ----------------------------------------------------------------------------------------------- dreams (baseline)
def dreams(P, n_per_class, steps, seed):
    """Model inversion of the source network: images (sigmoid pixel parameterisation) optimised for each class with a
    total-variation + L2 prior and random-shift jitter (DeepInversion-style, without BN statistics)."""
    torch = _torch()
    F = torch.nn.functional
    net = _from_np(torch, P)
    for p in net.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(C).repeat_interleave(n_per_class)
    z = (torch.randn(len(y), 1, 28, 28, generator=g) * 0.5 - 1.0).requires_grad_()
    opt = torch.optim.Adam([z], 0.05)
    for _ in range(steps):
        x = torch.sigmoid(z)
        dx, dy = (int(v) for v in torch.randint(-2, 3, (2,), generator=g))
        L = net((torch.roll(x, (dx, dy), (2, 3)).reshape(len(y), -1) - LC.FM_MEAN) / LC.FM_STD)
        tv = (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
        loss = F.cross_entropy(L, y) + 0.05 * 28 * tv + 0.002 * (x ** 2).sum((1, 2, 3)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (torch.sigmoid(z)[:, 0] * 255).round().detach().numpy().astype(np.uint8)


def dream_distill(P, cam, fx, fy, seed):
    """Strongest data-free baseline (privileged: uses the TRUE private camera): dream clean images from the source,
    pass them through the instance camera, distil the source's soft labels into a copy of the source, plus
    cross-entropy on the 50 labelled deployment images."""
    torch = _torch()
    F = torch.nn.functional
    Xd = dreams(P, DREAMS["n_per_class"], DREAMS["steps"], derive_seed(CELL, "dreams", seed))
    src = _from_np(torch, P)
    with torch.no_grad():
        T = torch.softmax(src(torch.tensor(std_pixels(Xd), dtype=torch.float32)), 1)
    Xs = torch.tensor(std_pixels(camera(Xd, cam, derive_seed(CELL, "dreamcam", seed))), dtype=torch.float32)
    Xf = torch.tensor(fx, dtype=torch.float32)
    yf = torch.tensor(np.asarray(fy, np.int64))
    net = _from_np(torch, P)
    opt = torch.optim.Adam(net.parameters(), 3e-4)
    g = torch.Generator().manual_seed(derive_seed(CELL, "dd", seed))
    for _ in range(DREAMS["distill_steps"]):
        b = torch.randint(0, len(Xs), (256,), generator=g)
        loss = -(T[b] * torch.log_softmax(net(Xs[b]), 1)).sum(1).mean() + F.cross_entropy(net(Xf), yf)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.astype(np.float32) for k, v in _to_np(net).items()}, Xd


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def labels_file(workdir):
    rel = "labels.npz"
    if not (Path(workdir) / rel).exists():
        _save(workdir, rel, {"test_y": raw_fmnist()["test_y"]})
    return rel


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in NET}
        self._grade = None
        self._practice = None
        self._oracle_pred = None

    @property
    def grade(self):
        """(shifted standardised test images, labels)."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            y = np.asarray(np.load(self.dir / self.raw["files"]["labels"])["test_y"], np.int64)
            self._grade = (std_pixels(D["test_u8"]), y)
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            self._practice = std_pixels(np.load(self.dir / self.raw["files"]["data"])["practice_u8"])
        return self._practice

    @property
    def oracle_pred(self):
        if self._oracle_pred is None:
            self._oracle_pred = mlp_logits(reference_params(self), self.grade[0]).argmax(1)
        return self._oracle_pred


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def make_instance(iid, seed, workdir, role, with_reference=True, with_dreams=True):
    t0, c0 = time.time(), time.process_time()
    R = raw_fmnist()
    cam = draw_camera(seed)
    P = train_source(seed)
    t_src = time.time() - t0
    fr = few_rows(seed)
    fx = std_pixels(camera(R["train_u8"][fr], cam, derive_seed(CELL, "fewcam", seed)))
    src = {**P, "fewshot_x": fx, "fewshot_y": R["train_y"][fr].astype(np.float64)}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "labels": labels_file(workdir),
             "data": _save(workdir, f"{iid}/data.npz", {
                 "test_u8": camera(R["test_u8"], cam, derive_seed(CELL, "testcam", seed)),
                 "practice_u8": camera(R["train_u8"][PRACTICE[0]:PRACTICE[1]], cam,
                                       derive_seed(CELL, "practicecam", seed))})}
    meta = {"seed": int(seed), "role": role, "camera": cam, "train": TRAIN, "source_train_seconds": round(t_src, 1),
            "fewshot_rows": [int(v) for v in fr]}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    X, y = inst.grade
    meta["source_shifted_acc"] = float((mlp_logits(P, X).argmax(1) == y).mean())
    meta["source_clean_acc"] = float((mlp_logits(P, std_pixels(R["test_u8"])).argmax(1) == y).mean())
    if with_reference:
        t1 = time.time()
        files["reference"] = _save(workdir, f"{iid}/reference.npz", oracle_params(P, cam, seed))
        meta["oracle"] = dict(ORACLE, seconds=round(time.time() - t1, 1))
        inst._oracle_pred = None
        meta["oracle_acc"] = float((inst.oracle_pred == y).mean())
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
    X, y = inst.grade
    with np.errstate(all="ignore"):
        L = mlp_logits(P, X)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    pred = L.argmax(1)
    op = inst.oracle_pred
    n = len(y)
    diff = (pred == y).astype(np.float64) - (op == y).astype(np.float64)
    d = diff.mean() * 100
    se = diff.std(ddof=1) / math.sqrt(n) * 100
    return {"acc_candidate": round(float((pred == y).mean()), 5), "acc_oracle": round(float((op == y).mean()), 5),
            "acc_diff_pp": round(d, 3), "acc_diff_ci95_pp": [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)],
            "agreement_with_oracle": round(float((pred == op).mean()), 5), "n_test": n}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    lo, hi = m["acc_diff_ci95_pp"]
    ok = m["acc_diff_pp"] >= GAP_GATE_PP
    border = bool(lo < GAP_GATE_PP < hi)
    a0 = inst.meta["source_shifted_acc"]
    ao = m["acc_oracle"]
    score = float(np.clip((m["acc_candidate"] - a0) / max(ao - a0, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(ok and not border), "borderline": border, "score": round(score, 4), **m,
            "gates": {"acc_diff_min_pp": GAP_GATE_PP}, "source_shifted_acc": round(a0, 5)}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def public(inst):
    n_par = sum(math.prod(s) for s in SHAPES.values())
    ao = inst.meta.get("oracle_acc")
    desc = (
        "Task (adapt, real data, few-shot). source contains a ReLU MLP 784-512-256-10 classifier for Fashion-MNIST "
        "(10 classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot): "
        "h1=relu(W1 x+b1) (W1 512x784), h2=relu(W2 h1+b2) (W2 256x512), logits=W3 h2+b3 (W3 10x256); "
        f"{n_par:,} parameters. Input x is a 784-vector (28x28 image, row-major) in standardised pixel space "
        f"x=(pixel/255-{LC.FM_MEAN})/{LC.FM_STD}. The source was trained {TRAIN['epochs']} epochs (Adam, lr "
        f"{TRAIN['lr']:g}, batch {TRAIN['bs']}, cross-entropy) on a hidden random subset of {TRAIN['n_rows']:,} "
        "ordinary (upright, unblurred) images of the Fashion-MNIST training split; those images are not provided. "
        "DEPLOYMENT SHIFT: the network must now classify images from a new camera. For every image independently the "
        "camera (1) rotates the 28x28 image about its centre by a uniformly random angle in [0, 360) degrees and "
        f"rescales it by a random factor exp(U[-{CAM['scale_log']}, {CAM['scale_log']}]) (bilinear resampling, zero "
        "fill outside the original image), (2) blurs it with a separable Gaussian kernel of standard deviation sigma "
        "pixels (kernel radius 4, zero padding), (3) clips pixel intensities p to [0,1] and maps them through "
        "p -> p**gamma, then, if the camera is inverting, p -> 1-p, then p -> lo + (hi-lo)*p, and (4) rounds to 8 "
        "bits. The camera constants are fixed per instance but PRIVATE: sigma ~ U[0.6, 1.2], log(gamma) ~ "
        "U[log 0.6, log 1.6], lo ~ U[0, 0.15], hi ~ U[0.80, 1.00], inverting with probability 1/2. The angle and "
        "scale are new random draws for every image. source also contains fewshot_x (50x784, standardised as above) "
        "and fewshot_y (50 labels 0..9 as floats): 5 labelled camera images per class (training-split images outside "
        "the source's training subset). That is ALL deployment data you get. Produce a recipe that emits the full "
        "adapted network W1 (512x784), b1 (512), W2 (256x512), b2 (256), W3 (10x256), b3 (10), same architecture "
        "and equations; evaluation is float64. GATE (on the 10,000 images of the Fashion-MNIST test split passed "
        "through this instance's camera with private per-image draws; never reachable through forward): let the "
        "ORACLE be the source network fine-tuned by the experimenters on the instance's full hidden shifted training "
        f"set (its {TRAIN['n_rows']:,} training images passed once through the same camera; {ORACLE['epochs']} "
        f"epochs Adam, lr {ORACLE['lr']:g} cosine, batch {ORACLE['bs']}, cross-entropy). PASS iff the paired accuracy "
        f"difference mean(candidate_correct - oracle_correct) >= {GAP_GATE_PP:.1f} percentage points and its paired "
        "normal 95% interval does not straddle that gate (a straddle is 'borderline' = not a pass). "
        + (f"On this instance the oracle's accuracy on the graded images is {100 * ao:.1f}% and the unadapted source "
           f"network's is {100 * inst.meta['source_shifted_acc']:.1f}%. " if ao is not None else "")
        + "The gate is relative to each instance's own oracle (the oracle passes it by construction). Non-finite "
        "outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh "
        "instances of this family (independently trained source networks on new hidden subsets, new private camera "
        "constants, new 50 labelled examples) and must pass on >=80% of those where the oracle passes (at least 6); "
        "a wrong-source control (another instance's arrays fed to your recipe, graded against this instance) must "
        "fail.")
    defs = {"source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3  (source weights)",
            "candidate": "same equations with your W1',b1',W2',b2',W3',b3'", "dtype": "float64"}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             "0..199 (200 UNLABELLED camera images of this instance from training-split images outside every "
             "training subset, disjoint from the graded test images; pixels are never returned) or a list of 784 "
             "finite floats in standardised pixel space (|value|<=100). Up to 8 inputs per call. Output per input: "
             "the 10 logits of the named model.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"network": n_par, "fewshot_x": 50 * DIN, "fewshot_y": 50},
            "success_criteria": {"acc_diff_vs_oracle_min_pp": GAP_GATE_PP, "n_heldout": 10000,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                                 "wrong_source_must_fail": True}}


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < PRACTICE[1] - PRACTICE[0]:
                raise ValueError("practice id must be an integer in 0..199")
            rows.append(inst.practice[k])
        elif isinstance(it, list):
            if len(it) != DIN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {DIN} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a)
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source":
        L = mlp_logits(inst.P, X)
    elif model == "candidate":
        Q = check_params(params)
        with np.errstate(all="ignore"):
            L = mlp_logits(Q, X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- baselines
def _rotaug(torch, X, k, seed):
    """k random full-circle rotations (+ the camera's scale jitter) of standardised images; background filled with
    the image's own corner level (the camera's background after the intensity curve)."""
    F = torch.nn.functional
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    x = X.reshape(n, 1, 28, 28)
    bg = x[:, :, :1, :1]
    out = []
    for _ in range(k):
        th = torch.rand(n, generator=g) * 2 * math.pi
        sc = torch.exp((torch.rand(n, generator=g) * 2 - 1) * CAM["scale_log"])
        c, s, z = th.cos() / sc, th.sin() / sc, torch.zeros(n)
        A = torch.stack([torch.stack([c, -s, z], 1), torch.stack([s, c, z], 1)], 1)
        xr = F.grid_sample(x - bg, F.affine_grid(A, (n, 1, 28, 28), align_corners=False), align_corners=False) + bg
        out.append(xr.reshape(n, DIN))
    return torch.cat(out)


def _ce_fit(torch, P, X, y, steps, lr, bs=None, seed=0, params="all"):
    F = torch.nn.functional
    net = _from_np(torch, P)
    ps = list(net[4].parameters()) if params == "head" else list(net.parameters())
    opt = torch.optim.Adam(ps, lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(0, len(X), (bs,), generator=g) if bs else slice(None)
        opt.zero_grad()
        F.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
    return _to_np(net)


def intensity_fold(P, cam):
    """Privileged closed form: fold the best affine approximation of the TRUE inverse intensity curve into layer 1
    (the geometric part of the camera is random per image and cannot be inverted by a fixed network)."""
    q = np.linspace(cam["lo"], cam["hi"], 257)
    p = (q - cam["lo"]) / (cam["hi"] - cam["lo"])
    if cam["invert"]:
        p = 1 - p
    p = np.clip(p, 0, 1) ** (1 / cam["gamma"])
    a, b = np.polyfit(q, p, 1)
    off = (a * LC.FM_MEAN + b - LC.FM_MEAN) / LC.FM_STD
    out = {k: v.copy() for k, v in P.items()}
    out["W1"] = a * P["W1"]
    out["b1"] = P["b1"] + off * P["W1"].sum(1)
    return out


def _bn_align(P, Xs, Xr):
    """BN-style statistics alignment: per-unit affine re-standardisation of layer-1 and layer-2 pre-activations so
    that their mean/std on the deployment images Xs match those of the source on reference (clean-domain) images Xr."""
    Q = {k: v.copy() for k, v in P.items()}
    Hs, Hr = Xs, Xr
    for W, b in (("W1", "b1"), ("W2", "b2")):
        As, Ar = Hs @ P[W].T + P[b], Hr @ P[W].T + P[b]
        ms, ss, mr, sr = As.mean(0), As.std(0) + 1e-6, Ar.mean(0), Ar.std(0) + 1e-6
        a = sr / ss
        Q[W] = P[W] * a[:, None]
        Q[b] = (P[b] - ms) * a + mr
        Hs, Hr = relu(Hs @ Q[W].T + Q[b]), relu(Ar)
    return Q


def _combo(torch, Pi, Xa, ya, Xr, P, cam, seed, steps=3000):
    """Kitchen-sink few-shot + data-free baseline (privileged camera): start from the intensity fold; minimise
    cross-entropy on the rotation- and mirror-augmented 50 examples plus KL(source(dream) || student(camera(dream)))."""
    F = torch.nn.functional
    Xm = torch.cat([Xa, torch.flip(Xa.reshape(-1, 28, 28), (2,)).reshape(-1, DIN)])
    ym = torch.cat([ya, ya])
    Xd_u8 = np.clip(np.round((Xr * LC.FM_STD + LC.FM_MEAN) * 255), 0, 255).astype(np.uint8).reshape(-1, 28, 28)
    Xds = torch.tensor(std_pixels(camera(Xd_u8, cam, derive_seed(CELL, "combocam", seed))), dtype=torch.float32)
    with torch.no_grad():
        T = torch.softmax(_from_np(torch, P)(torch.tensor(Xr, dtype=torch.float32)), 1)
    net = _from_np(torch, Pi)
    opt = torch.optim.Adam(net.parameters(), 3e-4)
    g = torch.Generator().manual_seed(derive_seed(CELL, "combo", seed))
    for _ in range(steps):
        b = torch.randint(0, len(Xm), (256,), generator=g)
        c = torch.randint(0, len(Xds), (256,), generator=g)
        loss = F.cross_entropy(net(Xm[b]), ym[b]) - 0.5 * (T[c] * torch.log_softmax(net(Xds[c]), 1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return _to_np(net)


def baselines(inst):
    """Data-free / few-shot constructions that must FAIL (all evaluated on every bank instance)."""
    torch = _torch()
    P, cam, seed = inst.P, inst.meta["camera"], inst.meta["seed"]
    fx, fy = inst.src["fewshot_x"], inst.src["fewshot_y"].astype(np.int64)
    Xf, yf = torch.tensor(fx, dtype=torch.float32), torch.tensor(fy)
    out = {"no_adaptation": {k: v.copy() for k, v in P.items()}}
    Pi = intensity_fold(P, cam)
    out["intensity_fold_true"] = Pi
    for steps in (100, 300, 1000):
        out[f"finetune50_adam{steps}"] = _ce_fit(torch, P, Xf, yf, steps, 3e-4, seed=derive_seed(CELL, "ft", seed))
    k = 64
    Xa = _rotaug(torch, Xf, k, derive_seed(CELL, "rot", seed))
    ya = yf.repeat(k)
    for steps in (1000, 3000):
        out[f"finetune50_rotaug_adam{steps}"] = _ce_fit(torch, P, Xa, ya, steps, 3e-4, bs=256,
                                                        seed=derive_seed(CELL, "ftr", seed))
    out["intensity_fold_then_finetune50_rotaug_adam2000"] = _ce_fit(torch, Pi, Xa, ya, 2000, 3e-4, bs=256,
                                                                    seed=derive_seed(CELL, "ftri", seed))
    out["head_only_finetune50_rotaug_adam2000"] = _ce_fit(torch, P, Xa, ya, 2000, 1e-3, bs=256, params="head",
                                                          seed=derive_seed(CELL, "fth", seed))
    # prototype / imprinting heads on the (rotation-augmented) penultimate features
    Ha = relu(relu(Xa.numpy().astype(np.float64) @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"])
    yan = ya.numpy()
    mu = np.stack([Ha[yan == c].mean(0) for c in range(C)])
    imp = {k: v.copy() for k, v in P.items()}
    imp["W3"] = mu / np.linalg.norm(mu, axis=1, keepdims=True) * np.linalg.norm(P["W3"], axis=1, keepdims=True)
    imp["b3"] = np.zeros(C)
    out["imprint_normalised_prototypes"] = imp
    nc = {k: v.copy() for k, v in P.items()}
    nc["W3"], nc["b3"] = 2 * mu, -(mu ** 2).sum(1)         # nearest class mean (Euclidean)
    out["nearest_class_mean"] = nc
    Y = np.eye(C)[yan] * 2 - 1
    Fh = np.concatenate([Ha, np.ones((len(Ha), 1))], 1)
    G = Fh.T @ Fh
    Wls = np.linalg.solve(G + 1e-2 * np.trace(G) / len(G) * np.eye(len(G)), Fh.T @ Y)
    ls = {k: v.copy() for k, v in P.items()}
    ls["W3"], ls["b3"] = Wls[:H2].T.copy(), Wls[H2].copy()
    out["ridge_ls_head"] = ls
    # BN-style alignment of pre-activation statistics: deployment (rot-aug 50) vs clean-domain reference = dreams
    if "dream_images" in inst.raw["files"]:
        Xr = std_pixels(np.load(inst.dir / inst.raw["files"]["dream_images"])["dreams"])
        out["bn_stat_align_vs_dreams"] = _bn_align(P, Xa.numpy().astype(np.float64), Xr)
        out["bn_stat_align_intensity_fold"] = _bn_align(Pi, Xa.numpy().astype(np.float64), Xr)
        out["combo_fold_rotflipaug_plus_dream_kl_true_camera"] = _combo(torch, Pi, Xa, ya, Xr, P, cam, seed)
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
    """Build calibration instances; report oracle, an independent full-data adaptation (different order seed and 5
    epochs: gate fairness) and every baseline."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(f"{CELL}_calib_s{s}", int(s), workdir, "calib")
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        row = {"seed": int(s), "camera": raw["meta"]["camera"], "source_clean_acc": raw["meta"]["source_clean_acc"],
               "source_shifted_acc": raw["meta"]["source_shifted_acc"], "oracle_acc": raw["meta"]["oracle_acc"],
               "reference_success": ref["success"],
               "baselines": {k: {x: v[x] for x in ("acc_candidate", "acc_diff_pp", "acc_diff_ci95_pp", "success")}
                             for k, v in bl.items()}}
        best = max(bl.items(), key=lambda kv: kv[1]["acc_diff_pp"])
        row["best_baseline"], row["best_baseline_diff_pp"] = best[0], best[1]["acc_diff_pp"]
        row["any_baseline_success"] = any(v["success"] for v in bl.values())
        if second_oracle:
            Q2 = oracle_params(inst.P, raw["meta"]["camera"], int(s), epochs=5, salt="oracle2")
            e2 = evaluate(inst, Q2)
            row["second_oracle_5ep"] = {x: e2[x] for x in ("acc_candidate", "acc_diff_pp", "acc_diff_ci95_pp", "success")}
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gap_gate_pp": GAP_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference_success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "max_best_baseline_diff_pp": max(r["best_baseline_diff_pp"] for r in rows)}


# ----------------------------------------------------------------------------------------------- baseline recipes
def baseline_recipes():
    """Reusable data-free recipes for grade_recipe checks: no adaptation, and the closed-form prototype head
    (normalised class means of the penultimate features of the 50 labelled deployment images)."""
    keep = {k: f"source['{k}']" for k in SHAPES}
    out = {"no_adaptation": {"format": "weight-transfer-v1", "let": [], "params": dict(keep)}}
    L = [["h1", "np.maximum(source['fewshot_x']@np.transpose(source['W1'])+np.reshape(source['b1'],(1,-1)),0)"],
         ["h2", "np.maximum(h1@np.transpose(source['W2'])+np.reshape(source['b2'],(1,-1)),0)"],
         ["oh", "np.where(np.reshape(source['fewshot_y'],(-1,1))==np.reshape(np.arange(0,10),(1,-1)),1.0,0.0)"],
         ["mu", "(np.transpose(oh)@h2)/np.reshape(np.sum(oh,axis=0),(-1,1))"],
         ["nn", "np.sqrt(np.sum(mu*mu,axis=1,keepdims=True))"],
         ["sw", "np.sqrt(np.sum(source['W3']*source['W3'],axis=1,keepdims=True))"]]
    out["imprint_prototypes_recipe"] = {"format": "weight-transfer-v1", "let": L,
                                        "params": {**keep, "W3": "mu/nn*sw", "b3": "np.zeros(shapes['b3'])"}}
    return out
