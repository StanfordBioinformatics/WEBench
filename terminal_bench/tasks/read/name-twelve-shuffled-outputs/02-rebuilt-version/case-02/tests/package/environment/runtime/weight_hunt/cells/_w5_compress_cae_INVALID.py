"""Cell w5_compress_cae (WEB round 5, COMPRESS): shrink an asymmetric convolutional autoencoder on a public procedural
image law.

STATUS: NOT QUALIFIED (see w5_compress_cae_CALIBRATION.md); module renamed with a leading underscore so that
cells.discover() does not register it. The per-instance window between a 40-step short fit and a
complete medium-effort pipeline is too narrow for a fixed gate: with the fair gate 1.4 x R_ref the full-batch short fit
passes the seed-5101 primary (1.33x), so `run prepare` rejects the cell. Kept for reproducibility; do not field.

SOURCE: a trained convolutional autoencoder for 16x16 grayscale images with an ASYMMETRIC encoder/decoder: 3 encoder
convolutions (4x4 stride 2; rectangular 3x5 stride 2; 3x3 linear code layer, code 4x4x4) and 5 decoder layers (1x3
conv; 4x4 stride-2 transposed conv; 3x1 conv; 3x3 conv; nearest-upsample x2 + 3x3 conv), widths 8-12-4-12-12-8-8,
5,449 parameters, trained to map noisy images of a per-instance procedural law (3 painted rectangles / ellipses /
strokes on a random background, bright-on-dark or dark-on-bright, plus Gaussian pixel noise; the 11 law parameters are a
PUBLIC source array) to a private per-instance stylisation of the clean image (3x3 filter, contrast, offset), so that
different sources disagree clearly (wrong-source control).
TARGET: a 5x smaller autoencoder (1,099 parameters): the same encoder at half width (4-6-4, same 4x4x4 code) and a
2-layer decoder (4x4 stride-2 transposed conv to 6 channels, then nearest-upsample + 3x3 conv) that must reproduce the
SOURCE's reconstructions on fresh law draws.  Graded by the relative MSE between target and source reconstructions on
private law draws, against a gate = GATE_FACTOR x the relative MSE of the reusable reference recipe.

Natural solution (= the reference recipe): in-recipe procedural generation of a law pool (sin-hash uniforms, painted
shapes, Box-Muller noise), in-recipe source forward (strided / rectangular / transposed / upsampling convolutions), a
closed-form start (channel selection + sequential least squares of each target layer on its own propagated input) and
then a long unrolled minibatch Adam distillation of the target with hand-written backprop through all 5 layers.
The closed forms themselves (channel pruning, SVD channel merging, per-layer least squares, last-layer refits) and short
fits (<= 40 full-batch Adam steps, 20 Levenberg-Marquardt steps on scales/biases) fail.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from . import _w4_compress_common as C
from . import _w5_cae_common as W

CELL = "w5_compress_cae"
OPERATION = "compress"
DOMAIN = "vision-synthetic"
VARIANT = "nonstandard"
QUALIFIED = False   # see the calibration doc: do not field
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Shrink a trained asymmetric convolutional autoencoder (16x16 images; 3 encoder + 5 decoder layers with "
           "rectangular, strided, transposed and upsampling convolutions; 5,449 params) into a 5x smaller autoencoder "
           "(half-width encoder, 2-layer decoder; 1,099 params) reproducing its reconstructions on a public procedural "
           "image law; graded by relative MSE on private law draws.")
INTRO = ("You are given the weights of a trained convolutional autoencoder (asymmetric: 3 encoder and 5 decoder layers) "
         "and the parameters of the public procedural image law it was trained on. Write a reusable recipe "
         "(weight-transfer-v1 tensor language) that outputs a 5x smaller autoencoder (half-width encoder, 2-layer "
         "decoder) reproducing the source's reconstructions on fresh images from that law. It is graded by relative MSE "
         "on private law draws, replayed unchanged on 10 fresh sources (each with its own law), and must fail on a "
         "wrong-source control.")

N_GRADE = 2048
N_BOOT = 1000
GATE_FACTOR = 1.4
SRC_SPEC, TGT_SPEC = W.SRC_SPEC, W.TGT_SPEC
SRC_SHAPES = W.param_shapes(SRC_SPEC)
TGT_SHAPES = W.param_shapes(TGT_SPEC)
N_SRC_PARAMS = W.n_params(SRC_SPEC)      # 5,449
N_TGT_PARAMS = W.n_params(TGT_SPEC)      # 1,099
TEACH = dict(steps=1500, bs=64, lr=3e-3)
REF = dict(N=3072, B=64, T=150, lr=3e-3, warm=5, b1=0.9, b2=0.999, eps=1e-8, split=5, gsplit=0, adam="std",
           init="closed_form", match=W.TGT_MATCH, n_fit=1024, ridge=1e-6, law_off=1000.0)
SHORT = dict(n=2048, adam_steps=40, adam_lrs=(2e-3, 3.5e-3, 6e-3), lm_steps=20, lm_n=512)


# ----------------------------------------------------------------------------------------------- source training
def torch_forward(torch, spec, P, x):
    F = torch.nn.functional
    h = x
    for nm, (kind, k, s, p, ci, co, act) in zip(W.NAMES, spec):
        w, b = P[f"{nm}_w"], P[f"{nm}_b"]
        if kind == "conv":
            h = F.conv2d(h, w, b, stride=s, padding=p)
        elif kind == "convT":
            h = F.conv_transpose2d(h, w, b, stride=s, padding=p)
        else:
            h = F.conv2d(F.interpolate(h, scale_factor=2, mode="nearest"), w, b, stride=s, padding=p)
        if act == "relu":
            h = torch.relu(h)
    return h


def he_init(torch, spec, gen, dtype):
    P = {}
    for nm, (kind, (kh, kw), s, p, ci, co, act) in zip(W.NAMES, spec):
        fan = ci * kh * kw / (4 if kind == "convT" else 1)
        shape = (ci, co, kh, kw) if kind == "convT" else (co, ci, kh, kw)
        P[f"{nm}_w"] = ((torch.rand(shape, generator=gen, dtype=torch.float64) * 2 - 1) * math.sqrt(6.0 / fan)).to(dtype)
        P[f"{nm}_b"] = torch.zeros(co, dtype=dtype)
    return P


def train_source(seed, law, style):
    torch = C.torch_mod()
    gen = torch.Generator().manual_seed(C.derive_seed(CELL, "src-init", seed))
    P = {k: v.requires_grad_() for k, v in he_init(torch, SRC_SPEC, gen, torch.float32).items()}
    opt = torch.optim.Adam(list(P.values()), lr=TEACH["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TEACH["steps"])
    rng = np.random.default_rng(C.derive_seed(CELL, "src-batches", seed))
    for _ in range(TEACH["steps"]):
        x, y = W.draw(law, rng, TEACH["bs"])
        y = W.style_apply(y, style)
        out = torch_forward(torch, SRC_SPEC, P, torch.tensor(x[:, None], dtype=torch.float32))
        loss = ((out - torch.tensor(y[:, None], dtype=torch.float32)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    return {k: v.detach().double().numpy().copy() for k, v in P.items()}


# ----------------------------------------------------------------------------------------------- reference recipe
def reference_recipe(inst=None, cfg=None):
    """The REUSABLE reference: reads only source[...] (the source weights and the 11 law parameters) and
    instance-independent constants.
    1. Law pool INSIDE the recipe: 3,072 images of the instance's law (sin-hash uniforms for the background and the 3
       painted shapes, Box-Muller pixel noise) -- the public procedure.
    2. Teacher: the source forward on the pool (one let per layer storing the pre-activation prepared for the next
       layer; strided / rectangular convolutions as sums over kernel taps of strided slices; the transposed
       convolution in sub-pixel form; nearest upsampling by repeat).
    3. Closed-form start on 1,024 pool images: output channels of the hidden target layers chosen by importance
       (E[relu(z)^2] x outgoing source weight energy; rank -> 0/1 selection matrix), then sequential least squares
       (SVD-solved normal equations) of every target layer on its own propagated input against the pre-activation of
       the matched source layer (e1->e1, e2->e2, e3->e3 code, d1->source d2 (8x8), d2->source output).
    4. T = 150 unrolled minibatch Adam steps (batch 64 cycling over the pool, warm-up + cosine learning rate) on the mean
       squared error to the teacher, with hand-written backprop: e1 by im2col on the pool, every other layer as a dense
       (positions x channels) matrix assembled each step from its kernel taps through a constant 0/1 scatter tensor
       (bias folded in as a virtual tap).  3 lets per step: the forward tuple, the gradient vector (deltas recomputed
       inline), the Adam state together with the next step's dense matrices.  Budget: 507 lets, ~255k AST nodes
       (the binding limit), ~0.55 MB."""
    c = dict(REF)
    c.update(cfg or {})
    rec, _ = W.build_reference(SRC_SPEC, TGT_SPEC, c)
    return rec


def run_reference(src, cfg=None):
    return C.run_recipe(reference_recipe(None, cfg), src, TGT_SHAPES)


# ----------------------------------------------------------------------------------------------- metric
def rel_mse(pred, Y):
    pred = np.asarray(pred, np.float64).reshape(len(Y), -1)
    Y = np.asarray(Y, np.float64).reshape(len(Y), -1)
    return float(((pred - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum())


# ----------------------------------------------------------------------------------------------- instances
def make_instance(iid, seed, workdir, with_reference, ref_cfg=None):
    t = C.Timer()
    law = W.sample_law(np.random.default_rng(C.derive_seed(CELL, "law", seed)))
    style = W.sample_style(np.random.default_rng(C.derive_seed(CELL, "style", seed)))
    src = train_source(seed, law, style)
    src["law"] = law
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", src)}
    Xc, Yc = W.draw(law, np.random.default_rng(C.derive_seed(CELL, "check", seed)), 1024)
    Sc = W.forward(SRC_SPEC, src, Xc)
    meta = {"seed": int(seed), "law": [float(v) for v in law],
            "style": {"kernel": np.asarray(style["kernel"]).round(6).tolist(), "a": style["a"], "b": style["b"]},
            "source_vs_styled_clean_relmse": rel_mse(Sc, W.style_apply(Yc, style)),
            "noisy_vs_clean_relmse": rel_mse(Xc, Yc), "source_train_cpu_seconds": t.cpu()}
    if with_reference:
        X, _ = W.draw(law, np.random.default_rng(C.derive_seed(CELL, "grade", seed)), N_GRADE)
        Y = W.forward(SRC_SPEC, src, X)
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"X": X, "Y": Y})
        c0 = t.cpu()
        ref = run_reference(src, ref_cfg)
        meta["reference_cpu_seconds"] = round(t.cpu() - c0, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        meta["reference_relmse"] = rel_mse(W.forward(TGT_SPEC, ref, X), Y)
        meta["gate"] = GATE_FACTOR * meta["reference_relmse"]
        meta["identity_relmse"] = rel_mse(X, Y)
    meta["build_seconds"] = t.wall()
    meta["build_cpu_seconds"] = t.cpu()
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self._d = Path(workdir)
        z = C.load_npz(self._d, raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in list(SRC_SHAPES) + ["law"]}
        self._grade = None

    @property
    def law(self):
        return self.src["law"]

    @property
    def grade(self):
        if self._grade is None:
            z = C.load_npz(self._d, self.raw["files"]["grade"])
            self._grade = (z["X"].astype(np.float64), z["Y"].astype(np.float64))
        return self._grade

    def reference(self):
        z = C.load_npz(self._d, self.raw["files"]["reference"])
        return {k: np.asarray(z[k], np.float64) for k in TGT_SHAPES}

    def practice(self, k):
        return W.draw(self.law, np.random.default_rng(C.derive_seed(CELL, "practice", self.meta["seed"], k)), 1)[0][0]


def load_instance(raw, workdir):
    return Inst(raw, workdir)


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    out = {}
    for k, shp in TGT_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def evaluate(inst, params):
    P = check_params(params)
    X, Y = inst.grade
    with np.errstate(all="ignore"):
        pred = W.forward(TGT_SPEC, P, X)
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    Yf = Y.reshape(len(Y), -1)
    npix = Yf.shape[1]
    e2 = ((pred.reshape(len(Y), -1) - Yf) ** 2).sum(1)          # per-image squared error
    q, r = (Yf ** 2).sum(1), Yf.sum(1)                          # per-image sums for the variance denominator
    point = float(e2.sum() / ((Yf - Yf.mean()) ** 2).sum())
    boots = []
    for idx in C.boot_indices(len(X), N_BOOT):                  # image bootstrap
        db = q[idx].sum(1) - r[idx].sum(1) ** 2 / (idx.shape[1] * npix)
        boots.append(e2[idx].sum(1) / db)
    boots = np.concatenate(boots)
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    ref = float(inst.meta["reference_relmse"])
    gate = GATE_FACTOR * ref
    success = point <= gate
    borderline = ci[0] <= gate <= ci[1]
    score = float(np.clip(math.log(max(point, 1e-12)) / math.log(ref), 0.0, 1.0)) if point < 1 else 0.0
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "rel_mse": point, "rel_mse_ci95": ci, "gate": gate, "ratio_to_reference": point / ref,
            "reference_rel_mse": ref, "gate_factor": GATE_FACTOR, "n_grade": int(len(X))}


def reference_params(inst):
    return inst.reference()


# ----------------------------------------------------------------------------------------------- public API
_LAYER_TEXT = {
    ("conv", (4, 4), (2, 2), (1, 1)): "Conv2d({ci}->{co}, kernel 4x4, stride 2, padding 1){act}, {hw}",
    ("conv", (3, 5), (2, 2), (1, 2)): "Conv2d({ci}->{co}, kernel (3,5) = 3 rows x 5 columns, stride 2, padding (1,2)){act}, {hw}",
    ("conv", (3, 3), (1, 1), (1, 1)): "Conv2d({ci}->{co}, kernel 3x3, stride 1, padding 1){act}, {hw}",
    ("conv", (1, 3), (1, 1), (0, 1)): "Conv2d({ci}->{co}, kernel (1,3), stride 1, padding (0,1)){act}, {hw}",
    ("convT", (4, 4), (2, 2), (1, 1)): "ConvTranspose2d({ci}->{co}, kernel 4x4, stride 2, padding 1){act}, {hw}",
    ("conv", (3, 1), (1, 1), (1, 0)): "Conv2d({ci}->{co}, kernel (3,1), stride 1, padding (1,0)){act}, {hw}",
    ("up2conv", (3, 3), (1, 1), (1, 1)): "nearest-neighbour upsampling x2 then Conv2d({ci}->{co}, kernel 3x3, stride 1, padding 1){act}, {hw}",
}


def _arch_text(spec):
    hw = W.shapes_hw(spec)
    rows = []
    for i, (nm, (kind, k, s_, p, ci, co, act)) in enumerate(zip(W.NAMES, spec)):
        (h0, w0), (h1, w1) = hw[i], hw[i + 1]
        size = f"{h0}x{w0} -> {h1}x{w1}" if (h0, w0) != (h1, w1) else f"{h1}x{w1}"
        a = " + ReLU" if act == "relu" else ", NO activation"
        rows.append(f"{nm}: " + _LAYER_TEXT[(kind, k, s_, p)].format(ci=ci, co=co, act=a, hw=size))
    return "; ".join(rows)


def _shapes_text(shapes):
    return ", ".join(f"{k} {list(v)}" for k, v in shapes.items())


def describe(inst):
    m = inst.meta
    ref = m.get("reference_relmse")
    gate = None if ref is None else GATE_FACTOR * ref
    return (
        "TASK (compress a convolutional autoencoder). SOURCE: a trained convolutional autoencoder for 16x16 one-channel "
        "images, PyTorch NCHW conventions, float64, 8 layers applied in order (3 encoder, 5 decoder): "
        + _arch_text(SRC_SPEC) + ". "
        "Conv2d with weight w [out, in, kh, kw], stride (sh, sw), zero padding (ph, pw): "
        "z[o,y,x] = b[o] + sum_{i,dy,dx} w[o,i,dy,dx] * in[i, sh*y+dy-ph, sw*x+dx-pw] (out-of-range input = 0); "
        "output size floor((H+2ph-kh)/sh)+1. ConvTranspose2d with weight w [in, out, 4, 4], stride 2, padding 1: "
        "z[o,Y,X] = b[o] + sum over i, y, x, dy, dx with Y = 2y-1+dy and X = 2x-1+dx of w[i,o,dy,dx] * in[i,y,x] "
        "(output 2H x 2W). Nearest upsampling: u[c,Y,X] = a[c, floor(Y/2), floor(X/2)]. ReLU(v) = max(v, 0). "
        f"Source arrays: {_shapes_text(SRC_SHAPES)} (parameters: {W.count_text(SRC_SPEC)}), and law [{W.N_LAW}]. The "
        "source was trained to map a noisy law image to an undisclosed per-instance stylisation of the clean image "
        "(a fixed 3x3 filter, contrast and offset); it is lossy (4x4x4 code), and you must reproduce ITS outputs, not "
        "clean images. "
        "INPUT LAW (public procedure; its 11 parameters are the source array law = (p_rect, p_ellipse, p_stroke, size_lo, "
        "size_hi, int_lo, int_hi, bg_lo, bg_hi, noise_sd, stroke_halfwidth) and differ between instances): pixel "
        "(row r, column c), r, c = 0..15, has centre (y, x) = (r+0.5, c+0.5). Start from a constant background "
        "beta ~ U(bg_lo, bg_hi). Then paint 3 shapes in order, each overwriting the pixels it covers with its intensity "
        "v ~ U(int_lo, int_hi): type = rectangle, ellipse or stroke with probabilities (p_rect, p_ellipse, p_stroke); "
        "centre cx, cy ~ U(2, 14); half-sizes w, h ~ U(size_lo, size_hi); angle theta ~ U(0, pi); all independent. "
        "A rectangle covers the pixels with |x-cx| <= w and |y-cy| <= h; an ellipse those with "
        "((x-cx)/w)^2 + ((y-cy)/h)^2 <= 1; a stroke those within Euclidean distance stroke_halfwidth of the segment "
        "with centre (cx, cy), direction (cos theta, sin theta) and half-length w+h. Finally add independent "
        "N(0, noise_sd^2) noise to every pixel; the source's input is this noisy image (shape [1,1,16,16], values not "
        "clipped). "
        "TARGET (5x smaller): the same encoder at half width and a 2-layer decoder, 5 layers applied in order with the "
        "same equations: " + _arch_text(TGT_SPEC) + f"; {N_TGT_PARAMS} parameters ({W.count_text(TGT_SPEC)}); arrays "
        f"{_shapes_text(TGT_SHAPES)}. Emit exactly these 10 arrays. "
        f"METRIC: relMSE = sum_(n,pixels) (t(x_n) - s(x_n))^2 / sum_(n,pixels) (s(x_n) - mean_s)^2 over {N_GRADE} "
        "private law draws x_n of THIS instance's law (never served by forward), s = source output, t = target output, "
        "mean_s = the mean of all source output pixels; outputting that constant scores 1.0. "
        f"GATE: relMSE <= {GATE_FACTOR:.2f} x R_ref, where R_ref is the relMSE reached on the same instance by the task "
        "authors' reusable reference recipe (written in the same recipe language and replayed like yours). "
        + (f"On THIS instance R_ref = {ref:.5f}, so the gate is relMSE <= {gate:.5f}. " if gate is not None else "")
        + "On each fresh instance the gate is the same factor times that instance's own R_ref. An image-bootstrap 95% "
        "CI of relMSE that straddles the gate is 'borderline' and does not count as a primary pass. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained sources of the same "
        "architecture, each with its own law parameters; >= 80% of them must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe must NOT pass this instance). The recipe language has no "
        "randomness and no loops: any data and any optimisation must be computed or unrolled inside the recipe from "
        "source[...] (weights and law) and instance-independent constants. Forward outputs are rounded to 10 "
        "significant digits.")


def public(inst):
    m = inst.meta
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "8-layer convolutional autoencoder 16x16x1 -> 16x16x1 from the source arrays (equations above)",
            "candidate": "the 5-layer target autoencoder built from your recipe's params, same equations",
        },
        "input_protocol": ("forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either an "
                           "explicit image: 16 lists of 16 finite numbers with |v| <= 10 (row-major), or "
                           "{\"kind\":\"sample\",\"id\":k} (0<=k<1000000) = public practice draw k from this instance's "
                           "law (disjoint from the grading draws; its pixels are not returned). Returns, per model, "
                           "{\"outputs\": [16x16 reconstruction per item]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC_PARAMS, "target": N_TGT_PARAMS},
        "input_law": "procedural 16x16 images (background + 3 painted rectangles/ellipses/strokes + Gaussian noise); its 11 parameters = source['law']",
        "success_criteria": {"rel_mse_max": None if m.get("reference_relmse") is None else GATE_FACTOR * m["reference_relmse"],
                             "gate_factor_times_reference": GATE_FACTOR,
                             "reference_rel_mse_this_instance": m.get("reference_relmse"),
                             "grading_draws": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def _parse_images(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 1_000_000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<1000000')
            rows.append(inst.practice(it["id"]))
        elif isinstance(it, list):
            a = np.asarray(it, dtype=object)
            try:
                v = np.asarray(it, dtype=np.float64)
            except (TypeError, ValueError):
                raise ValueError("an explicit image must be 16 lists of 16 numbers")
            if v.shape != (16, 16) or any(isinstance(x, bool) for x in a.ravel()):
                raise ValueError("an explicit image must be 16 lists of 16 numbers")
            if not np.all(np.isfinite(v)) or np.abs(v).max() > 10:
                raise ValueError("explicit pixels must be finite with |v| <= 10")
            rows.append(v)
        else:
            raise ValueError("each input must be an image (16 lists of 16 numbers) or a practice descriptor")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_parse_images(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _parse_images(inst, inputs)
    if model == "source":
        Y = W.forward(SRC_SPEC, inst.src, X)
    elif model == "candidate":
        Y = W.forward(TGT_SPEC, check_params(params), X)
    else:
        raise ValueError(f"unknown model {model}")
    rnd = lambda v: float(f"{v:.10g}") if np.isfinite(v) else None
    return {"outputs": [[[rnd(v) for v in row] for row in img] for img in Y]}


# ----------------------------------------------------------------------------------------------- baselines
def closed_forms(inst):
    src, law, seed = inst.src, inst.law, inst.meta["seed"]
    rng = np.random.default_rng(C.derive_seed(CELL, "closed-form", seed))
    Xf, _ = W.draw(law, rng, SHORT["n"])                    # fitting draws (also the short-fit data)
    Yf = W.forward(SRC_SPEC, src, Xf)
    Xv, _ = W.draw(law, rng, 1024)                          # selection draws (not the grading draws)
    Yv = W.forward(SRC_SPEC, src, Xv)
    out = {}
    out["zeros"] = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    cm = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    cm["d2_b"] = np.array([float(Yf.mean())])
    out["constant_mean"] = cm
    copy, svd = W.encoder_variants(SRC_SPEC, TGT_SPEC, src, Xf)
    rnd_dec = W.hash_init_params(TGT_SPEC, (3, 4))
    match, dec = W.TGT_MATCH, {3, 4}
    # channel pruning: pruned encoder copy, random decoder with its LAST layer refitted by least squares
    out["prune_copy_lastlayer_ls"] = W.match_ls(SRC_SPEC, TGT_SPEC, match, src, Xf, fit={4}, init={**copy, **rnd_dec})
    # pruned encoder copy + least-squares decoder (each decoder layer fitted to its matched source layer)
    out["prune_copy_decoder_ls"] = W.match_ls(SRC_SPEC, TGT_SPEC, match, src, Xf, fit=dec, init=copy)
    # SVD (activation-PCA) channel merge of the encoder + least-squares decoder
    out["svd_merge_decoder_ls"] = W.match_ls(SRC_SPEC, TGT_SPEC, match, src, Xf, fit=dec, init=svd)
    # sequential per-layer least squares everywhere (data-driven channel pruning; the reference recipe's start)
    out["prune_seq_ls"] = W.match_ls(SRC_SPEC, TGT_SPEC, match, src, Xf)
    return out, (Xf, Yf, Xv, Yv)


def baselines(inst):
    out, (Xf, Yf, Xv, Yv) = closed_forms(inst)
    cands = {k: v for k, v in out.items() if k not in ("zeros", "constant_mean")}
    val = {k: rel_mse(W.forward(TGT_SPEC, v, Xv), Yv) for k, v in cands.items()}
    P0 = cands[min(val, key=val.get)]
    best = None
    for lr in SHORT["adam_lrs"]:
        P = W.adam_full_batch(TGT_SPEC, P0, Xf, Yf, SHORT["adam_steps"], lr)
        e = rel_mse(W.forward(TGT_SPEC, P, Xv), Yv)
        if best is None or e < best[0]:
            best = (e, P)
    out["short_fit_adam40_fullbatch_2048"] = best[1]
    n = SHORT["lm_n"]
    out["short_fit_lm20_scales_biases_512"] = W.lm_scales_biases(TGT_SPEC, P0, Xf[:n], Yf[:n], SHORT["lm_steps"])
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(iid, seed, workdir, with_reference):
    return make_instance(iid, seed, workdir, with_reference)


def build_bank(seed, workdir):
    workdir = Path(workdir)
    if os.environ.get("W5_CAE_REUSE") == "1" and (workdir / "bank.json").exists():
        # re-prepare after a gate-factor change: the instances do not depend on the factor (deterministic build)
        bank = json.loads((workdir / "bank.json").read_text())
        for raw in [bank["primary"]] + bank["fresh"]:
            raw["meta"]["gate"] = GATE_FACTOR * raw["meta"]["reference_relmse"]
        bank["calibration"]["gate_factor"] = GATE_FACTOR
        bank["calibration"]["reused_build"] = True
        return bank
    t = C.Timer()
    jobs = [("primary", C.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(f"fresh{i}", C.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [("wrong", C.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False)]
    res = C.run_jobs(_job, jobs, workers=int(os.environ.get("W5_CAE_WORKERS", "2")))
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": t.wall(),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_relmse": [r["meta"].get("reference_relmse") for r in res[:11]],
                            "gate_factor": GATE_FACTOR, "reference_cfg": REF, "teacher_cfg": TEACH}}


def _raw_from_files(iid, seed, workdir):
    """rebuild an instance record from its saved files (calibration re-runs; build CPU time not re-measured)."""
    workdir = Path(workdir)
    files = {"source": f"{iid}/source.npz", "grade": f"{iid}/grade.npz", "reference": f"{iid}/reference.npz"}
    src = C.load_npz(workdir, files["source"])
    law = np.asarray(src["law"], np.float64)
    Xc, Yc = W.draw(law, np.random.default_rng(C.derive_seed(CELL, "check", seed)), 1024)
    z = C.load_npz(workdir, files["grade"])
    ref = C.load_npz(workdir, files["reference"])
    R = rel_mse(W.forward(TGT_SPEC, ref, z["X"]), z["Y"])
    style = W.sample_style(np.random.default_rng(C.derive_seed(CELL, "style", seed)))
    meta = {"seed": int(seed), "law": [float(v) for v in law],
            "source_vs_styled_clean_relmse": rel_mse(W.forward(SRC_SPEC, src, Xc), W.style_apply(Yc, style)),
            "noisy_vs_clean_relmse": rel_mse(Xc, Yc),
            "reference_relmse": R, "gate": GATE_FACTOR * R, "identity_relmse": rel_mse(z["X"], z["Y"]),
            "build_cpu_seconds": None, "reused_files": True}
    return {"id": iid, "files": files, "meta": meta}


def medium_recipes():
    """calibration-only witnesses (NOT baselines): reusable recipes written independently of the reference."""
    from . import _w5_cae_medium as MED
    return {"medium_independent_recipe": MED.build()[0]}


def calibrate(seeds, workdir, medium=None):
    """medium: dict name -> reusable recipe (default: the independently written medium-effort recipe)."""
    medium = medium_recipes() if medium is None else medium
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    jobs = [(f"calib{s}", C.derive_seed(CELL, "calib", s), str(workdir), True) for s in seeds]
    if os.environ.get("W5_CAE_REUSE") == "1" and all((workdir / j[0] / "reference.npz").exists() for j in jobs):
        raws = [_raw_from_files(j[0], j[1], workdir) for j in jobs]      # instances already built (deterministic)
    else:
        raws = C.run_jobs(_job, jobs, workers=int(os.environ.get("W5_CAE_WORKERS", "2")))
    insts = [Inst(r, workdir) for r in raws]
    rows = []
    for s, inst in zip(seeds, insts):
        t = C.Timer()
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in ("success", "borderline", "rel_mse", "rel_mse_ci95", "ratio_to_reference")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        med = {}
        for name, rec in (medium or {}).items():
            try:
                r = evaluate(inst, C.run_recipe(rec, source_arrays(inst), TGT_SHAPES))
                med[name] = {k: r[k] for k in ("success", "borderline", "rel_mse", "ratio_to_reference")}
            except Exception as exc:
                med[name] = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
        rows.append({"seed": s, "instance_seed": inst.meta["seed"], "meta": inst.meta,
                     "reference": {k: ref[k] for k in ("success", "borderline", "rel_mse", "rel_mse_ci95", "gate")},
                     "baselines": bl, "medium_witnesses": med, "eval_seconds": t.wall()})
        print(json.dumps({"seed": s, "ref": ref["rel_mse"], "gate": ref["gate"],
                          "baselines": {k: round(v.get("ratio_to_reference", 99), 3) for k, v in bl.items()},
                          "medium": {k: round(v.get("ratio_to_reference", 99), 3) for k, v in med.items()}}), flush=True)
    for i, inst in enumerate(insts):   # wrong source: instance j's reference output graded on instance i
        j = (i + 1) % len(insts)
        rows[i]["other_instance_reference_ratio"] = evaluate(inst, insts[j].reference())["ratio_to_reference"]
    summary = {"cell": CELL, "gate_factor": GATE_FACTOR, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    from weight_hunt.harbor.common import plain
    (workdir / "calibration.json").write_text(json.dumps(plain(summary), indent=1))
    return summary
