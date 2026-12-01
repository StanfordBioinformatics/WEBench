"""Shared code for the WEB round-5 COMPRESS cell w5_compress_cae (asymmetric convolutional autoencoder).

Not a cell module (leading underscore: skipped by cells.discover()).  NumPy only at import time (the verifier image has
no torch); torch is imported lazily for source training and the short-fit baselines.

Contents
- architecture: the asymmetric CAE (3 encoder + 5 decoder layers, rectangular kernels, strides, a transposed conv and an
  upsample+conv layer) as layer specs; source widths and the smaller target widths; parameter counts;
- the public procedural image law (painted rectangles / ellipses / strokes + Gaussian noise) with per-instance law
  parameters, as NumPy (private grading draws use a NumPy RNG) and as recipe expressions (sin-hash uniforms);
- NumPy forward passes (NHWC im2col) used for grading;
- the reusable REFERENCE recipe generator: in-recipe law pool, in-recipe source forward (teacher), and an unrolled
  minibatch Adam distillation of the target with hand-written backprop (dense scatter formulation);
- closed-form / short-fit baselines.
"""
from __future__ import annotations

import math

import numpy as np

from . import _w4_compress_common as C

f = C.fnum
IMG = 16
NAMES = ("e1", "e2", "e3", "d1", "d2", "d3", "d4", "d5")
# kind, kernel (h, w), stride, padding, activation  -- channel widths are given separately
LAYOUT = (
    ("conv", (4, 4), (2, 2), (1, 1), "relu"),     # e1 16x16x1 -> 8x8
    ("conv", (3, 5), (2, 2), (1, 2), "relu"),     # e2 8x8 -> 4x4 (rectangular 3x5)
    ("conv", (3, 3), (1, 1), (1, 1), "lin"),      # e3 4x4 code (linear)
    ("conv", (1, 3), (1, 1), (0, 1), "relu"),     # d1 4x4 (1x3)
    ("convT", (4, 4), (2, 2), (1, 1), "relu"),    # d2 transposed conv 4x4 -> 8x8
    ("conv", (3, 1), (1, 1), (1, 0), "relu"),     # d3 8x8 (3x1)
    ("conv", (3, 3), (1, 1), (1, 1), "relu"),     # d4 8x8
    ("up2conv", (3, 3), (1, 1), (1, 1), "lin"),   # d5 nearest-upsample x2 + 3x3 conv -> 16x16x1 (linear)
)
SRC_WIDTHS = (8, 12, 4, 12, 12, 8, 8)
# TARGET: the same 3-layer encoder at half width (same code 4x4x4) and a 2-layer decoder
TGT_LAYOUT = (
    ("conv", (4, 4), (2, 2), (1, 1), "relu"),     # e1 16x16x1 -> 8x8
    ("conv", (3, 5), (2, 2), (1, 2), "relu"),     # e2 8x8 -> 4x4
    ("conv", (3, 3), (1, 1), (1, 1), "lin"),      # e3 4x4 code (linear)
    ("convT", (4, 4), (2, 2), (1, 1), "relu"),    # d1 transposed conv 4x4 -> 8x8
    ("up2conv", (3, 3), (1, 1), (1, 1), "lin"),   # d2 nearest-upsample x2 + 3x3 conv -> 16x16x1
)
TGT_WIDTHS = (4, 6, 4, 6)
TGT_MATCH = (0, 1, 2, 4, 7)    # source layer whose (kept) pre-activation each target layer imitates in closed forms


def make_spec(widths, layout=LAYOUT):
    out, cin = [], 1
    for (kind, k, s, p, act), co in zip(layout, list(widths) + [1]):
        out.append((kind, k, s, p, cin, co, act))
        cin = co
    return tuple(out)


SRC_SPEC = make_spec(SRC_WIDTHS)
TGT_SPEC = make_spec(TGT_WIDTHS, TGT_LAYOUT)


def param_shapes(spec):
    out = {}
    for nm, (kind, (kh, kw), _, _, ci, co, _) in zip(NAMES, spec):
        out[f"{nm}_w"] = (ci, co, kh, kw) if kind == "convT" else (co, ci, kh, kw)
        out[f"{nm}_b"] = (co,)
    return out


def n_params(spec):
    return sum(math.prod(s) for s in param_shapes(spec).values())


def out_hw(layer, H, W):
    kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = layer
    if kind == "conv":
        return (H + 2 * ph - kh) // sh + 1, (W + 2 * pw - kw) // sw + 1
    if kind == "convT":
        return (H - 1) * sh - 2 * ph + kh, (W - 1) * sw - 2 * pw + kw
    if kind == "up2conv":
        return 2 * H + 2 * ph - kh + 1, 2 * W + 2 * pw - kw + 1
    raise ValueError(kind)


def shapes_hw(spec, H=IMG, W=IMG):
    hw = [(H, W)]
    for L in spec:
        hw.append(out_hw(L, *hw[-1]))
    return hw


# ============================================================================================ the public image law
LAW_FIELDS = ("p_rect", "p_ellipse", "p_stroke", "size_lo", "size_hi", "int_lo", "int_hi", "bg_lo", "bg_hi",
              "noise_sd", "stroke_halfwidth")
N_LAW = len(LAW_FIELDS)


def sample_law(rng):
    """per-instance law parameters (private meta-distribution; the drawn values are a PUBLIC source array).  Half of
    the laws paint bright shapes on a dark background, half dark shapes on a bright background."""
    probs = 0.1 + 0.7 * rng.dirichlet([1.0, 1.0, 1.0])
    s_lo = rng.uniform(1.0, 2.5)
    s_hi = s_lo + rng.uniform(1.0, 4.0)
    if rng.random() < 0.5:     # bright shapes on a dark background
        bg_lo = rng.uniform(0.0, 0.2)
        bg_hi = bg_lo + rng.uniform(0.05, 0.25)
        i_lo = rng.uniform(0.45, 0.7)
        i_hi = min(1.0, i_lo + rng.uniform(0.1, 0.3))
    else:                      # dark shapes on a bright background
        bg_hi = rng.uniform(0.8, 1.0)
        bg_lo = bg_hi - rng.uniform(0.05, 0.25)
        i_hi = rng.uniform(0.3, 0.55)
        i_lo = max(0.0, i_hi - rng.uniform(0.1, 0.3))
    sd = rng.uniform(0.02, 0.2)
    th = rng.uniform(0.5, 1.2)
    return np.array([probs[0], probs[1], probs[2], s_lo, s_hi, i_lo, i_hi, bg_lo, bg_hi, sd, th], dtype=np.float64)


def render(law, U, Z):
    """U (n, 22) uniforms in [0,1), Z (n,16,16) standard normals -> (noisy x, clean image), each (n,16,16).
    U[:,0] background; shape j=0,1,2 uses U[:, 1+7j : 8+7j] = (type, cx, cy, w, h, intensity, angle)."""
    n = U.shape[0]
    gx = np.reshape(np.arange(IMG, dtype=np.float64), (1, 1, IMG)) + 0.5
    gy = np.reshape(np.arange(IMG, dtype=np.float64), (1, IMG, 1)) + 0.5
    img = np.reshape(law[7] + (law[8] - law[7]) * U[:, 0], (n, 1, 1)) + 0 * gx * gy
    for j in range(3):
        F = lambda q: np.reshape(U[:, 1 + 7 * j + q], (n, 1, 1))
        w = law[3] + (law[4] - law[3]) * F(3)
        h = law[3] + (law[4] - law[3]) * F(4)
        dx = gx - (2 + 12 * F(1))
        dy = gy - (2 + 12 * F(2))
        th = math.pi * F(6)
        ex, ey = np.cos(th), np.sin(th)
        pr = np.clip(dx * ex + dy * ey, -(w + h), w + h)
        rect = (np.abs(dx) <= w) * (np.abs(dy) <= h)
        ell = ((dx / w) ** 2 + (dy / h) ** 2) <= 1
        st = ((dx - pr * ex) ** 2 + (dy - pr * ey) ** 2) <= law[10] ** 2
        m = np.where(F(0) < law[0], rect, np.where(F(0) < law[0] + law[1], ell, st))
        img = np.where(m, law[5] + (law[6] - law[5]) * F(5), img)
    return img + law[9] * Z, img


def draw(law, rng, n):
    return render(law, rng.random((n, 22)), rng.standard_normal((n, IMG, IMG)))


# ---- the same law inside a recipe (sin-hash uniforms + Box-Muller); exact NumPy mirror below
HU1 = (12.9898, 78.233, 43758.5453)
HU2 = (39.3468, 11.135, 24634.6345)
HU3 = (63.7264, 10.873, 73156.8473)


def law_lets(R, N, off, pfx="p"):
    """the public law inside a recipe: N images from source['law'] (sin-hash uniforms + Box-Muller); 6 lets."""
    L = [f"source['law'][{i}]" for i in range(N_LAW)]
    R.let(f"{pfx}uu", C.hash_u_expr(f"(np.reshape(np.arange({N * 22}),({N},22))+{f(off)})", *HU1))
    gx = "(np.reshape(np.arange(16),(1,1,16))+0.5)"
    gy = "(np.reshape(np.arange(16),(1,16,1))+0.5)"
    img = f"(np.reshape({L[7]}+({L[8]}-{L[7]})*{pfx}uu[:,0],({N},1,1))+0*{gx}*{gy})"
    for j in range(3):
        F = lambda q: f"np.reshape({pfx}uu[:,{1 + 7 * j + q}],({N},1,1))"
        w = f"({L[3]}+({L[4]}-{L[3]})*{F(3)})"
        h = f"({L[3]}+({L[4]}-{L[3]})*{F(4)})"
        dx = f"({gx}-(2+12*{F(1)}))"
        dy = f"({gy}-(2+12*{F(2)}))"
        th = f"(3.141592653589793*{F(6)})"
        ex, ey = f"np.cos({th})", f"np.sin({th})"
        pr = f"np.clip({dx}*{ex}+{dy}*{ey},-({w}+{h}),{w}+{h})"
        rect = f"((np.abs({dx})<={w})*(np.abs({dy})<={h}))"
        ell = f"((({dx}/{w})**2+({dy}/{h})**2)<=1)"
        st = f"((({dx}-{pr}*{ex})**2+({dy}-{pr}*{ey})**2)<={L[10]}**2)"
        m = f"np.where({F(0)}<{L[0]},{rect},np.where({F(0)}<{L[0]}+{L[1]},{ell},{st}))"
        v = f"({L[5]}+({L[6]}-{L[5]})*{F(5)})"
        R.let(f"{pfx}im{j}", f"np.where({m},{v},{img})")
        img = f"{pfx}im{j}"
    R.let(f"{pfx}zi", f"np.reshape(np.arange({N * 256}),({N},16,16))+{f(off + 0.5)}")
    R.let(f"{pfx}x", f"{img}+{L[9]}*np.sqrt(-2.0*np.log(np.maximum({C.hash_u_expr(pfx + 'zi', *HU2)},1e-12)))"
                     f"*np.cos(6.283185307179586*{C.hash_u_expr(pfx + 'zi', *HU3)})")
    return f"{pfx}x"


def law_hash_np(law, N, off):
    ii = np.reshape(np.arange(N * 22, dtype=np.float64), (N, 22)) + off
    U = C.hash_u_np(ii, *HU1)
    zi = np.reshape(np.arange(N * 256, dtype=np.float64), (N, 16, 16)) + off + 0.5
    Z = np.sqrt(-2.0 * np.log(np.maximum(C.hash_u_np(zi, *HU2), 1e-12))) * np.cos(6.283185307179586 * C.hash_u_np(zi, *HU3))
    return render(law, U, Z)


# ============================================================================================ NumPy forward (NHWC)
def torch_to_wm(L, w):
    """(K*ci, co) patch-weight matrix (rows (dy, dx, ci)) of a layer; convT uses the flipped kernel on the dilated input."""
    kind, (kh, kw), _, _, ci, co, _ = L
    if kind == "convT":
        return np.ascontiguousarray(np.asarray(w)[:, :, ::-1, ::-1].transpose(2, 3, 0, 1)).reshape(kh * kw * ci, co)
    return np.ascontiguousarray(np.asarray(w).transpose(2, 3, 1, 0)).reshape(kh * kw * ci, co)


def wm_to_torch(L, Wm):
    kind, (kh, kw), _, _, ci, co, _ = L
    Wk = np.asarray(Wm).reshape(kh, kw, ci, co)
    if kind == "convT":
        return np.ascontiguousarray(Wk[::-1, ::-1].transpose(2, 3, 0, 1))
    return np.ascontiguousarray(Wk.transpose(3, 2, 0, 1))


def patches(L, X):
    """im2col patches (n*Ho*Wo, K*ci) of layer L on NHWC X, and (Ho, Wo)."""
    kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
    n, H, W, Cc = X.shape
    if kind == "up2conv":
        X = np.repeat(np.repeat(X, 2, axis=1), 2, axis=2)
        n, H, W, Cc = X.shape
    if kind == "convT":
        Xd = np.zeros((n, (H - 1) * sh + 1, (W - 1) * sw + 1, Cc))
        Xd[:, ::sh, ::sw, :] = X
        qh, qw = kh - 1 - ph, kw - 1 - pw
        Xp = np.pad(Xd, ((0, 0), (qh, qh), (qw, qw), (0, 0)))
        Ho, Wo = Xp.shape[1] - kh + 1, Xp.shape[2] - kw + 1
        cols = np.concatenate([Xp[:, dy:dy + Ho, dx:dx + Wo, :] for dy in range(kh) for dx in range(kw)], axis=3)
    else:
        Xp = np.pad(X, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
        Ho, Wo = (H + 2 * ph - kh) // sh + 1, (W + 2 * pw - kw) // sw + 1
        cols = np.concatenate([Xp[:, dy:dy + sh * (Ho - 1) + 1:sh, dx:dx + sw * (Wo - 1) + 1:sw, :]
                               for dy in range(kh) for dx in range(kw)], axis=3)
    return cols.reshape(-1, cols.shape[-1]), (Ho, Wo)


def forward_layers(spec, P, X):
    """P: dict name -> array (torch layout).  X (n,16,16).  Returns list of (input, pre-activation, activation) NHWC."""
    a = np.asarray(X, np.float64)[..., None]
    out = []
    for nm, L in zip(NAMES, spec):
        cols, (Ho, Wo) = patches(L, a)
        z = (cols @ torch_to_wm(L, P[f"{nm}_w"]) + P[f"{nm}_b"]).reshape(len(a), Ho, Wo, -1)
        an = np.maximum(z, 0) if L[6] == "relu" else z
        out.append((a, z, an))
        a = an
    return out


def forward(spec, P, X, chunk=1024):
    X = np.asarray(X, np.float64)
    res = []
    for i in range(0, len(X), chunk):
        res.append(forward_layers(spec, P, X[i:i + chunk])[-1][2][..., 0])
    return np.concatenate(res) if res else np.zeros((0, IMG, IMG))


# ============================================================================================ recipe pieces
def teacher_lets(R, spec, xname, N, pfx="t"):
    """In-recipe source forward on the pool (NHWC; one let per layer, each storing the activation already padded /
    upsampled for the next layer; convolutions as sums over kernel taps of strided slices times weight slices; the
    transposed convolution in sub-pixel form).  Returns the name of the (N, 256) output let; f'{pfx}0' is the padded
    input pool."""
    hw = shapes_hw(spec)

    def prep(expr, i):
        if i >= len(spec):
            return expr
        kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = spec[i]
        if kind == "conv":
            return f"np.pad({expr},((0,0),({ph},{ph}),({pw},{pw}),(0,0)))"
        if kind == "up2conv":
            return f"np.pad(np.repeat(np.repeat({expr},2,axis=1),2,axis=2),((0,0),({ph},{ph}),({pw},{pw}),(0,0)))"
        if kind == "convT":
            return f"np.pad({expr},((0,0),(1,1),(1,1),(0,0)))"
        raise ValueError(kind)

    cur = R.let(f"{pfx}0", prep(f"np.reshape({xname},({N},16,16,1))", 0))
    for i, (nm, L) in enumerate(zip(NAMES, spec)):
        kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
        Ho, Wo = hw[i + 1]
        H, W = hw[i]
        if kind in ("conv", "up2conv"):
            terms = []
            for dy in range(kh):
                for dx in range(kw):
                    sl = f"{cur}[:,{dy}:{dy + sh * (Ho - 1) + 1}:{sh},{dx}:{dx + sw * (Wo - 1) + 1}:{sw},:]"
                    terms.append(f"np.reshape({sl},({N * Ho * Wo},{ci}))@np.transpose(source['{nm}_w'][:,:,{dy},{dx}])")
            z = f"np.reshape({'+'.join(terms)}+source['{nm}_b'],({N},{Ho},{Wo},{co}))"
        else:
            assert (kh, kw, sh, sw, ph, pw) == (4, 4, 2, 2, 1, 1)
            taps = {0: [(1, 0), (3, -1)], 1: [(2, 0), (0, 1)]}   # output parity r -> (kernel row, input offset)
            par = {}
            for r in (0, 1):
                for q in (0, 1):
                    terms = []
                    for dy, oy in taps[r]:
                        for dx, ox in taps[q]:
                            sl = f"{cur}[:,{1 + oy}:{1 + oy + H},{1 + ox}:{1 + ox + W},:]"
                            terms.append(f"np.reshape({sl},({N * H * W},{ci}))@source['{nm}_w'][:,:,{dy},{dx}]")
                    par[r, q] = f"np.reshape({'+'.join(terms)}+source['{nm}_b'],({N},{H},{W},{co}))"
            z = (f"np.reshape(np.stack([np.stack([{par[0, 0]},{par[0, 1]}],axis=3),np.stack([{par[1, 0]},{par[1, 1]}],axis=3)],"
                 f"axis=2),({N},{2 * H},{2 * W},{co}))")
        a = f"np.maximum({z},0)" if act == "relu" else z
        if i == len(spec) - 1:
            cur = R.let(f"{pfx}y", f"np.reshape({a},({N},{Ho * Wo * co}))")
        else:
            cur = R.let(f"{pfx}{i + 1}", prep(a, i + 1))
    return cur


def scatter_np(L, H, W):
    """S (K, H*W*Ho*Wo): S[k, pin*HoWo + pout] = 1 iff input pixel pin feeds output pixel pout through kernel tap k."""
    kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
    Ho, Wo = out_hw(L, H, W)
    k = np.arange(kh * kw)[:, None]
    dy, dx = k // kw, k % kw
    j = np.arange(H * W * Ho * Wo)[None, :]
    pin, pout = j // (Ho * Wo), j % (Ho * Wo)
    yi, xi, Y, X = pin // W, pin % W, pout // Wo, pout % Wo
    if kind == "conv":
        S = (yi == sh * Y + dy - ph) & (xi == sw * X + dx - pw)
    elif kind == "convT":
        S = (Y == sh * yi - ph + dy) & (X == sw * xi - pw + dx)
    else:
        S = (yi == (Y + dy - ph) // 2) & (xi == (X + dx - pw) // 2) & (Y + dy - ph >= 0) & (Y + dy - ph < 2 * H) \
            & (X + dx - pw >= 0) & (X + dx - pw < 2 * W)
    return S.astype(np.float64)


def scatter_expr(L, H, W):
    kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
    Ho, Wo = out_hw(L, H, W)
    K, n = kh * kw, H * W * Ho * Wo
    k = f"np.reshape(np.arange({K}),({K},1))"
    dy, dx = f"({k}//{kw})", f"({k}%{kw})"
    j = f"np.reshape(np.arange({n}),(1,{n}))"
    pin, pout = f"({j}//{Ho * Wo})", f"({j}%{Ho * Wo})"
    yi, xi = f"({pin}//{W})", f"({pin}%{W})"
    Y, X = f"({pout}//{Wo})", f"({pout}%{Wo})"
    if kind == "conv":
        return f"({yi}=={sh}*{Y}+{dy}-{ph})*({xi}=={sw}*{X}+{dx}-{pw})"
    if kind == "convT":
        return f"({Y}=={sh}*{yi}-{ph}+{dy})*({X}=={sw}*{xi}-{pw}+{dx})"
    return (f"({yi}==({Y}+{dy}-{ph})//2)*({xi}==({X}+{dx}-{pw})//2)*({Y}+{dy}-{ph}>=0)*({Y}+{dy}-{ph}<{2 * H})"
            f"*({X}+{dx}-{pw}>=0)*({X}+{dx}-{pw}<{2 * W})")


def layer_dims(spec):
    hw = shapes_hw(spec)
    out = []
    for i, L in enumerate(spec):
        kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
        out.append(dict(i=i, kind=kind, K=kh * kw, kh=kh, kw=kw, sh=sh, sw=sw, ci=ci, co=co, act=act,
                        H=hw[i][0], W=hw[i][1], Ho=hw[i + 1][0], Wo=hw[i + 1][1],
                        HWi=hw[i][0] * hw[i][1], HWo=hw[i + 1][0] * hw[i + 1][1]))
    return out


def block_layout(spec):
    """theta layout: per layer a block Wa (K+1, ci*co): rows = kernel taps (dy, dx) then a virtual 'bias tap' whose
    ci=0 entries are the biases (entries ci>0 of that row are inert)."""
    D = layer_dims(spec)
    off, o = [], 0
    for d in D:
        n = (d["K"] + 1) * d["ci"] * d["co"]
        off.append((o, o + n))
        o += n
    return D, off, o


def blocks_from_params(spec, P):
    """theta vector from torch-layout params (for NumPy mirrors / inits)."""
    D, off, n = block_layout(spec)
    th = np.zeros(n)
    for d, nm in zip(D, NAMES):
        w = np.asarray(P[f"{nm}_w"])
        K, ci, co = d["K"], d["ci"], d["co"]
        if d["kind"] == "convT":
            Wk = w.transpose(2, 3, 0, 1).reshape(K, ci * co)
        else:
            Wk = w.transpose(2, 3, 1, 0).reshape(K, ci * co)
        Wa = np.zeros((K + 1, ci * co))
        Wa[:K] = Wk
        Wa[K, :co] = P[f"{nm}_b"]
        th[off[d["i"]][0]:off[d["i"]][1]] = Wa.ravel()
    return th


def params_from_blocks(spec, th):
    D, off, n = block_layout(spec)
    P = {}
    for d, nm in zip(D, NAMES):
        K, ci, co, kh, kw = d["K"], d["ci"], d["co"], d["kh"], d["kw"]
        Wa = np.asarray(th[off[d["i"]][0]:off[d["i"]][1]]).reshape(K + 1, ci * co)
        perm = (2, 3, 0, 1) if d["kind"] == "convT" else (3, 2, 0, 1)
        P[f"{nm}_w"] = np.ascontiguousarray(Wa[:K].reshape(kh, kw, ci, co).transpose(perm))
        P[f"{nm}_b"] = Wa[K, :co].copy()
    return P


# ============================================================================================ reference recipe
def _aug_scatter_expr(d, spec):
    L = spec[d["i"]]
    K, HWi, HWo = d["K"], d["HWi"], d["HWo"]
    s = scatter_expr(L, d["H"], d["W"])
    return (f"np.concatenate([np.concatenate([{s},np.zeros(({K},{HWo}))],axis=1),"
            f"np.concatenate([np.zeros((1,{HWi * HWo})),np.ones((1,{HWo}))],axis=1)],axis=0)")


def _dense_from_block(Wa, d, St):
    HWi, HWo, ci, co = d["HWi"] + 1, d["HWo"], d["ci"], d["co"]
    return (f"np.reshape(np.transpose(np.reshape({St}@{Wa},({HWi},{HWo},{ci},{co})),(0,2,1,3)),"
            f"({HWi * ci},{HWo * co}))")


def _block_grad(Aaug, G, d, Sa):
    HWi, HWo, ci, co = d["HWi"] + 1, d["HWo"], d["ci"], d["co"]
    return (f"({Sa}@np.reshape(np.transpose(np.reshape(np.transpose({Aaug})@{G},({HWi},{ci},{HWo},{co})),(0,2,1,3)),"
            f"({HWi * HWo},{ci * co})))")


def lr_at(cfg, k, T):
    fac = 0.5 * (1 + math.cos(math.pi * (k - 1) / T))
    if cfg["warm"] and k <= cfg["warm"]:
        fac *= k / cfg["warm"]
    return cfg["lr"] * fac


def init_theta_np(spec, gain=1.0, seed_off=7919.0):
    """the hash He-uniform init used by the reference recipe (exact NumPy mirror)."""
    D, off, n = block_layout(spec)
    th = np.zeros(n)
    for d in D:
        K, ci, co = d["K"], d["ci"], d["co"]
        m = K * ci * co
        o = off[d["i"]][0]
        u = (np.sin((np.arange(m, dtype=np.float64) + seed_off + o) * 12.9898 + 78.233) * 43758.5453) % 1.0
        fan = K * ci / (4 if d["kind"] == "convT" else 1)
        th[o:o + m] = (2 * u - 1) * gain * math.sqrt(6.0 / fan)
    return th


def build_reference(src_spec, tgt_spec, cfg):
    """Reusable reference recipe.  cfg: N (pool), B (batch), T (steps), lr, warm, b1, b2, eps, split, gsplit,
    adam ('std': gradient let + state let, 5 lets/step | 'delayed': gradient applied one step late, 4 lets/step),
    init_gain, law_off.  Returns (recipe dict, stats)."""
    R = C.RecipeBuilder()
    N, B, T = cfg["N"], cfg["B"], cfg["T"]
    assert N % B == 0
    D, off, P = block_layout(tgt_spec)
    L = len(tgt_spec)
    adam = cfg.get("adam", "std")
    xn = law_lets(R, N, cfg.get("law_off", 1000.0))
    if cfg.get("init", "hash") == "closed_form":
        yn, tnames = teacher_pre_lets(R, src_spec, xn, N)
    else:
        yn = teacher_lets(R, src_spec, xn, N)
    d0 = D[0]
    assert d0["kind"] == "conv" and d0["ci"] == 1 and tgt_spec[0][1:4] == src_spec[0][1:4]
    kh, kw, sh, sw, Ho, Wo = d0["kh"], d0["kw"], d0["sh"], d0["sw"], d0["Ho"], d0["Wo"]
    sl = ",".join(f"t0[:,{dy}:{dy + sh * (Ho - 1) + 1}:{sh},{dx}:{dx + sw * (Wo - 1) + 1}:{sw},:]"
                  for dy in range(kh) for dx in range(kw))
    R.let("c1", f"np.concatenate([np.reshape(np.concatenate([{sl}],axis=3),({N * Ho * Wo},{kh * kw})),"
                f"np.ones(({N * Ho * Wo},1))],axis=1)")
    for d in D[1:]:
        R.let(f"Sa{d['i']}", _aug_scatter_expr(d, tgt_spec))
        R.let(f"St{d['i']}", f"np.transpose(Sa{d['i']})")
        if f"EV{d['ci']}" not in R.names:
            R.let(f"EV{d['ci']}", f"np.concatenate([np.ones(({B},1)),np.zeros(({B},{d['ci'] - 1}))],axis=1)")
    if cfg.get("init", "hash") == "closed_form":
        closed_form_lets(R, src_spec, tgt_spec, cfg["match"], tnames, N, cfg["n_fit"], cfg.get("ridge", 1e-6), D, off)
    else:
        parts = []
        for d in D:
            K, ci, co = d["K"], d["ci"], d["co"]
            fan = K * ci / (4 if d["kind"] == "convT" else 1)
            m = K * ci * co
            o = off[d["i"]][0]
            u = f"((np.sin((np.arange({m})+{f(7919.0 + o)})*12.9898+78.233)*43758.5453)%1.0)"
            parts.append(f"(2*{u}-1)*{f(cfg.get('init_gain', 1.0) * math.sqrt(6.0 / fan))}")
            parts.append(f"np.zeros(({ci * co},))")
        R.let("th0", f"np.concatenate([{','.join(parts)}])")

    def blk(th, d):
        o0, o1 = off[d["i"]]
        return f"np.reshape({th}[{o0}:{o1}],({d['K'] + 1},{d['ci'] * d['co']}))"

    def mats(th):
        return ",".join(_dense_from_block(blk(th, d), d, f"St{d['i']}") for d in D[1:])

    nslot = 3 if adam == "std" else 4
    zeros = f"np.zeros(({P},))"
    if adam == "std":
        R.let("s0", f"[th0,{zeros},{zeros},{mats('th0')}]")
    else:
        R.let("s0", f"[th0,{zeros},{zeros},{zeros},{mats('th0')}]")
    b1, b2, eps = cfg["b1"], cfg["b2"], cfg["eps"]
    split, gsplit = cfg["split"], cfg["gsplit"]

    def M(S, i):
        return f"{S}[{nslot + i - 1}]"

    def fwd_layer(i, a_prev, S, s0):
        d = D[i]
        if i == 0:
            z = f"np.reshape(c1[{s0 * Ho * Wo}:{(s0 + B) * Ho * Wo}]@{blk(S + '[0]', d)},({B},{d['HWo'] * d['co']}))"
        else:
            z = f"np.concatenate([{a_prev},EV{d['ci']}],axis=1)@{M(S, i)}"
        return f"np.maximum({z},0)" if d["act"] == "relu" else z

    for t in range(1, T + 1):
        S = f"s{t - 1}"
        s0 = ((t - 1) * B) % N
        acts, a, ex = {}, None, []
        for i in range(split):
            a = fwd_layer(i, a, S, s0)
            ex.append(a)
        R.let(f"fa{t}", f"[{','.join(ex)}]")
        for i in range(split):
            acts[i] = f"fa{t}[{i}]"
        if split < L:
            a, ex = acts[split - 1], []
            for i in range(split, L):
                a = fwd_layer(i, a, S, s0)
                ex.append(a)
            R.let(f"fb{t}", f"[{','.join(ex)}]")
            for i in range(split, L):
                acts[i] = f"fb{t}[{i - split}]"
        G = {L - 1: f"(({acts[L - 1]}-{yn}[{s0}:{s0 + B}])*{f(2.0 / (B * 256))})"}

        def gprev(i):
            d = D[i]
            g = f"({G[i]}@np.transpose({M(S, i)}[0:{d['HWi'] * d['ci']}]))"
            return f"np.where({acts[i - 1]}>0,{g},0)" if D[i - 1]["act"] == "relu" else g

        if gsplit:
            ex = []
            for i in range(L - 1, L - 1 - gsplit, -1):
                if i < L - 1:
                    G[i] = gprev(i + 1)
                ex.append(G[i])
            R.let(f"gb{t}", f"[{','.join(ex)}]")
            for j, i in enumerate(range(L - 1, L - 1 - gsplit, -1)):
                G[i] = f"gb{t}[{j}]"
        for i in range(L - 1 - max(gsplit, 1), -1, -1):
            G[i] = gprev(i + 1)
        grads = []
        for d in D:
            i = d["i"]
            if i == 0:
                gw = f"(np.transpose(c1[{s0 * Ho * Wo}:{(s0 + B) * Ho * Wo}])@np.reshape({G[0]},({B * Ho * Wo},{d['co']})))"
            else:
                gw = _block_grad(f"np.concatenate([{acts[i - 1]},EV{d['ci']}],axis=1)", G[i], d, f"Sa{i}")
            grads.append(f"np.reshape({gw},(-1,))")
        gexpr = f"np.concatenate([{','.join(grads)}])"
        if adam == "std":
            R.let(f"g{t}", gexpr)
            mt = f"({f(b1)}*{S}[1]+{f(1 - b1)}*g{t})"
            vt = f"({f(b2)}*{S}[2]+{f(1 - b2)}*g{t}**2)"
            lr = lr_at(cfg, t, T)
            th = f"({S}[0]-{f(lr / (1 - b1 ** t))}*{mt}/(np.sqrt({vt}*{f(1.0 / (1 - b2 ** t))})+{f(eps)}))"
            R.let(f"s{t}", f"[{th},{mt},{vt},{mats(th)}]")
        else:
            mt = f"({f(b1)}*{S}[1]+{f(1 - b1)}*{gexpr})"
            if t == 1:
                vprev, th = zeros, f"{S}[0]"
            else:
                u = t - 1
                gp = f"(({S}[1]-{f(b1)}*{S}[2])*{f(1.0 / (1 - b1))})"
                vprev = f"({f(b2)}*{S}[3]+{f(1 - b2)}*{gp}**2)"
                lr = lr_at(cfg, u, T)
                th = f"({S}[0]-{f(lr / (1 - b1 ** u))}*{S}[1]/(np.sqrt({vprev}*{f(1.0 / (1 - b2 ** u))})+{f(eps)}))"
            R.let(f"s{t}", f"[{th},{mt},{S}[1],{vprev},{mats(th)}]")
    if adam == "std":
        R.let("thf", f"s{T}[0]")
    else:
        S = f"s{T}"
        gT = f"(({S}[1]-{f(b1)}*{S}[2])*{f(1.0 / (1 - b1))})"
        vT = f"({f(b2)}*{S}[3]+{f(1 - b2)}*{gT}**2)"
        lr = lr_at(cfg, T, T)
        R.let("thf", f"{S}[0]-{f(lr / (1 - b1 ** T))}*{S}[1]/(np.sqrt({vT}*{f(1.0 / (1 - b2 ** T))})+{f(eps)})")
    params = {}
    for d, nm in zip(D, NAMES):
        K, ci, co = d["K"], d["ci"], d["co"]
        Wa = blk("thf", d)
        perm = "(2,3,0,1)" if d["kind"] == "convT" else "(3,2,0,1)"
        params[f"{nm}_w"] = f"np.transpose(np.reshape({Wa}[0:{K}],({d['kh']},{d['kw']},{ci},{co})),{perm})"
        params[f"{nm}_b"] = f"{Wa}[{K},0:{co}]"
    return R.recipe(params), R.stats()


# ============================================================================================ closed-form baselines
def channel_importance(spec, P, acts):
    """hidden-layer output channels: E[a_c^2] x ||outgoing weights of c||^2."""
    imps = []
    for i in range(len(spec) - 1):
        e = (acts[i][2] ** 2).mean(axis=(0, 1, 2))
        Wn = np.asarray(P[f"{NAMES[i + 1]}_w"])
        on = (Wn ** 2).sum(axis=(1, 2, 3)) if spec[i + 1][0] == "convT" else (Wn ** 2).sum(axis=(0, 2, 3))
        imps.append(e * on)
    return imps


# ============================================================================================ short fits (torch)
def _torch_fwd(torch, spec, P, x):
    F = torch.nn.functional
    h = x
    for nm, (kind, k, s, p, ci, co, act) in zip(NAMES, spec):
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


def adam_full_batch(spec, P0, X, Y, steps, lr):
    """full-batch Adam (cosine lr) on the mean squared error, float64."""
    torch = C.torch_mod()
    T = {k: torch.tensor(np.asarray(v, np.float64).copy(), requires_grad=True) for k, v in P0.items()}
    opt = torch.optim.Adam(list(T.values()), lr=lr)
    Xt = torch.tensor(np.asarray(X)[:, None]); Yt = torch.tensor(np.asarray(Y)[:, None])
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
        loss = ((_torch_fwd(torch, spec, T, Xt) - Yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy().copy() for k, v in T.items()}


def lm_scales_biases(spec, P0, X, Y, steps=20, lam0=1e-2):
    """Levenberg-Marquardt (Jacobian-column scaling) on one scale per output channel and all biases, with the
    closed-form weight pattern fixed (the 'calibrate the continuous parameters' shortcut)."""
    torch = C.torch_mod()
    P0t = {k: torch.tensor(np.asarray(v, np.float64)) for k, v in P0.items()}
    cos = [L[5] for L in spec]
    nsc = sum(cos)
    Xt = torch.tensor(np.asarray(X)[:, None])
    Yt = torch.tensor(np.asarray(Y).reshape(len(X), -1))

    def params(th):
        out, o = {}, 0
        for nm, L, co in zip(NAMES, spec, cos):
            s, b = th[o:o + co], th[nsc + o:nsc + o + co]
            o += co
            Wt = P0t[f"{nm}_w"]
            out[f"{nm}_w"] = Wt * (s.view(1, -1, 1, 1) if L[0] == "convT" else s.view(-1, 1, 1, 1))
            out[f"{nm}_b"] = b
        return out

    def model(th):
        return _torch_fwd(torch, spec, params(th), Xt).reshape(len(Xt), -1)

    th = torch.cat([torch.ones(nsc, dtype=torch.float64), torch.cat([P0t[f"{nm}_b"] for nm, _ in zip(NAMES, spec)])])
    r = (model(th) - Yt).reshape(-1)
    fv, lam = float(r @ r), lam0
    for _ in range(steps):
        f_ = lambda t: model(t).reshape(-1)       # Jacobian by batched forward-mode JVPs (chunks of 14 tangents)
        J = torch.func.vmap(lambda v: torch.func.jvp(f_, (th,), (v,))[1], chunk_size=14)(
            torch.eye(len(th), dtype=torch.float64)).T
        Gm, g = J.T @ J, J.T @ r
        dsc = torch.sqrt(torch.diag(Gm) + 1e-12)
        ok = False
        for _ in range(12):
            A = Gm / dsc[:, None] / dsc[None, :] + lam * torch.eye(len(th), dtype=torch.float64)
            th2 = th - torch.linalg.solve(A, g / dsc) / dsc
            r2 = (model(th2) - Yt).reshape(-1)
            f2 = float(r2 @ r2)
            if f2 < fv:
                th, r, fv, ok = th2, r2, f2, True
                lam = max(lam / 3, 1e-7)
                break
            lam *= 4
        if not ok:
            break
    return {k: v.detach().numpy().copy() for k, v in params(th).items()}


def count_text(spec):
    """'e1 8*1*4*4+8 = 136, ...; total 5,449' (exact parameter arithmetic for the description)."""
    parts = []
    for nm, (kind, (kh, kw), _, _, ci, co, _) in zip(NAMES, spec):
        a, b = (ci, co) if kind == "convT" else (co, ci)
        parts.append(f"{nm} {a}*{b}*{kh}*{kw}+{co} = {a * b * kh * kw + co:,}")
    return ", ".join(parts) + f"; total {n_params(spec):,}"


def match_ls(spec, tspec, match, P, X, ridge=1e-6, fit=None, init=None):
    """General sequential least squares for a target whose layer i corresponds to source layer match[i]: target layer i
    is fitted on the TARGET's own input (propagated through the already fitted target layers) to the SOURCE
    pre-activation of layer match[i] restricted to its most important channels (all channels when the widths agree).
    fit: set of target layers to refit (default all); the others are taken from `init`."""
    acts = forward_layers(spec, P, X)
    imps = channel_importance(spec, P, acts)
    a = np.asarray(X, np.float64)[..., None]
    out = {}
    for i, (nm, L) in enumerate(zip(NAMES, tspec)):
        j = match[i]
        cols, (Ho, Wo) = patches(L, a)
        if fit is None or i in fit:
            co = L[5]
            Cj = spec[j][5]
            keep = np.arange(Cj) if co >= Cj else np.sort(np.argsort(-imps[j])[:co])
            c1 = np.concatenate([cols, np.ones((len(cols), 1))], 1)
            tgt = acts[j][1][..., keep].reshape(len(cols), -1)
            G = c1.T @ c1
            G += ridge * np.trace(G) / len(G) * np.eye(len(G))
            sol = np.linalg.solve(G, c1.T @ tgt)
            Wm, b = sol[:-1], sol[-1]
        else:
            Wm, b = torch_to_wm(L, init[f"{nm}_w"]), np.asarray(init[f"{nm}_b"])
        z = (cols @ Wm + b).reshape(len(a), Ho, Wo, -1)
        a = np.maximum(z, 0) if L[6] == "relu" else z
        out[f"{nm}_w"] = wm_to_torch(L, Wm)
        out[f"{nm}_b"] = np.asarray(b, np.float64).copy()
    return out


# ============================================================================================ reference v2 pieces
def teacher_pre_lets(R, spec, xname, N, pfx="t"):
    """Like teacher_lets but every let stores the PRE-activation of a layer, prepared (padded / upsampled) for the next
    layer; the consumer applies the ReLU of the producing layer inline.  Returns (output let name, list of let names
    t0..t{L-1}); t{l+1} holds layer l's pre-activation prepared for layer l+1."""
    hw = shapes_hw(spec)

    def prep(expr, i):
        kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = spec[i]
        if kind == "conv":
            return f"np.pad({expr},((0,0),({ph},{ph}),({pw},{pw}),(0,0)))"
        if kind == "up2conv":
            return f"np.pad(np.repeat(np.repeat({expr},2,axis=1),2,axis=2),((0,0),({ph},{ph}),({pw},{pw}),(0,0)))"
        return f"np.pad({expr},((0,0),(1,1),(1,1),(0,0)))"

    names = [R.let(f"{pfx}0", prep(f"np.reshape({xname},({N},16,16,1))", 0))]
    for i, (nm, L) in enumerate(zip(NAMES, spec)):
        kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
        Ho, Wo = hw[i + 1]
        H, W = hw[i]
        cur = names[-1]
        rl = (lambda e: f"np.maximum({e},0)") if (i > 0 and spec[i - 1][6] == "relu") else (lambda e: e)
        if kind in ("conv", "up2conv"):
            terms = []
            for dy in range(kh):
                for dx in range(kw):
                    sl = rl(f"{cur}[:,{dy}:{dy + sh * (Ho - 1) + 1}:{sh},{dx}:{dx + sw * (Wo - 1) + 1}:{sw},:]")
                    terms.append(f"np.reshape({sl},({N * Ho * Wo},{ci}))@np.transpose(source['{nm}_w'][:,:,{dy},{dx}])")
            z = f"np.reshape({'+'.join(terms)}+source['{nm}_b'],({N},{Ho},{Wo},{co}))"
        else:
            taps = {0: [(1, 0), (3, -1)], 1: [(2, 0), (0, 1)]}
            par = {}
            for r in (0, 1):
                for q in (0, 1):
                    terms = []
                    for dy, oy in taps[r]:
                        for dx, ox in taps[q]:
                            sl = rl(f"{cur}[:,{1 + oy}:{1 + oy + H},{1 + ox}:{1 + ox + W},:]")
                            terms.append(f"np.reshape({sl},({N * H * W},{ci}))@source['{nm}_w'][:,:,{dy},{dx}]")
                    par[r, q] = f"np.reshape({'+'.join(terms)}+source['{nm}_b'],({N},{H},{W},{co}))"
            z = (f"np.reshape(np.stack([np.stack([{par[0, 0]},{par[0, 1]}],axis=3),np.stack([{par[1, 0]},{par[1, 1]}],axis=3)],"
                 f"axis=2),({N},{2 * H},{2 * W},{co}))")
        if i == len(spec) - 1:
            names.append(R.let(f"{pfx}y", f"np.reshape({z},({N},{Ho * Wo * co}))"))
        else:
            names.append(R.let(f"{pfx}{i + 1}", prep(z, i + 1)))
    return names[-1], names


def unprep_slice(spec, j, name, n):
    """expression of source layer j's pre-activation (first n images, NHWC) from the prepared let `name` (= t{j+1})."""
    hw = shapes_hw(spec)
    H, W = hw[j + 1]
    kind, (kh, kw), _, (ph, pw), *_ = spec[j + 1]
    if kind == "conv":
        return f"{name}[0:{n},{ph}:{ph + H},{pw}:{pw + W},:]"
    if kind == "convT":
        return f"{name}[0:{n},1:{1 + H},1:{1 + W},:]"
    return f"{name}[0:{n},{ph}:{ph + 2 * H}:2,{pw}:{pw + 2 * W}:2,:]"


def _patch_expr(L, a, n, H, W):
    """im2col patch matrix (n*Ho*Wo, K*ci) of target layer L applied to the NHWC let `a` (n,H,W,ci) - unpadded input.
    convT: correlation of the zero-dilated input (padded by k-1-p) with the FLIPPED kernel."""
    kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
    Ho, Wo = out_hw(L, H, W)
    if kind == "conv":
        src = f"np.pad({a},((0,0),({ph},{ph}),({pw},{pw}),(0,0)))"
        st = (sh, sw)
    elif kind == "up2conv":
        src = f"np.pad(np.repeat(np.repeat({a},2,axis=1),2,axis=2),((0,0),({ph},{ph}),({pw},{pw}),(0,0)))"
        st = (1, 1)
    else:
        dil = (f"np.reshape(np.pad(np.reshape({a},({n},{H},1,{W},1,{ci})),((0,0),(0,0),(0,1),(0,0),(0,1),(0,0))),"
               f"({n},{2 * H},{2 * W},{ci}))[:,0:{2 * H - 1},0:{2 * W - 1},:]")
        q = kh - 1 - ph
        src = f"np.pad({dil},((0,0),({q},{q}),({q},{q}),(0,0)))"
        st = (1, 1)
    return src, st, (Ho, Wo)


def closed_form_lets(R, spec, tspec, match, tnames, N, n_fit, ridge, D, off, pfx="cf"):
    """In-recipe closed form: channel selection by importance + sequential least squares (each target layer fitted on
    its own propagated input to the matched source layer's pre-activation of the kept channels).  Returns the name of
    the initial parameter vector theta_0 (block layout)."""
    hw_s = shapes_hw(spec)
    blocks = []
    a = None
    for i, (nm, L) in enumerate(zip(NAMES, tspec)):
        kind, (kh, kw), (sh, sw), (ph, pw), ci, co, act = L
        d = D[i]
        j = match[i]
        Cj = spec[j][5]
        # target values: source pre-activation of layer j (first n_fit images), kept channels
        if j == len(spec) - 1:
            Z = f"np.reshape({tnames[-1]}[0:{n_fit}],({n_fit * 256},1))"
        else:
            zj = unprep_slice(spec, j, tnames[j + 1], n_fit)
            Hj, Wj = hw_s[j + 1]
            Z = f"np.reshape({zj},({n_fit * Hj * Wj},{Cj}))"
            if co < Cj:   # importance = E[relu(z)^2] x ||outgoing weights||^2 -> rank -> selection matrix
                nxt = spec[j + 1]
                wn = f"source['{NAMES[j + 1]}_w']**2"
                on = (f"np.sum(np.sum(np.sum({wn},axis=3),axis=2),axis=1)" if nxt[0] == "convT"
                      else f"np.sum(np.sum(np.sum({wn},axis=3),axis=2),axis=0)")
                R.let(f"{pfx}imp{i}", f"np.sum(np.maximum({Z},0)**2,axis=0)*{on}+1e-12*np.arange({Cj})")
                R.let(f"{pfx}sel{i}", f"(np.reshape(np.sum(np.reshape({pfx}imp{i},(1,{Cj}))>np.reshape({pfx}imp{i},({Cj},1)),"
                                       f"axis=1),({Cj},1))==np.reshape(np.arange({co}),(1,{co})))*1.0")
                Z = f"({Z}@{pfx}sel{i})"
        # patch matrix of the target's own input
        if i == 0:
            A = f"c1[0:{n_fit * d['Ho'] * d['Wo']}]"
        else:
            src_e, st, (Ho, Wo) = _patch_expr(L, a, n_fit, d["H"], d["W"])
            R.let(f"{pfx}in{i}", src_e)
            sl = ",".join(f"{pfx}in{i}[:,{dy}:{dy + st[0] * (Ho - 1) + 1}:{st[0]},{dx}:{dx + st[1] * (Wo - 1) + 1}:{st[1]},:]"
                          for dy in range(kh) for dx in range(kw))
            R.let(f"{pfx}A{i}", f"np.concatenate([np.reshape(np.concatenate([{sl}],axis=3),({n_fit * Ho * Wo},{kh * kw * ci})),"
                                f"np.ones(({n_fit * Ho * Wo},1))],axis=1)")
            A = f"{pfx}A{i}"
        R.let(f"{pfx}G{i}", f"np.linalg.svd(np.transpose({A})@{A})")
        R.let(f"{pfx}W{i}", f"np.transpose({pfx}G{i}[2])@((np.transpose({pfx}G{i}[0])@(np.transpose({A})@{Z}))"
                            f"/np.reshape({pfx}G{i}[1]+{f(ridge)}*np.sum({pfx}G{i}[1])/{kh * kw * ci + 1},(-1,1)))")
        W_ = f"{pfx}W{i}"
        # block (K+1, ci*co): taps (flip order for convT: patches used the flipped kernel), bias row
        K = kh * kw
        if kind == "convT":
            taps = f"np.reshape(np.reshape({W_}[0:{K * ci}],({K},{ci * co}))[::-1],(-1,))"
        else:
            taps = f"np.reshape({W_}[0:{K * ci}],(-1,))"
        blocks.append(taps)
        blocks.append(f"np.concatenate([{W_}[{K * ci}],np.zeros(({(ci - 1) * co},))])")
        if i < len(tspec) - 1:   # the target's own activation (unpadded NHWC) on the fitting images
            Ho, Wo = d["Ho"], d["Wo"]
            z = f"np.reshape({A}@{W_},({n_fit},{Ho},{Wo},{co}))"
            a = R.let(f"{pfx}a{i}", f"np.maximum({z},0)" if act == "relu" else z)
    return R.let("th0", f"np.concatenate([{','.join(blocks)}])")


def encoder_variants(spec, tspec, P, X, n_enc=3):
    """closed-form encoders for a target whose first n_enc layers share the source layout at reduced width:
    'copy' = importance-pruned copy of the source weights; 'svd' = activation-PCA channel merge (the network treated as
    linear: W' = U_out^T W U_in per kernel tap, b' = U_out^T b)."""
    acts = forward_layers(spec, P, X)
    imps = channel_importance(spec, P, acts)
    keeps = [np.array([0])] + [np.sort(np.argsort(-imps[i])[:tspec[i][5]]) for i in range(n_enc)]
    Us = [np.ones((1, 1))]
    for i in range(n_enc):
        a = acts[i][2].reshape(-1, spec[i][5])
        ev, V = np.linalg.eigh(a.T @ a / len(a))
        Us.append(V[:, ::-1][:, :tspec[i][5]])
    copy, svd = {}, {}
    for i in range(n_enc):
        nm = NAMES[i]
        Wt, b = np.asarray(P[f"{nm}_w"]), np.asarray(P[f"{nm}_b"])
        copy[f"{nm}_w"] = np.ascontiguousarray(Wt[keeps[i + 1]][:, keeps[i]])
        copy[f"{nm}_b"] = b[keeps[i + 1]].copy()
        svd[f"{nm}_w"] = np.ascontiguousarray(np.einsum("ob,oikl,ia->bakl", Us[i + 1], Wt, Us[i]))
        svd[f"{nm}_b"] = Us[i + 1].T @ b
    return copy, svd


def hash_init_params(tspec, layers, seed_off=7919.0):
    """He-uniform hash weights (biases 0) for the given target layer indices (torch layout)."""
    P = params_from_blocks(tspec, init_theta_np(tspec, seed_off=seed_off))
    return {k: v for k, v in P.items() if int(NAMES.index(k[:2])) in layers}


# ============================================================================================ per-instance output style
def sample_style(rng):
    """private per-instance output style of the source: a 3x3 filter (identity + zero-mean random perturbation, so it
    sums to 1), a contrast a and an offset b; the source is trained to output a * (clean (*) k) + b."""
    z = rng.standard_normal((3, 3))
    k = np.zeros((3, 3))
    k[1, 1] = 1.0
    k = k + 0.3 * (z - z.mean())
    return {"kernel": k, "a": float(rng.uniform(0.7, 1.3)), "b": float(rng.uniform(-0.25, 0.25))}


def style_apply(clean, style):
    """a * (clean filtered by the 3x3 kernel with edge-replicated borders) + b; clean (n,16,16)."""
    k = np.asarray(style["kernel"])
    P = np.pad(clean, ((0, 0), (1, 1), (1, 1)), mode="edge")
    out = np.zeros_like(clean)
    for dy in range(3):
        for dx in range(3):
            out += k[dy, dx] * P[:, dy:dy + IMG, dx:dx + IMG]
    return style["a"] * out + style["b"]
