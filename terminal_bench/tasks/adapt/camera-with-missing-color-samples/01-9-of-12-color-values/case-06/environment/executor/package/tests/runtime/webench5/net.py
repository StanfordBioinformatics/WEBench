"""NumPy forward of the photo classifier with batch normalisation (float32), the only code that runs a network for
the harness.

  x: [3,64,64] standardised image (v - 0.5)/0.25, channel-first
  conv1 3->96 kernel 2x2 stride 2 (no padding), bn1, relu                 -> [96,32,32]
  conv2 96->64 kernel 5x3 stride 2 padding (2,1), bn2, relu                 -> [64,16,16]
  conv3 64->96 kernel 3x3 dilation 2 padding 2, bn3, relu, 2x2 max-pool     -> [96,8,8]
  conv4 96->96 kernel 3x3 padding 1, 4 groups, bn4; residual relu(x + bn4(conv4(x)))
  conv5 96->128 kernel 1x7 padding (0,3), bn5, relu
  conv6 128->128 kernel 7x1 padding (3,0), bn6, relu                       -> f [128,8,8]
  attention pooling a = softmax_q(attn_q . f_q), g = sum_q a_q f_q; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b
Convolutions have no bias. Batch normalisation (inference form): bn(t)_o = bn_g[o] (t_o - bn_mean[o]) /
sqrt(bn_var[o] + 1e-5) + bn_b[o], per channel o, the same at every position.
"""
import numpy as np

IMG, FEAT, K = 64, 128, 12
D_IN = 3 * IMG * IMG
BN_EPS = 1e-5
# name, weight shape (out, in/groups, kh, kw), stride, padding, dilation, groups
CONVS = [("conv1", (96, 3, 2, 2), 2, (0, 0), 1, 1),
         ("conv2", (64, 96, 5, 3), 2, (2, 1), 1, 1),
         ("conv3", (96, 64, 3, 3), 1, (2, 2), 2, 1),
         ("conv4", (96, 24, 3, 3), 1, (1, 1), 1, 4),
         ("conv5", (128, 96, 1, 7), 1, (0, 3), 1, 1),
         ("conv6", (128, 128, 7, 1), 1, (3, 0), 1, 1)]
ARRAYS = {}
for _i, (_n, _s, *_r) in enumerate(CONVS):
    ARRAYS[_n + "_w"] = _s
    for _p in ("g", "b", "mean", "var"):
        ARRAYS["bn%d_%s" % (_i + 1, _p)] = (_s[0],)
ARRAYS.update({"attn_q": (FEAT,), "fc1_w": (FEAT, FEAT), "fc1_b": (FEAT,), "fc2_w": (K, FEAT), "fc2_b": (K,)})
NAMES = list(ARRAYS)
N_PARAMS = int(sum(int(np.prod(s)) for s in ARRAYS.values()))


def conv(x, w, stride, pad, dil, groups):
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    ph, pw = pad
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw))) if (ph or pw) else x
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
    return out.reshape(N, O, Ho, Wo)


def bn(T, k, t):
    s = T["bn%d_g" % k] / np.sqrt(T["bn%d_var" % k] + np.float32(BN_EPS))
    return (t - T["bn%d_mean" % k][None, :, None, None]) * s[None, :, None, None] + T["bn%d_b" % k][None, :, None, None]


def as_float32(T):
    return {k: np.asarray(T[k], np.float32) for k in NAMES}


def _logits(T, x):
    c = lambda x, k: bn(T, k + 1, conv(x, T[CONVS[k][0] + "_w"], *CONVS[k][2:]))
    x = np.maximum(c(x, 0), 0)
    x = np.maximum(c(x, 1), 0)
    x = np.maximum(c(x, 2), 0)
    N, C, H, W = x.shape
    x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
    x = np.maximum(x + c(x, 3), 0)
    x = np.maximum(c(x, 4), 0)
    x = np.maximum(c(x, 5), 0)
    f = x.reshape(N, x.shape[1], -1)
    s = np.einsum("c,ncp->np", T["attn_q"], f)
    a = np.exp(s - s.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    g = np.einsum("np,ncp->nc", a, f).astype(np.float32)
    h = np.maximum(g @ T["fc1_w"].T + T["fc1_b"], 0)
    return (h @ T["fc2_w"].T + T["fc2_b"]).astype(np.float64)


def logits(T, X, batch=100):
    """Logits [N, K] for inputs X [N, 3, 64, 64] or [N, 12288] in standardised pixel space (computed in float32)."""
    T = as_float32(T)
    x = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    if len(x) == 0:
        return np.zeros((0, T["fc2_w"].shape[0]))
    return np.concatenate([_logits(T, x[i:i + batch]) for i in range(0, len(x), batch)])
