"""NumPy forward of the photo classifier (float32 arithmetic), the only code that runs a network for the harness.

Architecture and arithmetic as tasks_v5/merge_photo/webench5/net.py (RectDilAttnNet, batch norm folded), except that
the first layer's kernel shape and padding are a parameter:
  x [3,64,64] standardised pixels (p/255 - 0.5)/0.25
  conv1 3->32 (source: 3x5, stride 2, pad (1,2); target: 3x3, stride 2, pad (1,1)) relu
  conv2 32->64 (5x3, stride 2, pad 2,1) relu; conv3 64->96 (3x3, dilation 2, pad 2) relu, max-pool 2;
  conv4 96->96 (3x3, groups 4, pad 1): relu(x + conv4(x)); conv5 96->128 (1x7, pad 0,3) relu;
  conv6 128->128 (7x1, pad 3,0) relu -> f [128, 64 positions]
  a = softmax_p(attn_q . f_p); g = sum_p a_p f_p; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b
"""
import numpy as np

IMG, FEAT = 64, 128
D_IN = 3 * IMG * IMG
# name, weight shape (out, in/groups, kh, kw), stride, padding, dilation, groups
CONVS = [("conv1", (32, 3, 3, 5), 2, (1, 2), 1, 1),
         ("conv2", (64, 32, 5, 3), 2, (2, 1), 1, 1),
         ("conv3", (96, 64, 3, 3), 1, (2, 2), 2, 1),
         ("conv4", (96, 24, 3, 3), 1, (1, 1), 1, 4),
         ("conv5", (128, 96, 1, 7), 1, (0, 3), 1, 1),
         ("conv6", (128, 128, 7, 1), 1, (3, 0), 1, 1)]
TARGET_CONV1 = ((32, 3, 3, 3), 2, (1, 1), 1, 1)


def shapes(K):
    out = {}
    for n, s, *_ in CONVS:
        out[n + "_w"], out[n + "_b"] = s, (s[0],)
    out.update({"attn_q": (FEAT,), "fc1_w": (FEAT, FEAT), "fc1_b": (FEAT,), "fc2_w": (K, FEAT), "fc2_b": (K,)})
    return out


def conv(x, w, b, stride, pad, dil, groups):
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


def _f32(T, k):
    return np.asarray(T[k], np.float32)


def conv1_pad(w):
    """Padding of the first layer for its kernel shape: (kh // 2, kw // 2), so that output position (i, j) has its
    kernel centred on input pixel (2i, 2j) for odd kernel sizes."""
    return (w.shape[2] // 2, w.shape[3] // 2)


def forward(T, X, batch=200, conv1=None):
    """Logits [N, K] (float64) of network T on standardised inputs X [N, 3, 64, 64]. conv1 = (w, b) replaces the
    first layer (any odd kernel shape, stride 2, padding conv1_pad(w))."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    w1, b1 = (_f32(T, "conv1_w"), _f32(T, "conv1_b")) if conv1 is None else (np.asarray(conv1[0], np.float32), np.asarray(conv1[1], np.float32))
    p1 = conv1_pad(w1)
    c = lambda x, k: conv(x, _f32(T, CONVS[k][0] + "_w"), _f32(T, CONVS[k][0] + "_b"), *CONVS[k][2:])
    q = _f32(T, "attn_q")
    W1, B1, W2, B2 = _f32(T, "fc1_w"), _f32(T, "fc1_b"), _f32(T, "fc2_w"), _f32(T, "fc2_b")
    out = []
    for i in range(0, len(X), batch):
        x = np.maximum(conv(X[i:i + batch], w1, b1, 2, p1, 1, 1), 0)
        x = np.maximum(c(x, 1), 0)
        x = np.maximum(c(x, 2), 0)
        N, C, H, W = x.shape
        x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        x = np.maximum(x + c(x, 3), 0)
        x = np.maximum(c(x, 4), 0)
        f = np.maximum(c(x, 5), 0)
        f = f.reshape(len(f), f.shape[1], -1)
        s = np.einsum("c,ncp->np", q, f)
        a = np.exp(s - s.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        g = np.einsum("np,ncp->nc", a, f).astype(np.float32)
        h = np.maximum(g @ W1.T + B1, 0)
        out.append((h @ W2.T + B2).astype(np.float64))
    return np.concatenate(out) if out else np.zeros((0, W2.shape[0]))
