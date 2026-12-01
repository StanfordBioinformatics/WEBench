"""NumPy forward of merge-heads (float32 arithmetic), the only code that runs a network for the harness.

Trunk (RectDilAttnNet with batch norm folded; as tasks_v5/merge_photo/webench5/net.py):
  x [3,64,64] standardised pixels (pixel/255 - 0.5)/0.25
  conv1 3->32 (3x5, stride 2, pad 1,2) relu; conv2 32->64 (5x3, stride 2, pad 2,1) relu;
  conv3 64->96 (3x3, dilation 2, pad 2) relu, max-pool 2; conv4 96->96 (3x3, groups 4, pad 1): relu(x + conv4(x));
  conv5 96->128 (1x7, pad 0,3) relu; conv6 128->128 (7x1, pad 3,0) relu -> f [128, 64 positions]
  a = softmax_p(attn_q . f_p); g = sum_p a_p f_p                                   (pooled features, g >= 0)
Head: h = relu(fc1_w g + fc1_b) (width W); logits = fc2_w h + fc2_b
"""
import numpy as np

IMG, FEAT = 64, 128
D_IN = 3 * IMG * IMG
CONVS = [("conv1", (32, 3, 3, 5), 2, (1, 2), 1, 1),
         ("conv2", (64, 32, 5, 3), 2, (2, 1), 1, 1),
         ("conv3", (96, 64, 3, 3), 1, (2, 2), 2, 1),
         ("conv4", (96, 24, 3, 3), 1, (1, 1), 1, 4),
         ("conv5", (128, 96, 1, 7), 1, (0, 3), 1, 1),
         ("conv6", (128, 128, 7, 1), 1, (3, 0), 1, 1)]
TRUNK = [n + s for n, *_ in CONVS for s in ("_w", "_b")] + ["attn_q"]
HEAD = ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]


def trunk_shapes():
    out = {}
    for n, s, *_ in CONVS:
        out[n + "_w"], out[n + "_b"] = s, (s[0],)
    out["attn_q"] = (FEAT,)
    return out


def head_shapes(W, K):
    return {"fc1_w": (W, FEAT), "fc1_b": (W,), "fc2_w": (K, W), "fc2_b": (K,)}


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


def pooled(T, X, batch=100):
    """Pooled features g [N,128] (float32) of inputs X [N,3,64,64]; T holds the trunk arrays (names in TRUNK)."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    P = {k: np.asarray(T[k], np.float32) for k in TRUNK}
    c = lambda x, k: conv(x, P[CONVS[k][0] + "_w"], P[CONVS[k][0] + "_b"], *CONVS[k][2:])
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        x = np.maximum(c(x, 0), 0)
        x = np.maximum(c(x, 1), 0)
        x = np.maximum(c(x, 2), 0)
        N, C, H, W = x.shape
        x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        x = np.maximum(x + c(x, 3), 0)
        x = np.maximum(c(x, 4), 0)
        f = np.maximum(c(x, 5), 0)
        f = f.reshape(len(f), f.shape[1], -1)
        s = np.einsum("c,ncp->np", P["attn_q"], f)
        a = np.exp(s - s.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        out.append(np.einsum("np,ncp->nc", a, f).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, FEAT), np.float32)


def head(H, g):
    """Logits (float64 copy of float32 values) and fc1 activations of head H on pooled features g."""
    g = np.asarray(g, np.float32)
    h = np.maximum(g @ np.asarray(H["fc1_w"], np.float32).T + np.asarray(H["fc1_b"], np.float32), np.float32(0))
    logits = h @ np.asarray(H["fc2_w"], np.float32).T + np.asarray(H["fc2_b"], np.float32)
    return logits.astype(np.float64), h
