"""NumPy forward of the photo classifier (float32 arithmetic), the only code that runs a network for the harness.

Architecture and arithmetic as tasks_v5/construct_from_trunk/webench5/net.py (RectDilAttnNet with batch norm folded):
  x [3,64,64] standardised pixels (pixel/255 - 0.5)/0.25
  conv1 3->32 (3x5, stride 2, pad 1,2) relu; conv2 32->64 (5x3, stride 2, pad 2,1) relu;
  conv3 64->96 (3x3, dilation 2, pad 2) relu, max-pool 2; conv4 96->96 (3x3, groups 4, pad 1): relu(x + conv4(x));
  conv5 96->128 (1x7, pad 0,3) relu; conv6 128->128 (7x1, pad 3,0) relu -> f [128, 64 positions]
  a = softmax_p(attn_q . f_p); g = sum_p a_p f_p; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b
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


def shapes(K):
    out = {}
    for n, s, *_ in CONVS:
        out[n + "_w"], out[n + "_b"] = s, (s[0],)
    out.update({"attn_q": (FEAT,), "fc1_w": (FEAT, FEAT), "fc1_b": (FEAT,), "fc2_w": (K, FEAT), "fc2_b": (K,)})
    return out


KEYS = list(shapes(1))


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


def trunk5(T, X, batch=100):
    """Output of conv5 after its relu, [N, 128, 8, 8] float32."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    c = lambda x, k: conv(x, np.asarray(T[CONVS[k][0] + "_w"], np.float32), np.asarray(T[CONVS[k][0] + "_b"], np.float32), *CONVS[k][2:])
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        x = np.maximum(c(x, 0), 0)
        x = np.maximum(c(x, 1), 0)
        x = np.maximum(c(x, 2), 0)
        N, C, H, W = x.shape
        x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        x = np.maximum(x + c(x, 3), 0)
        out.append(np.maximum(c(x, 4), 0))
    return np.concatenate(out) if out else np.zeros((0, 128, 8, 8), np.float32)


def top(T, x5, taps=False, batch=200):
    """From conv5 activations: conv6, pooling, fc1, fc2. Returns logits (float64) and, if taps, the activations."""
    w6, b6 = np.asarray(T["conv6_w"], np.float32), np.asarray(T["conv6_b"], np.float32)
    q = np.asarray(T["attn_q"], np.float32)
    W1, b1 = np.asarray(T["fc1_w"], np.float32), np.asarray(T["fc1_b"], np.float32)
    W2, b2 = np.asarray(T["fc2_w"], np.float32), np.asarray(T["fc2_b"], np.float32)
    L, C6, G, H = [], [], [], []
    for i in range(0, len(x5), batch):
        f6 = np.maximum(conv(x5[i:i + batch], w6, b6, *CONVS[5][2:]), 0)
        f = f6.reshape(len(f6), f6.shape[1], -1)
        s = np.einsum("c,ncp->np", q, f)
        a = np.exp(s - s.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        g = np.einsum("np,ncp->nc", a, f).astype(np.float32)
        h = np.maximum(g @ W1.T + b1, 0)
        L.append((h @ W2.T + b2).astype(np.float64))
        if taps:
            C6.append(f6); G.append(g); H.append(h)
    logits = np.concatenate(L) if L else np.zeros((0, W2.shape[0]))
    if not taps:
        return logits
    return logits, {"conv6": np.concatenate(C6), "pooled": np.concatenate(G), "fc1": np.concatenate(H)}


def forward(T, X, taps=False):
    x5 = trunk5(T, X)
    if not taps:
        return top(T, x5)
    logits, tp = top(T, x5, taps=True)
    tp["conv5"] = x5
    return logits, tp
