"""Photo classifier of compress-photo with batch normalisation kept (not folded). Build side and runtime share it.

Architecture (RectDilAttnNet of the photo families, attention query fixed at 0 = average pooling, batch norm kept):
  x [3,64,64] standardised pixels (pixel/255 - 0.5)/0.25
  z_l = conv_l(a_{l-1}) + conv_l_b ;  y_l = bn_l_gamma (z_l - bn_l_mean) / sqrt(bn_l_var + 1e-5) + bn_l_beta
  a1 = relu(y1) (3->32, 3x5, stride 2, pad 1,2); a2 = relu(y2) (32->64, 5x3, stride 2, pad 2,1)
  a3 = maxpool2(relu(y3)) (64->96, 3x3, dilation 2, pad 2); a4 = relu(a3 + y4) (96->96, 3x3, groups 4, pad 1)
  a5 = relu(y5) (96->128, 1x7, pad 0,3);  a6 = relu(y6) (128->128, 7x1, pad 3,0)   [128, 8, 8]
  g = mean over the 64 positions of a6 [128];  h = relu(fc1_w g + fc1_b) [128];  logits = fc2_w h + fc2_b [37]
NumPy forward in float32 arithmetic; the only code that runs a network for the harness.
"""
import numpy as np

IMG, FEAT, K_CLASSES, EPS = 64, 128, 37, 1e-5
CONVS = [("conv1", (32, 3, 3, 5), 2, (1, 2), 1, 1),
         ("conv2", (64, 32, 5, 3), 2, (2, 1), 1, 1),
         ("conv3", (96, 64, 3, 3), 1, (2, 2), 2, 1),
         ("conv4", (96, 24, 3, 3), 1, (1, 1), 1, 4),
         ("conv5", (128, 96, 1, 7), 1, (0, 3), 1, 1),
         ("conv6", (128, 128, 7, 1), 1, (3, 0), 1, 1)]
BN_PARTS = ("gamma", "beta", "mean", "var")


def shapes(K=K_CLASSES):
    out = {}
    for i, (n, s, *_r) in enumerate(CONVS):
        out[n + "_w"], out[n + "_b"] = s, (s[0],)
        for p in BN_PARTS:
            out["bn%d_%s" % (i + 1, p)] = (s[0],)
    out.update({"fc1_w": (FEAT, FEAT), "fc1_b": (FEAT,), "fc2_w": (K, FEAT), "fc2_b": (K,)})
    return out


KEYS = list(shapes())


def to_input(imgs_uint8):
    x = np.asarray(imgs_uint8, np.float32).transpose(0, 3, 1, 2) / np.float32(255.0)
    return ((x - np.float32(0.5)) / np.float32(0.25)).astype(np.float32)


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


def folded(T, i):
    """Layer i (1..6) with its batch norm folded: (w, b) float64 such that y_i = conv(a; w, b)."""
    s = np.asarray(T["bn%d_gamma" % i], np.float64) / np.sqrt(np.asarray(T["bn%d_var" % i], np.float64) + EPS)
    w = np.asarray(T["conv%d_w" % i], np.float64) * s[:, None, None, None]
    b = (np.asarray(T["conv%d_b" % i], np.float64) - np.asarray(T["bn%d_mean" % i], np.float64)) * s \
        + np.asarray(T["bn%d_beta" % i], np.float64)
    return w, b


def _layer(T, x, i):
    w, b = folded(T, i)
    return conv(x, w.astype(np.float32), b.astype(np.float32), *CONVS[i - 1][2:])


def trunk5(T, X, batch=100):
    """a5 = output of layer 5 after its relu, [N,128,8,8] float32."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    out = []
    for s in range(0, len(X), batch):
        x = X[s:s + batch]
        x = np.maximum(_layer(T, x, 1), 0)
        x = np.maximum(_layer(T, x, 2), 0)
        x = np.maximum(_layer(T, x, 3), 0)
        N, C, H, W = x.shape
        x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        x = np.maximum(x + _layer(T, x, 4), 0)
        out.append(np.maximum(_layer(T, x, 5), 0))
    return np.concatenate(out) if out else np.zeros((0, 128, 8, 8), np.float32)


def top(w6, b6, W1, b1, W2, b2, a5, batch=200, taps=False):
    """From a5: compressed or source layer 6 given as a plain convolution (w6 [k,128,7,1], b6 [k]), mean pooling,
    fc1 (W1 [128,k]), fc2. Returns float64 logits and optionally g, h."""
    w6, b6 = np.asarray(w6, np.float32), np.asarray(b6, np.float32)
    W1, b1 = np.asarray(W1, np.float32), np.asarray(b1, np.float32)
    W2, b2 = np.asarray(W2, np.float32), np.asarray(b2, np.float32)
    L, G, H = [], [], []
    for s in range(0, len(a5), batch):
        f6 = np.maximum(conv(a5[s:s + batch], w6, b6, *CONVS[5][2:]), 0)
        g = f6.reshape(len(f6), f6.shape[1], -1).mean(2, dtype=np.float32)
        h = np.maximum(g @ W1.T + b1, 0)
        L.append((h @ W2.T + b2).astype(np.float64))
        if taps:
            G.append(g); H.append(h)
    lo = np.concatenate(L) if L else np.zeros((0, W2.shape[0]))
    if taps:
        return lo, np.concatenate(G), np.concatenate(H)
    return lo


def source_top(T):
    w6, b6 = folded(T, 6)
    return w6, b6, T["fc1_w"], T["fc1_b"], T["fc2_w"], T["fc2_b"]


def forward(T, X):
    return top(*source_top(T), trunk5(T, X))
