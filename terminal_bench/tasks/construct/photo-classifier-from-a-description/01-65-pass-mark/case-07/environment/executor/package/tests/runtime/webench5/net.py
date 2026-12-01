"""NumPy forward of the stated CNN (float64); the only code that runs a network for the harness and the grader.

    h1 = avgpool2(relu(conv3x3(x, w1, b1, pad=1)))      [16, 16, 16]
    h2 = avgpool2(relu(conv3x3(h1, w2, b2, pad=1)))     [51, 8, 8]
    g  = max over the 8 x 8 positions of h2              [51]
    logits = g @ head + bias                             [2]

x is [3, 32, 32] (R, G, B planes, rows top to bottom), x = pixel / 127.5 - 1 for 8-bit pixels.
Convolution is cross-correlation (no kernel flip), kernels are [out, in, row, column], zero padding of 1 on each side.
"""
import numpy as np

IMG, C1, C2, NCLS = 32, 16, 51, 2
D_IN = 3 * IMG * IMG
SHAPES = {"w1": (C1, 3, 3, 3), "b1": (C1,), "w2": (C2, C1, 3, 3), "b2": (C2,), "head": (C2, NCLS), "bias": (NCLS,)}
N_PARAMS = int(sum(int(np.prod(s)) for s in SHAPES.values()))   # 7947


def conv3x3(x, w, b):
    """x [N, C, H, W], w [O, C, 3, 3], b [O]; stride 1, zero padding 1; returns [N, O, H, W]."""
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.empty((N, C, 3, 3, H, W), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            cols[:, :, i, j] = xp[:, :, i:i + H, j:j + W]
    out = np.matmul(w.reshape(w.shape[0], -1), cols.reshape(N, C * 9, H * W))
    return out.reshape(N, -1, H, W) + b[None, :, None, None]


def avgpool2(x):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).mean(axis=(3, 5))


def features(P, X):
    """Global-max features g [N, 51] for inputs X [N, 3, 32, 32] or [N, 3072]."""
    x = np.asarray(X, dtype=np.float64).reshape(-1, 3, IMG, IMG)
    h = avgpool2(np.maximum(conv3x3(x, np.asarray(P["w1"], np.float64), np.asarray(P["b1"], np.float64)), 0.0))
    h = avgpool2(np.maximum(conv3x3(h, np.asarray(P["w2"], np.float64), np.asarray(P["b2"], np.float64)), 0.0))
    return h.reshape(h.shape[0], h.shape[1], -1).max(axis=2)


def logits(P, X, batch=500):
    """Logits [N, 2] in float64."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3, IMG, IMG)
    out = []
    for i in range(0, len(X), batch):
        g = features(P, X[i:i + batch])
        out.append(g @ np.asarray(P["head"], np.float64) + np.asarray(P["bias"], np.float64)[None, :])
    return np.concatenate(out) if out else np.zeros((0, NCLS))


def to_input(u8):
    """uint8 photos [N, 3, 32, 32] -> network input in [-1, 1]."""
    return np.asarray(u8, dtype=np.float64) / 127.5 - 1.0
