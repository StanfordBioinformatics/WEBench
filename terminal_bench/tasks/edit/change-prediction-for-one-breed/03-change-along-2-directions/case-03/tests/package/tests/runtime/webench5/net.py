"""NumPy forward of the photo classifier's trunk (float32), the only code that runs the trunk for the harness.

Same arithmetic as tasks_v5/read_confusion_map/webench5/net.py, returning the pooled features g [n,128].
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
ARRAYS = {}
for _n, _s, *_ in CONVS:
    ARRAYS[_n + "_w"], ARRAYS[_n + "_b"] = _s, (_s[0],)
ARRAYS.update({"attn_q": (FEAT,), "fc1_w": (FEAT, FEAT), "fc1_b": (FEAT,), "fc2_w": (4, FEAT), "fc2_b": (4,)})
N_PARAMS = int(sum(int(np.prod(s)) for s in ARRAYS.values()))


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


def features(T, X, batch=64):
    """Pooled features g [N,128] (float32) for inputs X [N,3,64,64] or [N,12288] in standardised pixel space."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    q = np.asarray(T["attn_q"], np.float32)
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
        x = np.maximum(c(x, 4), 0)
        x = np.maximum(c(x, 5), 0)
        f = x.reshape(N, x.shape[1], -1)
        s = np.einsum("c,ncp->np", q, f)
        a = np.exp(s - s.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        out.append(np.einsum("np,ncp->nc", a, f).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, FEAT), np.float32)
