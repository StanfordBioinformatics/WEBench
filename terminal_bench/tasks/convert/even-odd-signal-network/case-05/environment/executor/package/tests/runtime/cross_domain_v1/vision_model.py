import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def conv2d(x, w, b, stride=1, pad=0, dilation=1, groups=1):
    """Cross-correlation like PyTorch's conv2d. x: (N, C, H, W); w: (O, C // groups, kh, kw); b: (O,).
    pad is an int, or a pair (rows, cols) of zero padding added on both sides."""
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    ph, pw = (pad, pad) if isinstance(pad, int) else pad
    x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    eh, ew = (kh - 1) * dilation + 1, (kw - 1) * dilation + 1
    win = sliding_window_view(x, (eh, ew), axis=(2, 3))[:, :, ::stride, ::stride, ::dilation, ::dilation]
    win = win.reshape(N, groups, Cg, win.shape[2], win.shape[3], kh, kw)
    out = np.einsum("ngchwij,gocij->ngohw", win, w.reshape(groups, O // groups, Cg, kh, kw))
    return out.reshape(N, O, out.shape[3], out.shape[4]) + b[None, :, None, None]


def tri(z):
    """Triangle wave of period 4: tri(0) = 1, tri(1) = 0, tri(2) = -1, tri(3) = 0."""
    return np.abs(np.mod(z, 4.0) - 2.0) - 1.0


def snake(z):
    return z + np.sin(z) ** 2


def softsign(z):
    return z / (1.0 + np.abs(z))


def flip_channels(h):
    return h[:, ::-1]

def weird_forward(p, x):
    h = tri(conv2d(x, p["w1"], p["b1"], pad=(0, 3)))                                  # 1: 1x7 taps, 32x32
    h = snake(conv2d(h, p["w2"], p["b2"], stride=2, pad=(3, 0)))                      # 2: 7x1 taps, 16x16
    h = np.abs(conv2d(h, p["w3"], p["b3"], pad=2, dilation=2, groups=8))              # 3: depthwise 3x3, dilation 2
    h = flip_channels(h)                                                               #    channel order reversed
    h = np.sin(conv2d(h, p["w4"], p["b4"]))                                            # 4: 1x1, sine
    h = conv2d(h, p["w5a"], p["b5a"], stride=2, pad=1) * conv2d(h, p["w5b"], p["b5b"], stride=2, pad=1)  # 5: 8x8
    for _ in range(2):                                                                 # 6, 7: same conv twice
        h = tri(conv2d(h, p["w6"], p["b6"], pad=1))
    h = snake(conv2d(h, p["w8"], p["b8"], stride=2))                                   # 8: 2x2 patches, 4x4
    h = softsign(conv2d(h, p["w9"], p["b9"], pad=1))                                   # 9: 3x3, 4x4
    f = np.amax(h, axis=(2, 3)) - np.mean(h, axis=(2, 3))                              #    max minus mean per channel
    return f @ p["w10"] + p["b10"]                                                     # 10: two class scores

WEIRD_SHAPES = {'w1': [8, 3, 1, 7], 'b1': [8], 'w2': [8, 8, 7, 1], 'b2': [8], 'w3': [8, 1, 3, 3], 'b3': [8], 'w4': [12, 8, 1, 1], 'b4': [12], 'w5a': [12, 12, 3, 3], 'b5a': [12], 'w5b': [12, 12, 3, 3], 'b5b': [12], 'w6': [12, 12, 3, 3], 'b6': [12], 'w8': [16, 12, 2, 2], 'b8': [16], 'w9': [16, 16, 3, 3], 'b9': [16], 'w10': [16, 2], 'b10': [2]}
