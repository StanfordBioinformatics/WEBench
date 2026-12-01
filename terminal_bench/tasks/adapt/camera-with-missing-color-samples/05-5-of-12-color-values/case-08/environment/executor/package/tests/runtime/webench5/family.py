"""adapt-mosaic: shared arithmetic (trusted side; the solver never sees this file).

Photo p: a 64x64 RGB photograph as values in [0, 1] (pixel / 255), channel-first [3, 64, 64].
Network input of an image v in [0, 1]: (v - 0.5)/0.25, the same standardisation for the source and the answer.

The new camera is a colour-filter mosaic with a 2x2 period. Pixel (i, j) belongs to site (i mod 2, j mod 2) of its
2x2 cell. Site (a, b) carries a response matrix cam_resp[a, b] [3, 3]: row k is the transmission of colour filter k
(non-negative weights of R, G, B; row sum at most 1); a zero row means the site has no filter k. The camera image is
  y[k, i, j] = sum_c cam_resp[i mod 2, j mod 2, k, c] * p[c, i, j]        (values in [0, 1]; no noise, exact)
An instance draws 3 filters per site (every site's matrix invertible) and a removal order: a random permutation of
the 8 removable filters (filters 2 and 1 of every site), so that every site keeps at least filter 0. Level L removes
the first 12 - MEASURED[L] filters of that order (a site always loses its last remaining row), so the levels of one
instance share the same filters and are nested (matched instances); the arrangement of the kept filters is drawn.
Gate: the answer A, run on the camera image y of a photograph p, predicts the class the source S predicts on p
(argmax of logits) on a fraction of the hidden photographs whose 95% Wilson interval lies at or above GATE[L].
"""
import math

import numpy as np

IMG = 64
LEVELS = (1, 2, 3, 4)                            # the levels of the original build (17 November 2026)
ROUND3_LEVELS = (5, 6)                           # added 18 November 2026 (round 3, ladder N28 adapt-mosaic-sparse)
ALL_LEVELS = LEVELS + ROUND3_LEVELS
MEASURED = {1: 9, 2: 8, 3: 7, 4: 6, 5: 5, 6: 4}  # measured values (kept filters) per 2x2 cell; frozen
GATE = {1: 0.65, 2: 0.65, 3: 0.65, 4: 0.65,      # frozen 17 November 2026 after calibration (QUALIFICATION.md)
        5: 0.65, 6: 0.65}                        # unchanged gate for the round-3 levels (18 November 2026)
Z95 = 1.959963984540054

BREEDS = ["Abyssinian", "Basset Hound", "Bombay", "Boxer", "British Shorthair", "Keeshond", "Persian", "Pug",
          "Saint Bernard", "Samoyed", "Siamese", "Sphynx"]        # class order (alphabetical)
DATASET_INDEX = [0, 14, 3, 16, 4, 24, 7, 29, 30, 31, 10, 11]      # breed index in the photo set, per class


def counts_of_order(order, level):
    """[2, 2] number of filters kept at each site at a level (level 0: all 12 values). order: the instance's
    removal order, 8 sites (each site twice); level L removes the filters named by its first 12 - MEASURED[L]
    entries, always the last filter row a site still has."""
    m = 12 if level == 0 else MEASURED[level]
    nf = np.full((2, 2), 3)
    for (a, b) in list(order)[:12 - m]:
        nf[int(a), int(b)] -= 1
    assert nf.min() >= 1 and nf.sum() == m
    return nf


def resp_of_order(resp_full, order, level):
    """cam_resp [2, 2, 3, 3] of a level from the instance's full filter draw and removal order."""
    R = np.array(resp_full, np.float64)
    nf = counts_of_order(order, level)
    for a in range(2):
        for b in range(2):
            R[a, b, nf[a, b]:, :] = 0.0
    return R


def standardise(v):
    return (np.asarray(v, np.float64) - 0.5) / 0.25


def camera(p, resp):
    """Camera image y [N, 3, 64, 64] in [0, 1] of photos p [N, 3, 64, 64] in [0, 1]; resp [2, 2, 3, 3]."""
    p = np.asarray(p, np.float64)
    R = np.asarray(resp, np.float64)
    y = np.empty_like(p)
    for a in range(2):
        for b in range(2):
            y[:, :, a::2, b::2] = np.einsum("kc,nchw->nkhw", R[a, b], p[:, :, a::2, b::2])
    return y


def photos01(u8):
    """uint8 photographs [N, 64, 64, 3] (as stored) -> [N, 3, 64, 64] values in [0, 1]."""
    return np.asarray(u8, np.float64).transpose(0, 3, 1, 2) / 255.0


def wilson(k, n, z=Z95):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw
