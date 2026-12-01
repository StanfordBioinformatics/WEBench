"""adapt-camera-blur (round 3, ladder N29): shared arithmetic (trusted side; the solver never sees this file).

Photo p: a 64x64 RGB photograph as values in [0, 1] (pixel / 255), channel-first [3, 64, 64].
Network input of an image v in [0, 1]: (v - 0.5) / 0.25, the same standardisation for the source and the answer.

Camera of every level (blur only): y = blur(p) with the separable 11-tap kernel cam_blur, along H and then W, reflect
padding (numpy 'reflect'), exactly the blur stage of adapt-camera (tasks_v5/adapt_camera/webench5/family.py). No
colour mix, gain, response curve, noise or clipping. cam_blur is the normalised Gaussian of width SIGMA[level]
(taps for offsets -5..5), the same for every instance of a level.
Gate: the answer A, run on the camera image y = blur(p), predicts the class the source S predicts on the photo p
(argmax of logits) on a fraction of the hidden photographs whose 95% Wilson interval lies at or above GATE.

SIGMA frozen on 18 November 2026 by the design check (round3/blur_bank.py design, record
round3/logs/design_sigma.json): on the 240 held-out construction photographs, the smallest sigma on the 0.1 grid at
which the unchanged source agrees on fewer than 471/600 of the photographs for at least 7 of the 8 calibration
networks (net14-net19, net22, net23), then steps of 0.3 (the spacing of the proposed ladder 0.6, 0.9, 1.2, 1.5).
Result: 0, 0, 1 and 8 of 8 fail at 0.5, 0.6, 0.7 and 0.8, so sigma_1 = 0.8 and the levels are 0.8, 1.1, 1.4, 1.7.
"""
import math

import numpy as np

IMG = 64
LEVELS = (1, 2, 3, 4)
BLUR_TAPS = 11
BLUR_R = BLUR_TAPS // 2
CAMERA_ARRAYS = ("cam_blur",)
SIGMA = {1: 0.8, 2: 1.1, 3: 1.4, 4: 1.7}         # frozen by the design check (see the docstring)
GATE = 0.75          # the parent family's gate, unchanged
Z95 = 1.959963984540054

BREEDS = ["Abyssinian", "Basset Hound", "Bombay", "Boxer", "British Shorthair", "Keeshond", "Persian", "Pug",
          "Saint Bernard", "Samoyed", "Siamese", "Sphynx"]        # class order (alphabetical)
DATASET_INDEX = [0, 14, 3, 16, 4, 24, 7, 29, 30, 31, 10, 11]      # breed index in the photo set, per class


def kernel(sigma):
    """The family's 11-tap Gaussian blur kernel of width sigma, normalised to sum 1 (build_bank.draw_camera)."""
    k = np.exp(-0.5 * (np.arange(-BLUR_R, BLUR_R + 1) / float(sigma)) ** 2)
    return k / k.sum()


def standardise(v):
    return (np.asarray(v, np.float64) - 0.5) / 0.25


def blur(p, k):
    """p [N, 3, 64, 64]; separable 1-D kernel k (11 taps) along rows (axis 2) and then columns (axis 3), reflect padding."""
    k = np.asarray(k, np.float64)
    r = len(k) // 2
    x = np.pad(np.asarray(p, np.float64), ((0, 0), (0, 0), (r, r), (0, 0)), mode="reflect")
    x = sum(k[i] * x[:, :, i:i + IMG] for i in range(len(k)))
    x = np.pad(x, ((0, 0), (0, 0), (0, 0), (r, r)), mode="reflect")
    return sum(k[i] * x[:, :, :, i:i + IMG] for i in range(len(k)))


def camera(p, cam):
    """Camera image y in [0, 1], [N, 3, 64, 64] float64, of photos p in [0, 1] [N, 3, 64, 64]."""
    return blur(p, cam["cam_blur"])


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
