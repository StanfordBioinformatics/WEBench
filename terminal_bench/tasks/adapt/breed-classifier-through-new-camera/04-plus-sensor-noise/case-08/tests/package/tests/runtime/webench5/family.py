"""adapt-camera: shared arithmetic (trusted side; the solver never sees this file).

Photo p: a 64x64 RGB photograph as values in [0, 1] (pixel / 255), channel-first [3, 64, 64].
Network input of an image v in [0, 1]: (v - 0.5) / 0.25, the same standardisation for the source and the answer.

The camera of level L (parameters per instance, given to the solver as arrays). Every stage keeps a mid-grey 0.5
at 0.5: colour mix and gain act about mid-grey, and the power-law response is normalised at mid-grey.
  L1  y = 0.5 + cam_gain * cam_mix @ (p - 0.5)                       (per pixel; the values stay in [0, 1])
  L2  u = 0.5 + cam_gain * cam_mix @ (p - 0.5); y_c = 0.5 * (2 u_c) ^ cam_gamma[c]
  L3  b = blur(p) with the separable 11-tap kernel cam_blur, along H then W, reflect padding (numpy 'reflect');
      u = 0.5 + cam_gain * cam_mix @ (b - 0.5); y_c = 0.5 * (2 u_c) ^ cam_gamma[c]
  L4  u as in L3; v = clip(u + e * sqrt(cam_noise[0]^2 + cam_noise[1]^2 * u), 0, 1), e independent standard normal
      per value and image; y_c = 0.5 * (2 v_c) ^ cam_gamma[c]
Gate: the answer A, run on the camera image y = h(p), predicts the class the source S predicts on the photo p
(argmax of logits) on a fraction of the hidden photographs whose 95% Wilson interval lies at or above GATE.
"""
import math

import numpy as np

IMG = 64
LEVELS = (1, 2, 3, 4)
BLUR_TAPS = 11
BLUR_R = BLUR_TAPS // 2
CAMERA_ARRAYS = {1: ("cam_mix", "cam_gain"), 2: ("cam_mix", "cam_gain", "cam_gamma"),
                 3: ("cam_mix", "cam_gain", "cam_gamma", "cam_blur"),
                 4: ("cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise")}
GATE = 0.75          # frozen after calibration on the development networks (QUALIFICATION.md)
Z95 = 1.959963984540054

BREEDS = ["Abyssinian", "Basset Hound", "Bombay", "Boxer", "British Shorthair", "Keeshond", "Persian", "Pug",
          "Saint Bernard", "Samoyed", "Siamese", "Sphynx"]        # class order (alphabetical)
DATASET_INDEX = [0, 14, 3, 16, 4, 24, 7, 29, 30, 31, 10, 11]      # breed index in the photo set, per class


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


def camera(p, cam, level, noise=None):
    """Camera image y in [0, 1], [N, 3, 64, 64] float64, of photos p in [0, 1] [N, 3, 64, 64].
    noise: standard normal draws [N, 3, 64, 64] (level 4 only)."""
    x = np.asarray(p, np.float64)
    if level >= 3:
        x = blur(x, cam["cam_blur"])
    g = float(np.asarray(cam["cam_gain"]).ravel()[0])
    u = 0.5 + g * np.einsum("ij,njhw->nihw", np.asarray(cam["cam_mix"], np.float64), x - 0.5)
    if level >= 4:
        a, b = (float(v) for v in np.asarray(cam["cam_noise"]).ravel())
        u = np.clip(u + np.asarray(noise, np.float64) * np.sqrt(a * a + b * b * np.maximum(u, 0.0)), 0.0, 1.0)
    if level >= 2:
        u = 0.5 * (2.0 * np.maximum(u, 0.0)) ** np.asarray(cam["cam_gamma"], np.float64)[None, :, None, None]
    return u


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
