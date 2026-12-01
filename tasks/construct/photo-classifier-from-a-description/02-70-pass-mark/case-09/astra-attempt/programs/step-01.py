# WHY: Construct weights analytically from geometric and color-opponent filters.
# Kernel compositions below normalize weights only; no images, activations,
# network outputs, examples, or behavior-based optimization are used.
import os
import json
import hashlib
import numpy as np
from scipy.signal import convolve2d

os.makedirs("/work", exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
score = np.zeros(51, dtype=np.float64)

lum = np.array([0.299, 0.587, 0.114], dtype=np.float64)
delta = np.zeros((3, 3), dtype=np.float64)
delta[1, 1] = 1.0
mean = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)

# h1[0] and h1[1] are complementary luminance channels.
# Their sum is one everywhere in h1, allowing a boundary guard in h2.
w1[0, :, 1, 1] = 0.5 * lum
b1[0] = 0.5
w1[1, :, 1, 1] = -0.5 * lum
b1[1] = 0.5

sx = np.array([[-1., 0., 1.],
               [-2., 0., 2.],
               [-1., 0., 1.]], dtype=np.float64) / 4.0
sy = sx.T.copy()
directions = [sx, sy, (sx + sy) / np.sqrt(2.0),
              (sx - sy) / np.sqrt(2.0)]
direction_names = ["vertical", "horizontal", "diagonal_plus", "diagonal_minus"]
opponent = [1, 0, 3, 2]

# h1[2:10]: positive and negative derivatives in four directions.
for d, kernel in enumerate(directions):
    for p, sign in enumerate((1.0, -1.0)):
        c = 2 + 2*d + p
        w1[c] = sign * 0.5 * lum[:, None, None] * kernel[None, :, :]
        b1[c] = -0.025

# h1[10:14]: red, green, blue, and yellow opponent evidence.
color_vectors = [
    [0.5, -0.25, -0.25],
    [-0.25, 0.5, -0.25],
    [-0.25, -0.25, 0.5],
    [0.25, 0.25, -0.5],
]
for c, vec in enumerate(color_vectors, start=10):
    w1[c, :, 1, 1] = vec
    b1[c] = -0.025 if c != 13 else -0.12

# h1[14:16]: thresholded light and dark material evidence.
w1[14, :, 1, 1] = 0.5 * lum
b1[14] = 0.5 - 0.65
w1[15, :, 1, 1] = -0.5 * lum
b1[15] = 0.28 - 0.5

# Compose FIR WEIGHT KERNELS, including the two averaging kernels.
# This has no input-image argument and does not execute the network.
pool = np.full((2, 2), 0.25, dtype=np.float64)
def dilate2(k):
    out = np.zeros((2*k.shape[0]-1, 2*k.shape[1]-1), dtype=np.float64)
    out[::2, ::2] = k
    return out

def composed_kernel(first, second):
    k = convolve2d(first, pool, mode="full")
    k = convolve2d(k, dilate2(second), mode="full")
    return convolve2d(k, dilate2(pool), mode="full")

def kernel_scale(first, second):
    return 2.0 / np.abs(composed_kernel(first, second)).sum()

wide_scales = np.array([kernel_scale(k, mean) for k in directions])
contrast_scales = np.array([kernel_scale(delta, k) for k in directions])

lines = []
vline = np.zeros((3, 3), dtype=np.float64)
vline[:, 1] = 1.0 / 3.0
lines.append(vline)
lines.append(vline.T.copy())
lines.append(np.fliplr(np.eye(3, dtype=np.float64)) / 3.0)
lines.append(np.eye(3, dtype=np.float64) / 3.0)
line_scales = np.array([kernel_scale(directions[d], lines[d]) for d in range(4)])

def add_abs_gradient(c, d, spatial, coefficient):
    w2[c, 2 + 2*d] += coefficient * spatial
    w2[c, 3 + 2*d] += coefficient * spatial

def add_exclusive_unsigned(c, d, spatial, coefficient):
    add_abs_gradient(c, d, spatial, coefficient)
    add_abs_gradient(c, opponent[d], spatial, -coefficient)

def add_texture_penalty(c, spatial, coefficient):
    add_abs_gradient(c, 0, spatial, -coefficient)
    add_abs_gradient(c, 1, spatial, -coefficient)

# The orientation coefficients sum to zero, avoiding a built-in preference
# for an isotropic collection of equally strong orientation features.
orientation_score = np.array([1.0, -0.60, -0.20, -0.20])

# h2[0:8]: spatially coherent, polarity-specific, orientation-selective edges.
for d in range(4):
    for p in range(2):
        c = 2*d + p
        desired = 2 + 2*d + p
        reverse = 2 + 2*d + (1-p)
        s = wide_scales[d]
        w2[c, desired] += s * mean
        w2[c, reverse] -= s * mean
        add_abs_gradient(c, opponent[d], mean, -0.80*s)
        w2[c, 11] -= 0.12 * mean
        b2[c] = -0.025
        score[c] = 0.36 * orientation_score[d]

# h2[8:16]: narrow elongated edges, penalizing nearby reverse-polarity edges.
for d in range(4):
    line = lines[d]
    surround = (line == 0.0).astype(np.float64)
    surround /= surround.sum()
    for p in range(2):
        c = 8 + 2*d + p
        desired = 2 + 2*d + p
        reverse = 2 + 2*d + (1-p)
        s = line_scales[d]
        w2[c, desired] += s * line
        w2[c, reverse] -= s * line
        w2[c, reverse] -= 0.25*s * surround
        add_abs_gradient(c, opponent[d], line, -0.90*s)
        w2[c, 11] -= 0.08 * mean
        b2[c] = -0.025
        score[c] = 0.24 * orientation_score[d]

# h2[16:24]: larger-scale signed luminance contrasts with a texture penalty.
for d in range(4):
    for p, sign in enumerate((1.0, -1.0)):
        c = 16 + 2*d + p
        w2[c, 0] += sign * contrast_scales[d] * directions[d]
        other = opponent[d]
        add_abs_gradient(c, other, mean, -0.28*wide_scales[other])
        w2[c, 11] -= 0.10 * mean
        b2[c] = -0.025
        score[c] = 0.22 * orientation_score[d]

# h2[24:32]: bright/dark elongated bars, including horizontal glazing bands.
bars = [
    np.outer(np.ones(3)/3.0, np.array([-0.5, 1.0, -0.5])),
    np.outer(np.array([-0.5, 1.0, -0.5]), np.ones(3)/3.0),
]
diagonal_bar = np.fliplr(np.eye(3, dtype=np.float64)) / 3.0
diagonal_bar[0, 0] = -0.5
diagonal_bar[2, 2] = -0.5
bars.append(diagonal_bar)
bars.append(np.fliplr(diagonal_bar).copy())
bar_scales = np.array([kernel_scale(delta, k) for k in bars])
bar_scores = np.array([0.12, -0.10, -0.01, -0.01])
for d in range(4):
    for p, sign in enumerate((1.0, -1.0)):
        c = 24 + 2*d + p
        w2[c, 0] += sign * bar_scales[d] * bars[d]
        other = opponent[d]
        add_abs_gradient(c, other, mean, -0.12*wide_scales[other])
        w2[c, 11] -= 0.08 * mean
        b2[c] = -0.035
        score[c] = bar_scores[d]

# h2[32:40]: higher-threshold versions of the coherent-edge bank.
for j in range(8):
    c = 32 + j
    w2[c] = w2[j].copy()
    b2[c] = -0.18
    score[c] = 0.18 * orientation_score[j // 2]

# h2[40]: a broad, relatively neutral, light panel.
w2[40, 14] += mean / 0.35
for ch in (10, 11, 12):
    w2[40, ch] -= 0.85 * mean
add_texture_penalty(40, mean, 0.45)
b2[40] = -0.07
score[40] = 0.08

# h2[41:44]: red paint, dark blue paint, and balanced yellow material.
w2[41, 10] += mean
w2[41, 13] -= 0.60 * mean
w2[41, 0] -= 0.10 * mean
add_texture_penalty(41, mean, 0.10)
b2[41] = -0.02
score[41] = -0.09

w2[42, 12] += mean
w2[42, 0] -= 0.45 * mean
add_texture_penalty(42, mean, 0.10)
b2[42] = -0.015
score[42] = -0.085

w2[43, 13] += 2.0 * mean
w2[43, 10] -= 1.10 * mean
w2[43, 11] -= 1.10 * mean
w2[43, 12] -= 0.30 * mean
add_texture_penalty(43, mean, 0.10)
b2[43] = -0.025
score[43] = 0.13

# h2[44]: a light upper panel over a dark lower region.
upper = np.zeros((3, 3), dtype=np.float64)
upper[:2, :] = 1.0 / 6.0
lower = np.zeros((3, 3), dtype=np.float64)
lower[2, :] = 1.0 / 3.0
w2[44, 14] += (0.55 / 0.35) * upper
w2[44, 15] += (0.45 / 0.28) * lower
for ch in (10, 11, 12):
    w2[44, ch] -= 0.45 * upper
add_texture_penalty(44, upper, 0.20)
add_texture_penalty(44, lower, 0.05)
b2[44] = -0.38
score[44] = 0.12

# h2[45:49]: four reflected right-angle corners.
vertical_arm = np.zeros((3, 3), dtype=np.float64)
horizontal_arm = np.zeros((3, 3), dtype=np.float64)
vertical_arm[1:, 0] = 0.25
horizontal_arm[0, 1:] = 0.25
for j, (flip_y, flip_x) in enumerate(((False, False), (False, True),
                                      (True, False), (True, True))):
    va, ha = vertical_arm.copy(), horizontal_arm.copy()
    if flip_y:
        va, ha = np.flipud(va), np.flipud(ha)
    if flip_x:
        va, ha = np.fliplr(va), np.fliplr(ha)
    c = 45 + j
    add_exclusive_unsigned(c, 0, va, 1.80)
    add_exclusive_unsigned(c, 1, ha, 1.80)
    w2[c, 11] -= 0.10 * mean
    b2[c] = -0.09
    score[c] = 0.055

# h2[49:51]: mirrored horizontal-to-diagonal roof/windshield junctions.
for j in range(2):
    c = 49 + j
    ha = np.zeros((3, 3), dtype=np.float64)
    da = np.zeros((3, 3), dtype=np.float64)
    ha[0, 2] = 0.5
    da[1, 1] = 0.25
    da[2, 0] = 0.25
    d = 2
    if j:
        ha, da = np.fliplr(ha), np.fliplr(da)
        d = 3
    add_exclusive_unsigned(c, 1, ha, 1.80)
    add_exclusive_unsigned(c, d, da, 1.80)
    w2[c, 11] -= 0.10 * mean
    b2[c] = -0.09
    score[c] = -0.11

# All h2 blocks share a padding guard. In the interior h1[0]+h1[1]=1,
# so this term cancels its bias; missing neighbors incur a penalty.
ring = np.ones((3, 3), dtype=np.float64)
ring[1, 1] = 0.0
ring /= 8.0
guard = 64.0
w2[:, 0] += guard * ring
w2[:, 1] += guard * ring
b2 -= guard

# Positive score means truck; negative score means automobile.
head = np.column_stack((-0.5*score, 0.5*score)).astype(np.float64)
truck_intercept = -0.02
bias = np.array([-0.5*truck_intercept, 0.5*truck_intercept], dtype=np.float64)

arrays = {"w1": w1, "b1": b1, "w2": w2, "b2": b2,
          "head": head, "bias": bias}
expected = {"w1": (16,3,3,3), "b1": (16,), "w2": (51,16,3,3),
            "b2": (51,), "head": (51,2), "bias": (2,)}
for name, arr in arrays.items():
    assert arr.shape == expected[name]
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all()
    assert np.abs(arr).max() <= 1e6
assert sum(arr.size for arr in arrays.values()) == 7947

path = "/work/answer.npz"
np.savez(path, **arrays)

report = {
    "method": "Analytic fixed filters; no inputs, fitting, or forward passes.",
    "kernel_normalizers": {
        "coherent_edges": wide_scales.tolist(),
        "line_edges": line_scales.tolist(),
        "broad_contrasts": contrast_scales.tolist(),
        "bars": bar_scales.tolist(),
    },
    "parameters": sum(arr.size for arr in arrays.values()),
    "tensors": {
        name: {"shape": list(arr.shape), "dtype": str(arr.dtype),
               "max_abs": float(np.abs(arr).max())}
        for name, arr in arrays.items()
    },
}
with open("/work/construction_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
with open(path, "rb") as f:
    print("answer.npz SHA256:", hashlib.sha256(f.read()).hexdigest())
