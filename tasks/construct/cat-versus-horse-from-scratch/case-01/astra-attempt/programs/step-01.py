# WHY: Construct all weights from fixed color-opponent and geometric filter
# designs. This code creates no images and computes no network activations.
import json
from pathlib import Path
import numpy as np

out = Path("/work")
out.mkdir(parents=True, exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51, 2), dtype=np.float64)
bias = np.zeros(2, dtype=np.float64)

lum = np.array([0.299, 0.587, 0.114], dtype=np.float64)
g = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.
U = np.ones((3, 3), dtype=np.float64) / 9.

# Channel 0: smoothed luminance in intensity coordinates.
w1[0] = 0.5 * lum[:, None, None] * g
b1[0] = 0.5

# Channels 1..5: thresholded, locally smoothed color opponents.
color_specs = [
    ("green_excess", [-0.5, 1.0, -0.5], 0.020),
    ("blue_excess", [-0.5, -0.5, 1.0], 0.025),
    ("yellow_warmth", [0.5, 0.5, -1.0], 0.025),
    ("red_over_green", [1.0, -1.0, 0.0], 0.025),
    ("green_over_red", [-1.0, 1.0, 0.0], 0.015),
]
for ch, (_, rgb, margin) in enumerate(color_specs, start=1):
    w1[ch] = 0.5 * np.asarray(rgb)[:, None, None] * g
    b1[ch] = -margin

# Channels 6..13: signed derivatives at four orientations.
kx = np.array([[-1., 0., 1.],
               [-2., 0., 2.],
               [-1., 0., 1.]])
ky = kx.T
directions = [kx, ky, kx + ky, kx - ky]
for orientation, spatial in enumerate(directions):
    spatial = spatial / np.maximum(spatial, 0.).sum()
    for polarity, sign in enumerate([1., -1.]):
        ch = 6 + 2 * orientation + polarity
        w1[ch] = 0.5 * sign * lum[:, None, None] * spatial
        b1[ch] = -0.005

# Channels 14..15: dark and bright center-surround spots.
ring = np.ones((3, 3), dtype=np.float64) / 8.
ring[1, 1] = -1.
w1[14] = 0.5 * lum[:, None, None] * ring
w1[15] = -w1[14]
b1[14:16] = -0.006

def kernel():
    return np.zeros((16, 3, 3), dtype=np.float64)

def point(r, c):
    a = np.zeros((3, 3), dtype=np.float64)
    a[r, c] = 1.
    return a

def row(r):
    a = np.zeros((3, 3), dtype=np.float64)
    a[r, :] = 1. / 3.
    return a

def col(c):
    a = np.zeros((3, 3), dtype=np.float64)
    a[:, c] = 1. / 3.
    return a

def edge_energy(k, orientation, amount, spatial=U):
    k[6 + 2 * orientation] += amount * spatial
    k[7 + 2 * orientation] += amount * spatial

def all_edges(k, amount, spatial=U):
    for orientation in range(4):
        edge_energy(k, orientation, amount / 4., spatial)

def spots(k, amount, spatial=U):
    k[14] += amount * spatial
    k[15] += amount * spatial

def suppress_environment(k, green=0.40, blue=0.12, warm=0.08):
    k[1] -= green * U
    k[2] -= blue * U
    k[3] -= warm * U

specs = []

def cue(name, group, k, threshold, width, evidence):
    # Identical filters with offset thresholds form a bounded evidence pair.
    # Their pooled/maximized responses differ by a value in [0, width].
    # Positive evidence favors horse; negative evidence favors cat.
    i = 2 * len(specs)
    assert i + 1 < 50 and width > 0.
    w2[i] = k
    w2[i + 1] = k
    b2[i] = -threshold
    b2[i + 1] = -(threshold + width)
    v = evidence / (2. * width)
    head[i] = [-v, v]
    head[i + 1] = [v, -v]
    specs.append({
        "units": [i, i + 1], "name": name, "group": group,
        "threshold": threshold, "width": width,
        "horse_minus_cat_evidence_bound": evidence
    })

# Units 0..15: broad environmental and fur-color cues.
k = kernel()
k[1] += U
k[5] += 0.30 * U
k[4] -= 0.35 * U
all_edges(k, -0.10)
cue("broad_green_field", "color", k, 0.018, 0.105, 1.40)

k = kernel()
k[5] += U
k[1] += 0.40 * U
k[2] -= 0.15 * U
k[4] -= 0.10 * U
all_edges(k, -0.04)
cue("leaf_green", "color", k, 0.040, 0.140, 0.60)

k = kernel()
k[2] += U
k[1] -= 0.20 * U
all_edges(k, -0.08)
cue("smooth_blue_sky", "color", k, 0.025, 0.130, 1.15)

k = kernel()
k[5] += U
k[2] += 0.60 * U
k[1] -= 0.90 * U
k[3] -= 0.25 * U
all_edges(k, -0.06)
cue("cyan_daylight", "color", k, 0.025, 0.120, 0.45)

k = kernel()
k[3] += U
k[4] -= 1.20 * U
k[1] -= 0.85 * U
all_edges(k, -0.08)
cue("golden_ground", "color", k, 0.022, 0.115, 0.65)

k = kernel()
k[4] += U
k[3] += 0.20 * U
k[0] -= 0.55 * U
all_edges(k, -0.12)
cue("smooth_dark_chestnut", "color", k, 0.008, 0.065, 0.85)

k = kernel()
k[3] += U
k[4] += 0.50 * U
k[0] -= 0.35 * U
k[1] -= 0.60 * U
all_edges(k, -0.10)
cue("ginger_fur", "color", k, 0.150, 0.120, -0.55)

k = kernel()
k[4] += U
k[2] += 0.55 * U
k[1] -= 0.80 * U
k[3] -= 0.30 * U
all_edges(k, -0.05)
cue("saturated_red_magenta", "color", k, 0.160, 0.170, -0.55)

# Units 16..25: fine texture, with outdoor-color suppression.
k = kernel()
spots(k, 1.)
all_edges(k, -0.32)
suppress_environment(k)
cue("fine_center_surround_texture", "texture", k, 0.008, 0.042, -0.32)

k = kernel()
edge_energy(k, 0, 1.)
edge_energy(k, 1, -0.30)
spots(k, 0.35)
suppress_environment(k, green=0.45)
cue("horizontal_variation_fur", "texture", k, 0.045, 0.095, -0.14)

k = kernel()
edge_energy(k, 1, 1.)
edge_energy(k, 0, -0.30)
spots(k, 0.35)
suppress_environment(k, green=0.45)
cue("vertical_variation_fur", "texture", k, 0.045, 0.095, -0.14)

k = kernel()
edge_energy(k, 2, 0.50)
edge_energy(k, 3, 0.50)
edge_energy(k, 0, -0.175)
edge_energy(k, 1, -0.175)
spots(k, 0.25)
suppress_environment(k)
cue("diagonal_fur_texture", "texture", k, 0.035, 0.090, -0.16)

k = kernel()
localized = -np.ones((3, 3), dtype=np.float64) / 8.
localized[1, 1] = 1.
spots(k, 1., localized)
all_edges(k, 0.18)
suppress_environment(k, green=0.20, blue=0.06, warm=0.04)
cue("localized_speckled_texture", "texture", k, 0.012, 0.050, -0.20)

# Units 26..39: compact bilateral, triangular, and pointed motifs.
eye_pair = np.zeros((3, 3), dtype=np.float64)
eye_pair[1, 0] = eye_pair[1, 2] = 0.50
eye_pair[1, 1] = -0.60
eye_pair[0, 1] = eye_pair[2, 1] = -0.20

k = kernel()
k[14] += eye_pair
k[15] += 0.10 * point(1, 1)
k[1] -= 0.08 * U
cue("separated_dark_eye_pair", "compact_shape", k, 0.008, 0.040, -0.26)

triangle = np.zeros((3, 3), dtype=np.float64)
triangle[0, 0] = triangle[0, 2] = 0.35
triangle[2, 1] = 0.30
triangle[0, 1] = -0.30
triangle[1, 0] = triangle[1, 2] = -0.20
triangle[2, 0] = triangle[2, 2] = -0.15
k = kernel()
k[14] += triangle
k[15] += 0.20 * point(1, 1)
k[1] -= 0.08 * U
cue("eye_nose_triangle", "compact_shape", k, 0.010, 0.045, -0.25)

k = kernel()
k[15] += eye_pair
k[14] += 0.15 * point(1, 1) + 0.10 * point(0, 1)
k[1] -= 0.06 * U
cue("paired_bright_muzzle", "compact_shape", k, 0.012, 0.050, -0.16)

k = kernel()
k[14] += 0.80 * eye_pair
k[9] += 0.15 * row(0)
k[8] += 0.15 * row(2)
edge_energy(k, 0, -0.10)
cue("compact_eye_brow_band", "compact_shape", k, 0.015, 0.050, -0.18)

for inverse, name in [(False, "bright_pointed_ear"), (True, "dark_pointed_ear")]:
    k = kernel()
    left_good, right_good = (10, 13) if not inverse else (11, 12)
    left_bad, right_bad = (11, 12) if not inverse else (10, 13)
    k[left_good] += 0.50 * point(1, 0)
    k[right_good] += 0.50 * point(1, 2)
    k[left_bad] -= 0.35 * point(1, 0)
    k[right_bad] -= 0.35 * point(1, 2)
    edge_energy(k, 1, -0.10, (row(0) + row(2)) / 2.)
    k[1] -= 0.06 * U
    cue(name, "compact_shape", k, 0.028, 0.080, -0.16)

k = kernel()
k[14] += 0.45 * point(1, 1)
k[7] += 0.15 * point(1, 0)
k[6] += 0.15 * point(1, 2)
k[9] += 0.15 * point(0, 1)
k[8] += 0.15 * point(2, 1)
surround = np.ones((3, 3), dtype=np.float64) / 8.
surround[1, 1] = 0.
k[14] -= 0.40 * surround
k[15] -= 0.20 * point(1, 1)
k[1] -= 0.08 * U
cue("compact_dark_center", "compact_shape", k, 0.018, 0.065, -0.22)

# Units 40..49: sustained elongated contours and parallel strokes.
for inverse, name, evidence in [
    (False, "dark_vertical_stroke", 0.28),
    (True, "bright_vertical_stroke", 0.22)
]:
    k = kernel()
    left_good, right_good = (7, 6) if not inverse else (6, 7)
    left_bad, right_bad = (6, 7) if not inverse else (7, 6)
    k[left_good] += 0.50 * col(0)
    k[right_good] += 0.50 * col(2)
    k[left_bad] -= 0.25 * col(0)
    k[right_bad] -= 0.25 * col(2)
    edge_energy(k, 1, -0.60)
    spots(k, -0.20)
    cue(name, "elongated_shape", k, 0.025, 0.080, evidence)

for good, bad, name in [
    (8, 9, "long_positive_horizontal_contour"),
    (9, 8, "long_negative_horizontal_contour")
]:
    k = kernel()
    k[good] += row(1)
    k[bad] -= 0.30 * row(1)
    edge_energy(k, 0, -0.55)
    spots(k, -0.25)
    cue(name, "elongated_shape", k, 0.050, 0.100, 0.13)

k = kernel()
k[14] += 0.50 * col(0) + 0.50 * col(2) - 0.70 * col(1)
edge_energy(k, 1, -0.45)
k[15] -= 0.12 * U
cue("parallel_vertical_dark_structure", "elongated_shape", k, 0.010, 0.045, 0.14)

assert len(specs) == 25

# Unit 50: constant, providing a modest cat-default decision offset.
b2[50] = 1.
head[50] = [0.225, -0.225]

arrays = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,)
}
for name, a in arrays.items():
    assert a.shape == expected[name]
    assert a.dtype == np.dtype("float64")
    assert np.isfinite(a).all()
assert sum(a.size for a in arrays.values()) == 7947

np.savez(out / "answer.npz", **arrays)

description = {
    "method": "Fixed analytic heuristic filters; no fitting or image evaluation.",
    "layer1": {
        "0": "Smoothed luminance",
        "1-5": [s[0] for s in color_specs],
        "6-13": "Positive/negative x, y, and two diagonal luminance derivatives",
        "14-15": "Dark/bright center-surround contrast"
    },
    "layer2_paired_cues": specs,
    "layer2_unit_50": "Constant cat-default offset",
    "behavioral_tests": "None",
    "accuracy": "Unknown"
}
(out / "design.json").write_text(json.dumps(description, indent=2))
print("Saved /work/answer.npz")
print("Parameters:", sum(a.size for a in arrays.values()))
print("All arrays: finite float64, with requested shapes.")
for name, a in arrays.items():
    print(name, a.shape, a.dtype, "nonzero weights:", np.count_nonzero(a))
