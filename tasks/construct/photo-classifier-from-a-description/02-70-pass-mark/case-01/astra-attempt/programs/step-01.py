# WHY: Fixed analytic construction of the requested CNN; no images, network
# executions, behavioral objectives, fitting, or outside resources are used.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51, 2), dtype=np.float64)
bias = np.array([0.315, -0.315], dtype=np.float64)

# First-layer features. Color expressions use RGB intensities in [0,1].
# Channel 0 is a spatial constant, used to recognize padding boundaries.
b1[0] = 1.0
for c in range(3):
    w1[1+c, c, 1, 1] = 0.5
    b1[1+c] = 0.5

gauss = np.array([[1., 2., 1.],
                  [2., 4., 2.],
                  [1., 2., 1.]], dtype=np.float64) / 16.0

def opponent(channel, rgb_coefficients, threshold):
    coefficients = np.asarray(rgb_coefficients, dtype=np.float64)
    assert abs(coefficients.sum()) < 1e-14
    w1[channel] = 0.5 * coefficients[:, None, None] * gauss[None, :, :]
    b1[channel] = -threshold

opponent(4, [-0.5, 1.0, -0.5], 0.010)  # green excess
opponent(5, [1.0, -1.0, 0.0], 0.015)   # red over green
opponent(6, [0.0, -1.0, 1.0], 0.015)   # blue over green
opponent(7, [-0.5, -0.5, 1.0], 0.012)  # blue/sky excess
opponent(8, [0.5, 0.5, -1.0], 0.018)   # yellow/earth excess

luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)
dy = np.array([[-1., -2., -1.],
               [0., 0., 0.],
               [1., 2., 1.]], dtype=np.float64) / 4.0
dx = dy.T.copy()
vertical_dark = np.outer([0.25, 0.5, 0.25], [0.5, -1.0, 0.5])
horizontal_dark = vertical_dark.T.copy()
dark_spot = np.full((3, 3), 1.0 / 8.0, dtype=np.float64)
dark_spot[1, 1] = -1.0

for channel, kernel, threshold in [
    (9, dy, 0.018), (10, -dy, 0.018),
    (11, dx, 0.018), (12, -dx, 0.018),
    (13, vertical_dark, 0.012),
    (14, horizontal_dark, 0.012),
    (15, dark_spot, 0.018),
]:
    assert abs(kernel.sum()) < 1e-14
    w1[channel] = 0.5 * luma[:, None, None] * kernel[None, :, :]
    b1[channel] = -threshold

wide = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)
point = np.zeros((3, 3), dtype=np.float64)
point[1, 1] = 1.0
horizontal = np.zeros((3, 3), dtype=np.float64)
horizontal[1, :] = 1.0 / 3.0
vertical = horizontal.T.copy()

grass = {4: 1.0, 5: -0.80, 6: -0.65}
sky = {7: 1.0, 5: -0.80, 6: -0.20, 4: -0.10}
earth = {8: 1.0, 5: -0.60, 6: -0.30}
bright_smooth = {
    1: 0.299, 2: 0.587, 3: 0.114,
    4: -0.80, 5: -0.70, 6: -0.35, 7: -0.50,
    9: -0.35, 10: -0.35, 11: -0.20, 12: -0.20,
}

boundary_offsets = {
    "top": (0, 1), "bottom": (2, 1),
    "left": (1, 0), "right": (1, 2),
}
M = 32.0
manifest = []
next_channel = 0

def spatial_support(scope):
    if scope in ("global", "interior"):
        return wide.copy()
    k = np.ones((3, 3), dtype=np.float64)
    parts = scope.split("-")
    if "top" in parts:
        k[0, :] = 0.0
    if "bottom" in parts:
        k[2, :] = 0.0
    if "left" in parts:
        k[:, 0] = 0.0
    if "right" in parts:
        k[:, 2] = 0.0
    return k / k.sum()

def color_kernel(coefficients, spatial):
    k = np.zeros((16, 3, 3), dtype=np.float64)
    for channel, coefficient in coefficients.items():
        k[channel] += coefficient * spatial
    return k

def add_position_gate(kernel, base_bias, scope):
    k = kernel.copy()
    b = float(base_bias)
    if scope == "interior":
        # All four constant-channel neighbors must exist.
        for location in boundary_offsets.values():
            k[0, location[0], location[1]] += M
        b -= 4.0 * M
        pool_fraction = 1.0
    elif scope == "global":
        pool_fraction = 1.0
    else:
        # Missing neighboring constants identify an edge or exact corner.
        parts = scope.split("-")
        for part in parts:
            row, col = boundary_offsets[part]
            k[0, row, col] -= M
        pool_fraction = 0.5 ** len(parts)
    return k, b, pool_fraction

def set_score_weight(channel, coefficient):
    # Horse logit minus cat logit equals the signed evidence score.
    head[channel, 0] = -0.5 * coefficient
    head[channel, 1] = 0.5 * coefficient

def clipped_feature(name, kernel, threshold, width, score_cap, scope="global"):
    global next_channel
    i = next_channel
    assert i + 1 < 51
    k, b, fraction = add_position_gate(kernel, -threshold, scope)
    w2[i] = k
    w2[i+1] = k
    b2[i] = b
    b2[i+1] = b - width
    gain = score_cap / (width * fraction)
    set_score_weight(i, gain)
    set_score_weight(i+1, -gain)
    manifest.append({
        "channels": [i, i+1], "name": name, "scope": scope,
        "threshold": threshold, "clip_width": width,
        "signed_score_bound": score_cap,
    })
    next_channel += 2

def color_feature(name, coefficients, threshold, width, score_cap,
                  scope="global", spatial=None):
    if spatial is None:
        spatial = spatial_support(scope)
    clipped_feature(name, color_kernel(coefficients, spatial),
                    threshold, width, score_cap, scope)

# 0-15: green field evidence, extent, and boundary coverage.
color_feature("broad green field", grass, .008, .100, .780)
color_feature("concentrated green discount", grass, .060, .120, -.080,
              spatial=point)
color_feature("lower-edge grass", grass, .008, .100, .220, "bottom")
color_feature("upper-edge foliage", grass, .012, .100, .060, "top")
color_feature("left-edge greenery", grass, .012, .100, .085, "left")
color_feature("right-edge greenery", grass, .012, .100, .085, "right")
color_feature("lower-left grass coverage", grass, .008, .100, .060,
              "bottom-left")
color_feature("lower-right grass coverage", grass, .008, .100, .060,
              "bottom-right")

# 16-25: blue sky and its vertical placement.
color_feature("broad blue sky", sky, .018, .160, .260)
color_feature("upper-edge blue sky", sky, .018, .140, .380, "top")
color_feature("lower-edge blue material discount", sky, .018, .140, -.170,
              "bottom")
color_feature("upper-left sky coverage", sky, .018, .140, .065, "top-left")
color_feature("upper-right sky coverage", sky, .018, .140, .065, "top-right")

# 26-31: warm ground below versus warm fur/material above.
color_feature("warm earth presence", earth, .025, .160, .060)
color_feature("warm lower ground", earth, .025, .140, .200, "bottom")
color_feature("warm upper material discount", earth, .025, .140, -.180, "top")

# 32-35: bright, low-chroma, low-gradient upper/lower background.
color_feature("bright smooth upper background", bright_smooth,
              .520, .300, .240, "top")
color_feature("bright smooth lower material discount", bright_smooth,
              .520, .300, -.120, "bottom")

# 36-39: extended horizontal silhouette edges of either polarity.
for positive, opposite, name in [
    (9, 10, "downward-brightening horizontal silhouette"),
    (10, 9, "upward-brightening horizontal silhouette"),
]:
    k = np.zeros((16, 3, 3), dtype=np.float64)
    k[positive] = horizontal
    k[opposite] -= .25 * wide
    k[11] -= .40 * wide
    k[12] -= .40 * wide
    clipped_feature(name, k, .040, .200, .130, "interior")

# 40-41: long narrow dark vertical strokes, a leg/fence cue.
k = np.zeros((16, 3, 3), dtype=np.float64)
k[13] = vertical
k[14] = -.65 * vertical
k[9] = -.25 * vertical
k[10] = -.25 * vertical
clipped_feature("extended dark vertical strokes", k,
                .025, .130, .250, "interior")

# 42-43: narrow horizontal dark facial/whisker-like structure.
k = np.zeros((16, 3, 3), dtype=np.float64)
k[14] = horizontal
k[13] = -.55 * horizontal
k[11] = -.18 * horizontal
k[12] = -.18 * horizontal
clipped_feature("dark horizontal facial lines", k,
                .025, .140, -.100, "interior")

# 44-45: dark eye/eye/nose triangle with intervening-space penalties.
k = np.zeros((16, 3, 3), dtype=np.float64)
k[15] = np.array([[.50, -.35, .50],
                  [-.15, -.15, -.15],
                  [-.20, .50, -.20]], dtype=np.float64)
k[13] = -.15 * wide
clipped_feature("small dark facial triangle", k,
                .030, .080, -.120, "interior")

# 46-47: blue-above/green-below chromatic horizon.
upper = np.zeros((3, 3), dtype=np.float64)
upper[0, :] = 1.0 / 3.0
lower = np.zeros((3, 3), dtype=np.float64)
lower[2, :] = 1.0 / 3.0
k = color_kernel(sky, .5 * (upper - lower))
k += color_kernel(grass, .5 * (lower - upper))
clipped_feature("blue-to-green downward color transition", k,
                .018, .100, .180, "interior")

# 48-49: fine dark spot texture after discounting elongated ridges.
k = np.zeros((16, 3, 3), dtype=np.float64)
k[15] = wide
k[13] = -.30 * wide
k[14] = -.30 * wide
clipped_feature("fine non-elongated dark texture", k,
                .008, .080, -.100, "interior")

# 50: modest cat-directed evidence for strongly reddish material.
assert next_channel == 50
k = color_kernel({5: 1.0, 8: -.25}, wide)
w2[50], b2[50], _ = add_position_gate(k, -.065, "global")
set_score_weight(50, -.8)
manifest.append({
    "channels": [50], "name": "strong reddish material",
    "scope": "global", "threshold": .065, "score_coefficient": -.8,
})

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected_shapes = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,),
}
for name, array in tensors.items():
    assert array.shape == expected_shapes[name]
    assert array.dtype == np.dtype("float64")
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6

# Weight-only, domain-wide interval bounds; this is not network execution.
h1_upper = np.maximum(0.0, np.abs(w1).sum(axis=(1, 2, 3)) + b1)
assert np.max(h1_upper) <= 1.0 + 1e-12
h2_upper = np.maximum(
    0.0,
    (np.maximum(w2, 0.0) * h1_upper[None, :, None, None]).sum(axis=(1, 2, 3))
    + b2
)
logit_abs_bound = h2_upper @ np.abs(head) + np.abs(bias)
assert np.isfinite(logit_abs_bound).all()

for i in range(0, 50, 2):
    assert np.array_equal(w2[i], w2[i+1])
    assert np.array_equal(head[i], -head[i+1])
    assert b2[i] > b2[i+1]

np.savez("/work/answer.npz", **tensors)
with open("/work/design_manifest.json", "w") as f:
    json.dump({
        "construction": "fixed analytic scene/color/shape prior",
        "horse_minus_cat_bias": float(bias[1] - bias[0]),
        "second_layer_blocks": manifest,
        "domain_wide_logit_absolute_bound": logit_abs_bound.tolist(),
        "network_executions": 0,
    }, f, indent=2)

# Inspect only the saved weight artifact.
with np.load("/work/answer.npz", allow_pickle=False) as saved:
    assert set(saved.files) == set(expected_shapes)
    for name in expected_shapes:
        assert np.array_equal(saved[name], tensors[name])

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in tensors.values()))
print("Largest absolute submitted weight:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Weight-derived absolute logit bounds:", logit_abs_bound.tolist())
print("All shapes, float64 dtypes, finite entries, and paired-feature checks passed.")
print("No images or network executions were used.")
