# WHY: Construct fixed analytic filters and heuristic readout weights.
# This code creates and inspects tensors only; it does not process any image
# or compute network outputs or activations.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
score = np.zeros(51, dtype=np.float64)
descriptions = []

luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)
v = np.array([0.25, 0.5, 0.25], dtype=np.float64)
gauss = np.outer(v, v)
uniform = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)
center = np.zeros((3, 3), dtype=np.float64)
center[1, 1] = 1.0

kx = np.array([[-1., 0., 1.],
               [-2., 0., 2.],
               [-1., 0., 1.]], dtype=np.float64) / 8.0
ky = kx.T.copy()
directions = [kx, ky, (kx + ky) / np.sqrt(2.0),
              (kx - ky) / np.sqrt(2.0)]
direction_names = ["vertical contour", "horizontal contour",
                   "descending-diagonal normal", "ascending-diagonal normal"]

# Channels 0--7: opposite-polarity pairs of luminance derivatives.
for orientation, kernel in enumerate(directions):
    w1[2 * orientation] = luma[:, None, None] * kernel
    w1[2 * orientation + 1] = -w1[2 * orientation]

# Channels 8--9: positive and negative fine center-surround contrast.
lap = np.full((3, 3), -1.0 / 16.0, dtype=np.float64)
lap[1, 1] = 0.5
w1[8] = luma[:, None, None] * lap
w1[9] = -w1[8]
b1[8:10] = -0.008

# Channels 10--13: smoothed blue, yellow/warm, red, and green opponency.
opponents = [
    [-0.5, -0.5, 1.0],
    [0.5, 0.5, -1.0],
    [1.0, -0.5, -0.5],
    [-0.5, 1.0, -0.5],
]
for ch, coefficients in enumerate(opponents, start=10):
    w1[ch] = np.asarray(coefficients)[:, None, None] * gauss
    b1[ch] = -0.025

# Channel 14: luminance plus one; channel 15: constant one.
w1[14, :, 1, 1] = luma
b1[14] = 1.0
b1[15] = 1.0

perpendicular = [1, 0, 3, 2]

def signed_derivative(unit, orientation, spatial, coefficient):
    w2[unit, 2 * orientation] += coefficient * spatial
    w2[unit, 2 * orientation + 1] -= coefficient * spatial

def absolute_derivative(unit, orientation, spatial, coefficient):
    w2[unit, 2 * orientation] += coefficient * spatial
    w2[unit, 2 * orientation + 1] += coefficient * spatial

def fine_contrast(unit, spatial, coefficient):
    w2[unit, 8] += coefficient * spatial
    w2[unit, 9] += coefficient * spatial

def point(dy, dx):
    result = np.zeros((3, 3), dtype=np.float64)
    result[1 + int(dy), 1 + int(dx)] = 1.0
    return result

# Tangential averaging masks. Diagonal masks have the same tangential
# second moment as the axial masks, accounting for lattice spacing.
long_masks = []
m = np.zeros((3, 3), dtype=np.float64)
m[:, 1] = 1.0 / 3.0
long_masks.append(m)
long_masks.append(m.T.copy())
m = np.zeros((3, 3), dtype=np.float64)
m[0, 2] = m[2, 0] = 1.0 / 6.0
m[1, 1] = 2.0 / 3.0
long_masks.append(m)
long_masks.append(np.fliplr(m).copy())

idx = 0
# Units 0--23: three scales of signed, orientation-selective contours.
# The short-scale bank is a contrast reference; the longer banks reward
# persistent axial contours and penalize persistent diagonal contours.
banks = [
    ("short contrast reference", [center] * 4, [-0.40] * 4),
    ("tangentially coherent contour", long_masks,
     [0.90, 1.50, -0.60, -0.60]),
    ("broad coherent contour", [gauss] * 4,
     [0.30, 0.45, -0.125, -0.125]),
]
for bank_name, spatial_masks, coefficients in banks:
    for orientation in range(4):
        for polarity in (1.0, -1.0):
            mask = spatial_masks[orientation]
            signed_derivative(idx, orientation, mask, polarity)
            absolute_derivative(idx, perpendicular[orientation], mask, -0.85)
            score[idx] = coefficients[orientation]
            descriptions.append(
                f"{idx}: {bank_name}, {direction_names[orientation]}, "
                f"polarity {polarity:+g}"
            )
            idx += 1

# Units 24--39: two-arm corner templates, with opposite-side continuation
# penalties. Each bank covers four quadrants and both contrast polarities.
corner_banks = [
    ("axial corner", 0, 1, (0, 1), (1, 0), 0.15),
    ("diagonal corner", 2, 3, (1, 1), (-1, 1), -0.15),
]
for name, o1, o2, n1, n2, coefficient in corner_banks:
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            a1 = point(s2 * n2[0], s2 * n2[1])
            a2 = point(s1 * n1[0], s1 * n1[1])
            outside1 = point(-s2 * n2[0], -s2 * n2[1])
            outside2 = point(-s1 * n1[0], -s1 * n1[1])
            for polarity in (1.0, -1.0):
                signed_derivative(idx, o1, a1, 0.5 * polarity * s1)
                signed_derivative(idx, o2, a2, 0.5 * polarity * s2)
                absolute_derivative(idx, o2, a1, -0.425)
                absolute_derivative(idx, o1, a2, -0.425)
                absolute_derivative(idx, o1, outside1, -0.08)
                absolute_derivative(idx, o2, outside2, -0.08)
                b2[idx] = -0.004
                score[idx] = coefficient
                descriptions.append(
                    f"{idx}: {name}, quadrant ({s1},{s2}), "
                    f"polarity {polarity:+g}"
                )
                idx += 1

assert idx == 40

def color_unit(name, spatial, coefficients, threshold, readout,
               fine_coefficient=0.0):
    global idx
    for channel, coefficient in coefficients.items():
        w2[idx, channel] += coefficient * spatial
    fine_contrast(idx, spatial, fine_coefficient)
    b2[idx] = -threshold
    score[idx] = readout
    descriptions.append(f"{idx}: {name}")
    idx += 1

# Units 40--47: color-region cues. Warm-color combinations suppress
# vegetation and pure red; red combinations suppress orange/brown.
color_unit("broad blue region", uniform,
           {10: 1.0, 12: -0.10, 13: -0.10},
           0.010, 0.30, -0.12)
color_unit("bright blue region", uniform,
           {10: 1.0, 14: 0.15, 12: -0.05},
           0.300, 0.18, -0.08)
color_unit("strong local blue", center,
           {10: 1.0, 12: -0.10},
           0.240, 0.08)

red_coefficients = {12: 1.0, 11: -1.35, 13: -0.25}
color_unit("broad saturated red rather than orange", uniform,
           red_coefficients, 0.015, 0.35, -0.08)
color_unit("strong local saturated red", center,
           red_coefficients, 0.140, 0.10)

warm_coefficients = {11: 1.0, 12: -0.50, 13: -0.85, 10: -0.20}
color_unit("broad tan/orange rather than green or pure red", uniform,
           warm_coefficients, 0.010, -0.38, -0.05)
color_unit("local tan/orange region", center,
           warm_coefficients, 0.045, -0.10)
color_unit("warm region with fine texture", uniform,
           warm_coefficients, 0.020, -0.12, 0.25)

assert idx == 48

# Units 48--49: fine contrast and excess fine contrast relative to gradients.
fine_contrast(idx, uniform, 1.0)
score[idx] = -0.04
descriptions.append(f"{idx}: locally averaged fine contrast")
idx += 1

fine_contrast(idx, uniform, 1.0)
absolute_derivative(idx, 0, uniform, -0.18)
absolute_derivative(idx, 1, uniform, -0.18)
b2[idx] = -0.003
score[idx] = -0.14
descriptions.append(f"{idx}: excess fine texture relative to broad gradients")
idx += 1

# Unit 50: bright, approximately neutral and smooth region.
w2[idx, 14] += uniform
for ch in (10, 11, 12, 13):
    w2[idx, ch] -= 0.40 * uniform
absolute_derivative(idx, 0, uniform, -0.30)
absolute_derivative(idx, 1, uniform, -0.30)
fine_contrast(idx, uniform, -0.20)
b2[idx] = -1.45
score[idx] = 0.04
descriptions.append(f"{idx}: bright neutral smooth region")
idx += 1
assert idx == 51

# A constant-channel padding mask is zero on full 3x3 neighborhoods and
# strongly negative where a second-layer neighborhood extends off the image.
w2[:, 15, :, :] += 4.0
b2 -= 36.0

# Positive score favors truck (output 1); negative score favors cat (output 0).
head = np.column_stack((-0.5 * score, 0.5 * score)).astype(np.float64)
bias = np.array([0.002, -0.002], dtype=np.float64)

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,)
}
for name, array in tensors.items():
    assert array.shape == expected[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6

np.savez("/work/answer.npz", **tensors)
with open("/work/design.txt", "w") as f:
    f.write("Fixed analytic construction; no images or behavioral fitting.\n")
    f.write("h1 0-7: signed luminance derivatives in four orientations.\n")
    f.write("h1 8-9: signed fine center-surround contrast.\n")
    f.write("h1 10-13: blue, warm, red, green opponency.\n")
    f.write("h1 14: luminance plus one; h1 15: constant one.\n")
    f.write("\n".join(descriptions))
    f.write("\nReadout: positive score is truck; negative score is cat.\n")

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in tensors.values()))
for name, array in tensors.items():
    print(name, array.shape, str(array.dtype),
          "finite:", bool(np.isfinite(array).all()),
          "max_abs:", float(np.max(np.abs(array))))
print("No images, network outputs, activations, or accuracy scores computed.")
