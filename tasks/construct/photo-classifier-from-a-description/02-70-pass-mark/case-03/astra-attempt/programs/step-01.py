# WHY: Construct the stated CNN analytically from color-opponent filters,
# contrast filters, and hand-specified semantic cues, without running a network.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)
w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51, 2), dtype=np.float64)
bias = np.array([0.0225, -0.0225], dtype=np.float64)

gauss = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.
luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)

# First-layer units 0:3: softly averaged RGB in [0,1].
for c in range(3):
    w1[c, c] = 0.5 * gauss
    b1[c] = 0.5

# Unit 3: constant field, for thresholds and boundary localization.
b1[3] = 1.

# Units 4:7: positive red-green, green-red, and blue-green opponency.
for j, rgb in [
    (4, [1., -1., 0.]),
    (5, [-1., 1., 0.]),
    (6, [0., -1., 1.]),
]:
    w1[j] = 0.5 * np.asarray(rgb)[:, None, None] * gauss

# Unit 7: excess luminance above 0.55.
w1[7] = 0.5 * luma[:, None, None] * gauss
b1[7] = 0.5 - 0.55

# Units 8:16: positive/negative luminance derivatives in four directions.
derivatives = [
    np.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 4.,
    np.array([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]) / 4.,
    np.array([[-2., -1., 0.], [-1., 0., 1.], [0., 1., 2.]]) / 4.,
    np.array([[0., 1., 2.], [-1., 0., 1.], [-2., -1., 0.]]) / 4.,
]
for d, kernel in enumerate(derivatives):
    for polarity, sign in enumerate([1., -1.]):
        w1[8 + 2*d + polarity] = (
            0.5 * sign * luma[:, None, None] * kernel
        )

def vec(entries):
    result = np.zeros(16, dtype=np.float64)
    for j, value in entries.items():
        result[j] = value
    return result

Y = vec({0: luma[0], 1: luma[1], 2: luma[2]})
energy = vec({j: 0.25 for j in range(8, 16)})
orient_energy = [
    vec({8 + 2*d: 1., 9 + 2*d: 1.}) for d in range(4)
]
signed_derivative = [
    vec({8 + 2*d: 1., 9 + 2*d: -1.}) for d in range(4)
]

center = np.zeros((3, 3), dtype=np.float64)
center[1, 1] = 1.
area = np.ones((3, 3), dtype=np.float64) / 9.
wide = np.zeros((3, 3), dtype=np.float64)
wide[1, :] = 1. / 3.
tall = wide.T.copy()

# All coefficients below are fixed design constants, not fitted parameters.
warm = vec({
    0: 0.60, 1: 0.40, 2: -1., 3: -0.035,
    5: -1.40, 6: -1.10, 7: -1.40
})
dark = -Y + vec({3: 0.34, 5: -0.50, 6: -0.50})
red = vec({0: 1., 1: -1.60, 2: 0.60, 3: -0.11, 7: 0.30})
yellow = vec({1: 1., 2: -1., 3: -0.23, 4: -0.65, 5: -1.80, 7: 0.35})
blue = vec({0: -0.55, 1: -0.45, 2: 1., 3: -0.045})
cyan = vec({0: -1., 1: -1., 2: 2., 3: -0.14, 6: -1.50})
magenta = vec({0: 0.50, 1: -1., 2: 0.50, 3: -0.13})
green = vec({0: -0.50, 1: 1., 2: -0.50, 3: -0.05})
vivid_green = green + vec({3: -0.18}) - 0.65 * energy
chroma = vec({1: 1., 2: -1., 4: 1., 5: 1., 6: 2.})

descriptions = []
next_unit = 0

def add_feature(name, vector, kernel, coefficient, threshold=0.,
                interior=False, gate=None):
    global next_unit
    j = next_unit
    assert j < 51
    w2[j] = vector[:, None, None] * kernel[None, :, :]
    b2[j] = -float(threshold)
    if interior:
        # Missing constant neighbors suppress padding-edge artifacts.
        for r, c in [(0, 1), (2, 1), (1, 0), (1, 2)]:
            w2[j, 3, r, c] += 4.
        b2[j] -= 16.
    if gate is not None:
        # Only the selected boundary row survives. Compensate for the
        # following 2x2 pooling, whose other row is suppressed.
        r = 0 if gate == "top" else 2
        w2[j, 3, r, 1] -= 4.
        w2[j] *= 2.
        b2[j] *= 2.
    # Positive coefficient favors bird, negative favors horse.
    head[j, 0] = coefficient / 2.
    head[j, 1] = -coefficient / 2.
    descriptions.append({
        "unit": j, "name": name,
        "bird_minus_horse_coefficient": float(coefficient)
    })
    next_unit += 1

# 0:10 -- patch size, smoothness, and aspect of warm/dark coat-like regions.
add_feature("fine warm patch", warm, center, 0.40)
add_feature("broad warm patch", warm, area, -0.45)
add_feature("smooth broad warm coat", warm - 0.85*energy, area, -1.10)
add_feature("horizontal warm extent", warm, wide, -0.22)
add_feature("vertical warm extent", warm, tall, 0.22)
add_feature("fine dark detail", dark, center, 0.40)
add_feature("broad dark region", dark, area, -0.25)
add_feature("smooth broad dark coat", dark - energy, area, -0.65)
add_feature("horizontal dark extent", dark, wide, -0.25)
add_feature("vertical dark extent", dark, tall, 0.25)

# 10:20 -- saturated plumage-like chromatic evidence.
add_feature("fine red excess", red, center, 1.25)
add_feature("broad red excess", red, area, 0.85)
add_feature("fine saturated yellow", yellow, center, 1.00)
add_feature("broad saturated yellow", yellow, area, 0.80)
add_feature("fine blue excess", blue, center, 0.30)
add_feature("broad blue excess", blue, area, 0.40)
add_feature("saturated cyan", cyan, center, 0.25)
add_feature("saturated magenta", magenta, center, 0.50)
add_feature("smooth vivid green", vivid_green, center, 0.30)
add_feature("very high chroma", chroma + vec({3: -0.48}), area, 0.25)

# 20:26 -- coarse landscape context at the image boundaries.
top_kernel = np.outer([0., 0.5, 0.5], [0.25, 0.5, 0.25])
bottom_kernel = np.outer([0.5, 0.5, 0.], [0.25, 0.5, 0.25])
add_feature("top blue: discount sky-only evidence", blue, top_kernel, -0.60, gate="top")
add_feature("bottom blue: water-like context", blue, bottom_kernel, 0.30, gate="bottom")
add_feature("top green: foliage-like context", green, top_kernel, 0.24, gate="top")
add_feature("bottom green: field-like context", green, bottom_kernel, -0.30, gate="bottom")
add_feature("bottom warm: discount earth-colored background", warm, bottom_kernel, 0.26, gate="bottom")
add_feature("top warm: discount warm background", warm, top_kernel, 0.08, gate="top")

# 26:32 -- isolated detail versus dense texture, plus orientation balance.
add_feature("fine contrast energy", energy, center, 0.40, interior=True)
add_feature("broad contrast energy", energy, area, -0.40, interior=True)
for d, (name, coefficient) in enumerate([
    ("vertical-contour energy", -0.18),
    ("horizontal-contour energy", 0.10),
    ("first oblique-contour energy", 0.04),
    ("second oblique-contour energy", 0.04),
]):
    add_feature(name, orient_energy[d], area, coefficient, interior=True)

# 32:44 -- paired-edge ridges, with transverse texture suppressed.
long_axis = np.array([0.25, 0.50, 0.25])
narrow = np.array([-0.5, 0.5, 0.])
broad = np.array([-0.5, 0., 0.5])

def add_ridge(name, direction, kernel, coefficient, sign, threshold):
    global next_unit
    j = next_unit
    add_feature(
        name, sign*signed_derivative[direction], kernel,
        coefficient, threshold=threshold, interior=True
    )
    perpendicular = {0: 1, 1: 0, 2: 3, 3: 2}[direction]
    w2[j] -= 0.20 * orient_energy[perpendicular][:, None, None] * area

for name, d, kernel, coefficients in [
    ("thin vertical", 0, np.outer(long_axis, narrow), (-0.60, -0.45)),
    ("thin horizontal", 1, np.outer(narrow, long_axis), (0.22, 0.15)),
    ("wide vertical", 0, np.outer(long_axis, broad), (0.10, 0.07)),
    ("wide horizontal", 1, np.outer(broad, long_axis), (-0.15, -0.10)),
]:
    for polarity, sign in enumerate([1., -1.]):
        add_ridge(
            name + (" dark ridge" if sign > 0 else " light ridge"),
            d, kernel, coefficients[polarity], sign, 0.015
        )

for d in (2, 3):
    for sign in (1., -1.):
        add_ridge(
            f"oblique {d-1} " + ("dark ridge" if sign > 0 else "light ridge"),
            d, derivatives[d] * 0.5, 0.06, sign, 0.015
        )

# 44:48 -- torso-over-legs arch contrasts and vertically reversed controls.
arch = np.array([
    [0., -2., 0.],
    [-1., 3., -1.],
    [-1., 3., -1.]
], dtype=np.float64) / 6.
add_feature("dark upper-connected arch", Y, arch, -0.28, 0.020, interior=True)
add_feature("light upper-connected arch", -Y, arch, -0.24, 0.020, interior=True)
add_feature("dark reversed-arch control", Y, arch[::-1], 0.14, 0.020, interior=True)
add_feature("light reversed-arch control", -Y, arch[::-1], 0.12, 0.020, interior=True)

# 48:51 -- compact eye/marking-like luminance and chromatic details.
dark_spot = np.full((3, 3), 1./8., dtype=np.float64)
dark_spot[1, 1] = -1.
add_feature("compact dark spot", Y, dark_spot, 0.30, 0.015, interior=True)
add_feature("compact light spot", -Y, dark_spot, 0.16, 0.015, interior=True)
add_feature("compact chromatic marking", chroma, -dark_spot, 0.25, 0.020, interior=True)
assert next_unit == 51

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected_shapes = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,)
}
for name, array in tensors.items():
    assert array.shape == expected_shapes[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6

np.savez("/work/answer.npz", **tensors)
with open("/work/design.json", "w") as f:
    json.dump({
        "method": "Fixed analytic construction; no network executions or fitting.",
        "h1": [
            "0-2: smoothed RGB",
            "3: constant",
            "4-6: rectified color opponency",
            "7: excess luminance",
            "8-15: four signed derivative pairs"
        ],
        "h2": descriptions,
        "logit_difference_bias": float(bias[0] - bias[1])
    }, f, indent=2)

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in tensors.values()))
print("Maximum absolute parameter:", max(float(np.max(np.abs(a))) for a in tensors.values()))
print("All schema, dtype, finiteness, and magnitude assertions passed.")
print("No inputs created; no network executed; no accuracy measured.")
