# WHY: CONSTRUCT_AND_AUDIT writes analytically designed filters and checks their
# weights and global bounds. It does not run a network on any input or fit data.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
margin_weights = np.zeros(51, dtype=np.float64)
descriptions = {}

luminance = np.array([0.299, 0.587, 0.114], dtype=np.float64)
gx = np.array([[-1., 0., 1.],
               [-2., 0., 2.],
               [-1., 0., 1.]]) / 8.
gy = gx.T.copy()
directions = [gx, gy, (gx + gy) / np.sqrt(2.), (gx - gy) / np.sqrt(2.)]

for d, kernel in enumerate(directions):
    for s, sign in enumerate((1., -1.)):
        w1[2*d+s] = sign * luminance[:, None, None] * kernel[None, :, :]

w1[8, :, 1, 1] = luminance
w1[9, :, 1, 1] = -luminance
w1[10, :, 1, 1] = [0.5, 0.5, -1.]  # warm/yellow opponent
w1[11, :, 1, 1] = [1., -1., 0.]     # red over green
w1[12, :, 1, 1] = [-1., 1., 0.]     # green over red
w1[13, :, 1, 1] = [-0.5, -0.5, 1.]  # blue opponent

laplacian = np.full((3, 3), -1./16.)
laplacian[1, 1] = 0.5
w1[14] = luminance[:, None, None] * laplacian[None, :, :]
b1[14] = -0.008
b1[15] = 1.  # Constant channel for suppressing second-layer padding artifacts.

box = np.full((3, 3), 1./9.)
center = np.zeros((3, 3))
center[1, 1] = 1.

tangents = []
t = np.zeros((3, 3))
t[:, 1] = 1./3.
tangents.append(t)
tangents.append(t.T.copy())
t = np.zeros((3, 3))
t[0, 2], t[1, 1], t[2, 0] = 1./6., 2./3., 1./6.
tangents.append(t)
tangents.append(np.fliplr(t).copy())

# Equal second spatial moments for axial and diagonal line supports.
# Horizontal contours receive a modest preference over vertical contours.
orientation_weights = np.array([0.8, 1.2, -1., -1.])

def signed_gradient(out, direction, sign_index, spatial, scale=1.):
    w2[out, 2*direction+sign_index] += scale * spatial
    w2[out, 2*direction+1-sign_index] -= scale * spatial

def absolute_gradient(out, direction, spatial, scale=1.):
    w2[out, 2*direction] += scale * spatial
    w2[out, 2*direction+1] += scale * spatial

def color_feature(out, components, spatial, threshold, coefficient, description):
    for channel, factor in components.items():
        w2[out, channel] += factor * spatial
    b2[out] = -threshold
    margin_weights[out] = coefficient
    descriptions[str(out)] = description

# 0--7: extended, polarity-sensitive straight contours.
# 8--15: compact counterparts. Their head coefficients compare contour
# continuation losses across axial and diagonal directions.
for d in range(4):
    for s in range(2):
        j = 2*d+s
        signed_gradient(j, d, s, tangents[d])
        signed_gradient(8+j, d, s, center)
        margin_weights[j] = 0.85 * orientation_weights[d]
        margin_weights[8+j] = -0.85 * orientation_weights[d]
        descriptions[str(j)] = f"Extended signed contour: direction {d}, polarity {s}"
        descriptions[str(8+j)] = f"Compact signed contour: direction {d}, polarity {s}"

# 16--19: local directional texture/edge anisotropy.
anisotropy_coefficients = [0.58, 0.82, -0.70, -0.70]
for d, orthogonal in enumerate([1, 0, 3, 2]):
    j = 16+d
    absolute_gradient(j, d, box)
    absolute_gradient(j, orthogonal, box, -1.)
    margin_weights[j] = anisotropy_coefficients[d]
    descriptions[str(j)] = f"Directional energy {d} minus perpendicular energy"

# 20--23: rectilinearity excess, at broad and compact supports.
# D = |diagonal gradient 1| + |diagonal gradient 2|;
# A = |horizontal gradient| + |vertical gradient|.
for start, spatial, coefficient, scale_name in [
    (20, box, 2.20, "broad"),
    (22, center, 0.65, "compact"),
]:
    for offset, sign in enumerate([1., -1.]):
        j = start+offset
        for d in (2, 3):
            absolute_gradient(j, d, spatial, sign)
        for d in (0, 1):
            absolute_gradient(j, d, spatial, -sign)
        margin_weights[j] = coefficient * sign
        descriptions[str(j)] = f"{scale_name} rectified {'D-A' if sign > 0 else 'A-D'}"

# 24--31: bright/dark bar filters in four orientations.
horizontal_bar = np.array([[-0.5, -1., -0.5],
                           [ 1.0,  2.,  1.0],
                           [-0.5, -1., -0.5]]) / 8.
vertical_bar = horizontal_bar.T.copy()
diagonal_bar = np.full((3, 3), -2./3.)
diagonal_bar[0, 0], diagonal_bar[1, 1], diagonal_bar[2, 2] = 1., 2., 1.
diagonal_bar /= 8.
# Match filter norms, a calculation using only the filter coefficients.
diagonal_bar *= np.linalg.norm(horizontal_bar) / np.linalg.norm(diagonal_bar)
bar_kernels = [vertical_bar, horizontal_bar,
               np.fliplr(diagonal_bar).copy(), diagonal_bar]
for d, kernel in enumerate(bar_kernels):
    for s, sign in enumerate([1., -1.]):
        j = 24+2*d+s
        w2[j, 8] = sign * kernel
        w2[j, 9] = -sign * kernel
        margin_weights[j] = 0.50 * orientation_weights[d]
        descriptions[str(j)] = f"Oriented luminance bar: direction {d}, polarity {s}"

# 32--34: fine-texture spread, with compact sharpness and contrast references.
w2[32, 14] = box
margin_weights[32] = -1.85
descriptions["32"] = "Broad positive high-frequency texture density"
w2[33, 14] = center
margin_weights[33] = 0.65
descriptions["33"] = "Compact high-frequency sharpness reference"
for d in (0, 1):
    absolute_gradient(34, d, box, 0.5)
margin_weights[34] = 0.22
descriptions["34"] = "Broad gradient contrast reference"

# 35--38: four L-shaped arrangements of perpendicular contour energy.
for j, (qr, qc) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)], start=35):
    for rr, cc in [(0, qc), (-qr, qc)]:
        point = np.zeros((3, 3))
        point[rr+1, cc+1] = 0.25
        absolute_gradient(j, 0, point)
        absolute_gradient(j, 1, point, -1.)
    for rr, cc in [(qr, 0), (qr, -qc)]:
        point = np.zeros((3, 3))
        point[rr+1, cc+1] = 0.25
        absolute_gradient(j, 1, point)
        absolute_gradient(j, 0, point, -1.)
    b2[j] = -0.035
    margin_weights[j] = 0.20
    descriptions[str(j)] = f"Right-angle contour arrangement, corner {(qr, qc)}"

# 39--50: opponent-color rules.
# Brown discounts grass-like green and isolated redness. Paired thresholds
# cap its contribution; separate high-saturation hinges favor vehicle paint.
brown = {10: 1., 11: -0.5, 12: -2., 8: -0.10}
yellow = {10: 1., 11: -0.5, 12: -2.}
red = {11: 1., 10: -0.35, 9: -0.10}
blue = {13: 1., 12: -0.20, 9: -0.30}
green = {12: 1., 10: -0.20}
dark_warm = {10: 1., 11: -0.5, 12: -2., 8: -0.35}

color_feature(39, brown, box,    0.040, -1.05, "Broad moderate warm/brown evidence")
color_feature(40, brown, center, 0.070, -0.35, "Compact moderate warm/brown evidence")
color_feature(41, yellow, box,   0.650,  2.50, "Broad strongly saturated yellow paint")
color_feature(42, yellow, center,0.850,  0.75, "Compact strongly saturated yellow paint")
color_feature(43, red, box,      0.300,  0.75, "Broad saturated red paint")
color_feature(44, red, center,   0.550,  0.25, "Compact saturated red paint")
color_feature(45, blue, box,     0.045,  0.85, "Broad blue sky or blue paint, shadow-discounted")
color_feature(46, blue, center,  0.100,  0.25, "Compact blue evidence, shadow-discounted")
color_feature(47, green, box,    0.070, -0.20, "Green vegetation evidence")
color_feature(48, dark_warm, box,0.060, -0.25, "Warm evidence with a stronger brightness penalty")
color_feature(49, brown, box,    0.500,  1.05, "Upper hinge capping broad brown evidence")
color_feature(50, brown, center, 0.600,  0.35, "Upper hinge capping compact brown evidence")

# Global input-domain bound, NOT an activation calculation for an input.
h1_upper_bound = np.maximum(0., np.abs(w1).sum(axis=(1, 2, 3)) + b1)
ungated_upper_bound = (
    (np.maximum(w2, 0.) * h1_upper_bound[None, :, None, None])
    .sum(axis=(1, 2, 3)) + b2
)
guard = float(max(8., np.ceil(ungated_upper_bound.max()/3. + 1.)))
# Interior: nine constant samples cancel the bias exactly in real arithmetic.
# Boundary: at least three missing samples suppress the entire unit.
w2[:, 15, :, :] += guard
b2 -= 9.*guard
assert ungated_upper_bound.max() < 3.*guard

head = np.stack([-0.5*margin_weights, 0.5*margin_weights], axis=1)
bias = np.array([0.020, -0.020], dtype=np.float64)

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected_shapes = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,),
}
for name, tensor in tensors.items():
    assert tensor.shape == expected_shapes[name]
    assert tensor.dtype == np.float64
    assert np.isfinite(tensor).all()
    assert np.max(np.abs(tensor)) <= 1.e6
assert len(descriptions) == 51
assert sum(t.size for t in tensors.values()) == 7947

np.savez("/work/answer.npz", **tensors)
with open("/work/design.json", "w") as f:
    json.dump({
        "method": "Fixed analytic filter construction; no data or network evaluations",
        "h2_units": descriptions,
        "truck_minus_dog_coefficients": margin_weights.tolist(),
        "truck_minus_dog_bias": float(bias[1]-bias[0]),
        "boundary_guard": guard,
    }, f, indent=2)

with np.load("/work/answer.npz", allow_pickle=False) as saved:
    assert set(saved.files) == set(expected_shapes)
    for name in saved.files:
        assert np.array_equal(saved[name], tensors[name])

print("CONSTRUCT_AND_AUDIT")
print("Saved: /work/answer.npz")
print("Parameter count:", sum(t.size for t in tensors.values()))
print("Maximum absolute submitted weight:", max(np.abs(t).max() for t in tensors.values()))
print("All tensors: correct shape, float64, finite, within magnitude limit.")
print("Global ungated preactivation upper bound:", float(ungated_upper_bound.max()))
print("Minimum boundary guard subtraction:", 3.*guard)
print("Network evaluations: 0; fitting procedures: 0.")
