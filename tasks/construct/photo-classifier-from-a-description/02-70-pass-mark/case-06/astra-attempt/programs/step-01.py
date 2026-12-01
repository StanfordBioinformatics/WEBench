# WHY: Construct fixed, hand-designed CNN weights without generating images,
# running a network, or fitting to examples. Check only tensor properties
# and input-domain bounds derived from the weights.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51, 2), dtype=np.float64)
bias = np.zeros(2, dtype=np.float64)

center = np.zeros((3, 3), dtype=np.float64)
center[1, 1] = 1.0
a = np.array([0.25, 0.50, 0.25], dtype=np.float64)
gauss = np.outer(a, a)
box = np.ones((3, 3), dtype=np.float64) / 9.0
cross = np.array([[0, .125, 0],
                  [.125, .5, .125],
                  [0, .125, 0]], dtype=np.float64)
row = np.zeros((3, 3), dtype=np.float64)
row[1, :] = a
col = row.T.copy()
lum = np.array([.299, .587, .114], dtype=np.float64)

def first_affine_p(channel, rgb, kernel, offset=0.0):
    """Encode an affine filter expressed in physical RGB p=(x+1)/2.
    Zero padding of x corresponds to midgray outside the image.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    w1[channel] = .5 * rgb[:, None, None] * kernel[None, :, :]
    b1[channel] = offset + .5 * rgb.sum() * kernel.sum()

# First-layer RGB and a spatially constant reference.
for c in range(3):
    e = np.zeros(3, dtype=np.float64)
    e[c] = 1.0
    first_affine_p(c, e, center)
b1[3] = 1.0

# Rectified color-opponent evidence. Pointwise filters retain small fur patches.
first_affine_p(4, [1., -1.35, .35], center, -.012)     # orange/brown
first_affine_p(5, [-.6, 1., -.4], center, -.020)       # green/olive
first_affine_p(6, [-.5, -.5, 1.], center, -.025)       # blue excess
first_affine_p(7, [.5, .5, -1.], center, -.035)        # yellow excess

# Signed, row-smoothed and column-smoothed luminance derivatives.
kx = np.outer(a, [-1., 0., 1.])
ky = kx.T.copy()
first_affine_p(8, lum, kx)
first_affine_p(9, lum, -kx)
first_affine_p(10, lum, ky)
first_affine_p(11, lum, -ky)

# Positive curvature: thin dark vertical and horizontal lines.
kv = np.outer(a, [.5, -1., .5])
kh = kv.T.copy()
first_affine_p(12, lum, kv)
first_affine_p(13, lum, kh)

# Smoothed shadow and highlight evidence.
first_affine_p(14, -lum, gauss, .35)
first_affine_p(15, lum, gauss, -.66)

first_names = [
    "red in [0,1]", "green in [0,1]", "blue in [0,1]",
    "constant one",
    "positive orange/brown opponency",
    "positive green/olive opponency",
    "positive blue opponency",
    "positive yellow opponency",
    "positive horizontal luminance derivative",
    "negative horizontal luminance derivative, rectified",
    "positive vertical luminance derivative",
    "negative vertical luminance derivative, rectified",
    "thin dark vertical lines",
    "thin dark horizontal lines",
    "smoothed shadows",
    "smoothed highlights",
]

def feature():
    return np.zeros((16, 3, 3), dtype=np.float64)

def add_rgb(f, rgb, kernel):
    f[:3] += np.asarray(rgb)[:, None, None] * kernel[None, :, :]

def add_luma(f, kernel, scale=1.0):
    add_rgb(f, scale * lum, kernel)

def add_texture(f, kernel, scale):
    for c in (8, 9, 10, 11):
        f[c] += scale * kernel

# Interval upper bounds for h1, derived only from the input domain [-1,1].
h1_upper = np.maximum(0.0, b1 + np.abs(w1).sum(axis=(1, 2, 3)))
assert np.all(np.isfinite(h1_upper))
assert h1_upper[3] == 1.0

features = []
gate_bounds = []
M = 8.0

def register(name, f, offset, cap, coefficient, gate=None):
    """
    Two channels have identical kernels and biases offset by cap.
    Their max-pooled outputs differ by a number in [0, cap].
    Border-only channels occupy half of each 2x2 pooling block,
    so their difference lies in [0, cap/2].
    """
    index = len(features)
    assert index < 25
    f = f.copy()

    # Upper bound before adding the constant-channel spatial gate.
    upper = float(offset +
                  (np.maximum(f, 0.0) *
                   h1_upper[:, None, None]).sum())
    dilution_correction = 1.0

    if gate in ("top", "bottom", "left", "right"):
        assert upper < M
        neighbor = {
            "top": (0, 1), "bottom": (2, 1),
            "left": (1, 0), "right": (1, 2),
        }[gate]
        # Only the chosen border has a missing constant neighbor.
        f[3, neighbor[0], neighbor[1]] -= M
        dilution_correction = 2.0
        gate_bounds.append((name, upper, M))
    elif gate == "interior":
        assert upper < M
        for r, c in ((0, 1), (2, 1), (1, 0), (1, 2)):
            f[3, r, c] += M
        offset -= 4.0 * M
        gate_bounds.append((name, upper, M))
    elif gate is not None:
        raise ValueError(gate)

    j = 2 * index
    w2[j] = f
    w2[j + 1] = f
    b2[j] = offset
    b2[j + 1] = offset - cap

    alpha = coefficient * dilution_correction / cap
    head[j] = [alpha / 2.0, -alpha / 2.0]
    head[j + 1] = [-alpha / 2.0, alpha / 2.0]

    features.append({
        "channels": [j, j + 1], "name": name, "cap": cap,
        "signed_deer_evidence_weight": coefficient,
        "gate": gate, "pool_dilution_correction": dilution_correction,
    })

# 0--3: warm fur, several supports and selectivities.
f = feature()
f[4] = center
f[5] = -.15 * center
f[6] = -.30 * center
register("compact warm patch", f, 0., .140, .40)

f = feature()
f[4] = gauss
f[5] = -.25 * gauss
f[6] = -.45 * gauss
register("broad warm patch", f, -.003, .105, .70)

f = feature()
f[4] = cross
f[5] = -.30 * cross
f[6] = -.45 * cross
add_texture(f, cross, -.13)
register("smooth warm patch", f, -.004, .095, .55)

f = feature()
f[4] = cross
f[5] = -.40 * cross
f[6] = -.60 * cross
f[7] = -.20 * cross
register("selective orange fur", f, -.003, .090, .35)

# 4--7: green and olive surfaces, with smoothness distinguishing
# broad skin/leaf regions from finely textured grass.
f = feature()
f[5] = center
f[4] = -.15 * center
f[6] = -.35 * center
register("compact green patch", f, -.006, .150, -.10)

f = feature()
f[5] = box
f[4] = -.20 * box
f[6] = -.35 * box
register("broad green patch", f, -.006, .130, -.19)

f = feature()
f[5] = gauss
f[4] = -.25 * gauss
f[6] = -.35 * gauss
add_texture(f, gauss, -.14)
register("smooth green patch", f, -.006, .120, -.40)

f = feature()
f[7] = .65 * gauss
f[5] = .55 * gauss
f[4] = -1.05 * gauss
f[6] = -.20 * gauss
add_texture(f, gauss, -.12)
register("smooth olive patch", f, -.045, .120, -.15)

# 8--10: bright blue/pale background, especially along the top border.
sky_rgb = np.array([-.5, -.5, 1.]) + .35 * lum
f = feature()
add_rgb(f, sky_rgb, gauss)
register("broad bright sky", f, -.240, .230, .24)

f = feature()
add_rgb(f, sky_rgb, row)
register("top-border bright sky", f, -.240, .230, .47, "top")

f = feature()
f[15] = row
f[4] = -.35 * row
f[5] = -.50 * row
f[7] = -.45 * row
register("top-border pale highlights", f, -.012, .180, .26, "top")

# 11--12: broad shadows and dark upper background.
f = feature()
f[14] = box
register("broad shadow", f, -.025, .200, -.09)

f = feature()
f[14] = row
register("top-border shadow", f, -.025, .200, -.11, "top")

# 13--16: discount warm coloration extending into the image boundary.
# This makes an isolated warm subject preferable to warm ground everywhere.
for edge, kernel, coefficient in [
    ("top", row, -.18),
    ("bottom", row, -.16),
    ("left", col, -.14),
    ("right", col, -.14),
]:
    f = feature()
    f[4] = kernel
    f[5] = -.25 * kernel
    f[6] = -.40 * kernel
    register(edge + "-border warm context", f, -.008, .105,
             coefficient, edge)

# 17--18: orientation-coherent fine dark lines.
f = feature()
f[12] = col
f[13] = -.70 * col
f[10] = -.22 * col
f[11] = -.22 * col
register("fine vertical dark structure", f, -.006, .090, .19, "interior")

f = feature()
f[13] = row
f[12] = -.70 * row
f[8] = -.22 * row
f[9] = -.22 * row
register("fine horizontal dark structure", f, -.006, .090, -.19, "interior")

# 19--20: wider dark bars, with orthogonal-gradient suppression.
f = feature()
add_luma(f, kv)
f[10] -= .15 * col
f[11] -= .15 * col
register("coarse vertical dark structure", f, -.015, .130, .13, "interior")

f = feature()
add_luma(f, kh)
f[8] -= .15 * row
f[9] -= .15 * row
register("coarse horizontal dark structure", f, -.015, .130, -.13, "interior")

# 21: a dark center with a lighter surrounding ring; suppress fine lines.
ring = np.array([[.05, .20, .05],
                 [.20, -1., .20],
                 [.05, .20, .05]], dtype=np.float64)
f = feature()
add_luma(f, ring)
f[12] -= .18 * gauss
f[13] -= .18 * gauss
register("coarse dark round spot", f, -.025, .130, -.18, "interior")

# 22--23: compact warm horizontal body and vertical neck-like structures.
body = np.outer([-.45, 1., -.45], a)
neck = body.T.copy()
toprow = np.zeros((3, 3), dtype=np.float64)
toprow[0] = a
bottomrow = np.zeros((3, 3), dtype=np.float64)
bottomrow[2] = a
leftcol = toprow.T.copy()
rightcol = bottomrow.T.copy()

f = feature()
f[4] = body
f[5] = .22 * bottomrow - .15 * row
f[6] = -.20 * row
register("warm horizontal body with green below", f, -.008, .075,
         .15, "interior")

f = feature()
f[4] = neck
f[5] = .12 * (leftcol + rightcol) - .20 * col
f[6] = -.20 * col
register("warm vertical neck with green flanks", f, -.008, .075,
         .15, "interior")

# 24: dense fine-scale texture, a weak contextual cue.
f = feature()
add_texture(f, box, .50)
register("dense fine texture", f, -.055, .110, .09)

assert len(features) == 25

# Channel 50 is a constant reference implementing a fixed decision offset.
b2[50] = 1.0
head[50] = [-.225, .225]

arrays = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected_shapes = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,),
}
for name, arr in arrays.items():
    assert arr.shape == expected_shapes[name]
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr))
    assert np.max(np.abs(arr)) <= 1e6

np.savez("/work/answer.npz", **arrays)

manifest = {
    "method": "Fixed analytic design; no image generation, inference, or fitting.",
    "first_layer": dict(enumerate(first_names)),
    "second_layer_pairs": features,
    "second_layer_channel_50": "constant one, contributing -0.45 to deer-minus-frog",
    "logits": "antisymmetric: output 0 deer, output 1 frog",
    "domain_gate_upper_bounds": gate_bounds,
}
with open("/work/design.json", "w") as fp:
    json.dump(manifest, fp, indent=2)

# Re-open only as weights, not as a network.
with np.load("/work/answer.npz", allow_pickle=False) as saved:
    assert set(saved.files) == set(expected_shapes)
    count = sum(saved[n].size for n in saved.files)
    max_abs = max(float(np.max(np.abs(saved[n]))) for n in saved.files)
    for n in saved.files:
        assert saved[n].shape == expected_shapes[n]
        assert saved[n].dtype == np.float64
        assert np.isfinite(saved[n]).all()
print("Saved /work/answer.npz")
print("Parameters:", count)
print("Maximum absolute parameter:", max_abs)
print("h1 domain upper bounds:", np.round(h1_upper, 6).tolist())
print("Largest pre-gate upper bound:", max(x[1] for x in gate_bounds))
print("Gate suppression magnitude:", M)
print("Bounded evidence pairs:", len(features))
print("No network inference or accuracy measurement performed.")
