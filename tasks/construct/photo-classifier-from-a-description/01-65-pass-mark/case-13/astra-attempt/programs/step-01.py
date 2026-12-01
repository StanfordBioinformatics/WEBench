# WHY: Construct the weights from fixed color, texture, and shape-filter mechanisms,
# without images, network execution, or behavioral fitting.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
score_head = np.zeros(51, dtype=np.float64)
score_bias = -0.32

Y = np.array([0.299, 0.587, 0.114], dtype=np.float64)
G = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.
U = np.ones((3, 3), dtype=np.float64) / 9.
I = np.zeros((3, 3), dtype=np.float64)
I[1, 1] = 1.

first_names = [
    "constant spatial reference",
    "smoothed red intensity",
    "smoothed green intensity",
    "smoothed blue intensity",
    "rectified green-versus-red/blue opponency",
    "rectified blue-versus-red/green opponency",
    "bright luminance excursions",
    "dark luminance excursions",
    "positive horizontal luminance derivative",
    "negative horizontal luminance derivative",
    "positive vertical luminance derivative",
    "negative vertical luminance derivative",
    "positive fine luminance Laplacian",
    "negative fine luminance Laplacian",
    "dark vertical ridges",
    "dark horizontal ridges",
]

# The factor 1/2 converts linear contrasts from encoded x to pixel/255 units.
def first_filter(c, spatial, rgb, offset=0.0):
    w1[c] = 0.5 * np.asarray(rgb)[:, None, None] * spatial[None, :, :]
    b1[c] = offset

b1[0] = 1.
for c in range(3):
    rgb = np.zeros(3)
    rgb[c] = 1.
    first_filter(1+c, G, rgb, 0.5)

first_filter(4, G, [-0.65, 1., -0.35], -0.015)
first_filter(5, G, [-0.5, -0.5, 1.], -0.020)
first_filter(6, I, Y, 0.5 - 0.65)
first_filter(7, I, -Y, 0.30 - 0.5)

dx = np.outer([1., 2., 1.], [-1., 0., 1.]) / 8.
dy = dx.T
first_filter(8, dx, Y)
first_filter(9, -dx, Y)
first_filter(10, dy, Y)
first_filter(11, -dy, Y)

lap = -np.ones((3, 3), dtype=np.float64) / 8.
lap[1, 1] = 1.
first_filter(12, lap, Y, -0.008)
first_filter(13, -lap, Y, -0.008)

vertical_ridge = np.outer([0.25, 0.5, 0.25], [0.5, -1., 0.5])
first_filter(14, vertical_ridge, Y, -0.006)
first_filter(15, vertical_ridge.T, Y, -0.006)

# Positive score denotes horse; negative score denotes dog.
# A paired threshold construction yields a bounded evidence term after max pooling.
second_blocks = []
next_c = 0
MASK = 16.

def empty_kernel():
    return np.zeros((16, 3, 3), dtype=np.float64)

def add_luminance(k, spatial, scale=1.):
    for c, a in enumerate(Y):
        k[1+c] += scale * a * spatial

def add_rgb(k, coefficients, spatial=U):
    for c, a in enumerate(coefficients):
        k[1+c] += a * spatial

def add_texture(k, lap_scale=0., grad_scale=0.):
    for c in (12, 13):
        k[c] += lap_scale * U
    for c in (8, 9, 10, 11):
        k[c] += grad_scale * U

def saturating_block(name, kernel, low, high, gain, side=None):
    global next_c
    assert high > low and next_c + 2 <= 51
    a, b = next_c, next_c + 1
    k = kernel.copy()
    gate_bias = 0.
    pooling_compensation = 1.
    if side is not None:
        neighbor = {
            "top": (0, 1), "bottom": (2, 1),
            "left": (1, 0), "right": (1, 2)
        }[side]
        k[0, 1, 1] += MASK
        k[0, neighbor[0], neighbor[1]] -= MASK
        gate_bias = -MASK
        # Exactly one row or column can remain active before the second pool.
        pooling_compensation = 2.
    w2[a] = k
    w2[b] = k
    b2[a] = gate_bias - low
    b2[b] = gate_bias - high
    v = pooling_compensation * gain / (high - low)
    score_head[a] = v
    score_head[b] = -v
    second_blocks.append({
        "channels": [a, b], "name": name, "side": side,
        "thresholds": [low, high], "score_gain": gain
    })
    next_c += 2

# 0--7: broad color support and warm-coat hue distinctions.
k = empty_kernel(); k[4] = U
saturating_block("broad green support", k, .015, .145, .62)

k = empty_kernel(); k[5] = U
saturating_block("broad blue support", k, .020, .180, .80)

k = empty_kernel()
add_rgb(k, [-.75, 1.75, -1.])
k[4] -= 3.2 * U
saturating_block("golden-yellow nongreen coloration", k, .020, .140, -.25)

k = empty_kernel()
add_rgb(k, [1., -1.7, .7])
k[5] -= 1.25 * U
k[4] -= .4 * U
saturating_block("chestnut-red coloration", k, .025, .160, .16)

# 8--11: linear corner background measurements.
# The constant feature and zero padding isolate one h2 pre-pool position.
# Its subsequent average pooling introduces a known factor of 1/4.
corner_offset = 1.25
corner_gain = 2.4
cool = np.array([-1., .70, .30])
for vertical, horizontal in [
    ("top", "left"), ("top", "right"),
    ("bottom", "left"), ("bottom", "right")
]:
    c = next_c
    rows = [1, 2] if vertical == "top" else [0, 1]
    cols = [1, 2] if horizontal == "left" else [0, 1]
    inward = np.zeros((3, 3), dtype=np.float64)
    inward[np.ix_(rows, cols)] = .25

    # Weak upper-versus-lower luminance context accompanies cool/warm color.
    coefficients = cool + (.15 if vertical == "top" else -.15) * Y
    add_rgb(w2[c], coefficients, inward)

    missing_row = 0 if vertical == "top" else 2
    missing_col = 0 if horizontal == "left" else 2
    w2[c, 0, 1, 1] += 2. * MASK
    w2[c, 0, missing_row, 1] -= MASK
    w2[c, 0, 1, missing_col] -= MASK
    b2[c] = corner_offset - 2. * MASK
    score_head[c] = corner_gain
    second_blocks.append({
        "channels": [c],
        "name": f"{vertical}-{horizontal} cool background and vertical illumination",
        "score_coefficient": corner_gain
    })
    next_c += 1
score_bias -= corner_gain * corner_offset

# 12--21: border-supported color evidence.
for name, feature, side, low, high, gain in [
    ("lower-border greenery", 4, "bottom", .010, .130, .24),
    ("upper-border blue",     5, "top",    .015, .160, .28),
    ("left-border greenery", 4, "left",   .010, .130, .075),
    ("right-border greenery",4, "right",  .010, .130, .075),
    ("upper-border greenery",4, "top",    .010, .150, -.07),
]:
    k = empty_kernel()
    k[feature] = U
    # Average only valid inward rows/columns at the selected border.
    if side == "top":
        k[feature, 0, :] = 0.
    elif side == "bottom":
        k[feature, 2, :] = 0.
    elif side == "left":
        k[feature, :, 0] = 0.
    else:
        k[feature, :, 2] = 0.
    k[feature] *= 1.5
    saturating_block(name, k, low, high, gain, side=side)

# 22--25: relatively smooth outdoor-color patches.
k = empty_kernel(); k[4] = U
add_texture(k, lap_scale=-.75, grad_scale=-.20)
saturating_block("smooth green field", k, .005, .105, .18)

k = empty_kernel(); k[5] = U
add_texture(k, lap_scale=-.55, grad_scale=-.15)
saturating_block("smooth blue field", k, .005, .125, .14)

# 26--27: fine detail not explained by coarse edges or outdoor colors.
k = empty_kernel()
add_texture(k, lap_scale=1., grad_scale=-.55)
k[4] -= .55 * U
k[5] -= .55 * U
saturating_block("nongreen/nonblue fine texture", k, .008, .080, -.50)

# Compact spots, muzzle-like contrast, and an upright eye/nose arrangement.
blob = np.ones((3, 3), dtype=np.float64) / 8.
blob[1, 1] = -1.

k = empty_kernel()
k[6] = blob
k[7] = -blob
k[4] -= .15 * U
k[5] -= .10 * U
saturating_block("dark compact spot with bright surround", k, .008, .090, -.30)

face = np.array([
    [-.25, .50, -.25],
    [ .25, .00,  .25],
    [ .00,-.50,  .00]
], dtype=np.float64)
k = empty_kernel()
add_luminance(k, face)
k[4] -= .20 * U
k[5] -= .10 * U
saturating_block("upright paired-eye and lower-nose contrast", k, .025, .170, -.16)

k = empty_kernel()
add_luminance(k, blob)
k[4] -= .10 * U
k[5] -= .10 * U
saturating_block("coarser dark compact spot", k, .012, .115, -.23)

k = empty_kernel()
add_luminance(k, -blob)
k[4] -= .15 * U
k[5] -= .15 * U
saturating_block("coarser bright compact spot", k, .015, .120, -.11)

# 36--43: elongated structures and coarse edge orientation.
horizontal_bar = np.outer([.5, -1., .5], [1/3, 1/3, 1/3])
k = empty_kernel(); add_luminance(k, horizontal_bar)
saturating_block("dark horizontally elongated structure", k, .020, .135, .23)

k = empty_kernel(); add_luminance(k, horizontal_bar.T)
saturating_block("dark vertically elongated structure", k, .020, .135, .05)

k = empty_kernel()
k[10] = U; k[11] = U
add_texture(k, lap_scale=-.25)
saturating_block("coarse horizontal-edge density", k, .012, .105, .13)

k = empty_kernel()
k[8] = U; k[9] = U
add_texture(k, lap_scale=-.25)
saturating_block("coarse vertical-edge density", k, .012, .105, -.10)

# 44--49: weak geometry and smooth-coat cues.
k = empty_kernel()
for row in (1, 2):
    for col in (0, 2):
        k[14, row, col] += .25
        k[15, row, col] -= .125
k[7, 0, :] += .2 / 3.
k[7, 2, 1] -= .2
saturating_block("vertical ridges beneath a dark upper region", k, .015, .095, .10)

k = empty_kernel()
k[5, 0, :] = 1/3
k[5, 2, :] = -1/3
k[4, 0, :] = -1/3
k[4, 2, :] = 1/3
saturating_block("blue-above-green ordering", k, .025, .170, .12)

k = empty_kernel()
add_rgb(k, [1., -.4, -.6])
k[4] -= .9 * U
k[5] -= .8 * U
add_texture(k, lap_scale=-2., grad_scale=-.5)
saturating_block("smooth warm-colored patch", k, .030, .150, .08)

assert next_c == 50
second_blocks.append({"channels": [50], "name": "unused zero unit"})

head = np.column_stack((-0.5 * score_head, 0.5 * score_head))
bias = np.array([-0.5 * score_bias, 0.5 * score_bias], dtype=np.float64)

arrays = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16,3,3,3), "b1": (16,),
    "w2": (51,16,3,3), "b2": (51,),
    "head": (51,2), "bias": (2,)
}
for name, a in arrays.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6

np.savez("/work/answer.npz", **arrays)
with open("/work/design.json", "w") as f:
    json.dump({
        "method": "Fixed analytic filter design; no examples, execution, or fitting.",
        "first_layer": dict(enumerate(first_names)),
        "second_layer": second_blocks,
        "score": "Positive horse; negative dog; logits are [-score/2, score/2].",
        "baseline_before_corner_offset": -0.32,
        "score_bias": float(score_bias),
    }, f, indent=2)

print("Saved /work/answer.npz")
print("Total entries:", sum(a.size for a in arrays.values()))
print("Second-layer blocks:")
for block in second_blocks:
    print(block["channels"], block["name"])
print("Weight-only checks:")
for name, a in arrays.items():
    print(name, a.shape, str(a.dtype), "max_abs =", float(np.max(np.abs(a))))
print("No images or network outputs were computed.")
