# WHY: Construct every weight directly from stated geometric and color-filter
# designs. This code creates no images and computes no network activations.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)

luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)
blur = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.0
lum_kernel = luma[:, None, None] * blur[None, :, :] / 2.0

# h1 0: luminance in [0,1]; 1: bright excess; 2: dark excess.
w1[0] = lum_kernel
b1[0] = 0.5
w1[1] = lum_kernel
b1[1] = 0.5 - 0.62
w1[2] = -lum_kernel
b1[2] = 0.38 - 0.5
# h1 3: constant, for suppressing padding-dependent detections in h2.
b1[3] = 1.0

kx = np.array([[-1., 0., 1.],
               [-2., 0., 2.],
               [-1., 0., 1.]]) / 4.0
ky = kx.T
kd = np.array([[-2., -1., 0.],
               [-1., 0., 1.],
               [0., 1., 2.]]) / (3.0 * np.sqrt(2.0))
ka = np.fliplr(kd)
edge_kernels = [kx, ky, kd, ka]

# h1 4:12: both polarities of four directional luminance derivatives.
for axis, kernel in enumerate(edge_kernels):
    for polarity, sign in enumerate((1.0, -1.0)):
        ch = 4 + 2 * axis + polarity
        w1[ch] = sign * luma[:, None, None] * kernel[None, :, :] / 2.0
        b1[ch] = -0.020

# h1 12:16: positive/negative R-G and B-G chromatic differences.
for ch, positive_channel, negative_channel in [
    (12, 0, 1), (13, 1, 0), (14, 2, 1), (15, 1, 2)
]:
    w1[ch, positive_channel] = blur / 2.0
    w1[ch, negative_channel] = -blur / 2.0

U = np.ones((3, 3), dtype=np.float64) / 9.0
H = np.zeros((3, 3), dtype=np.float64)
H[1] = [0.25, 0.5, 0.25]
V = H.T.copy()
rr, cc = np.mgrid[-1:2, -1:2]

def oriented_pool(nx, ny):
    normal = nx * cc + ny * rr
    tangent = -ny * cc + nx * rr
    p = np.exp(-0.5 * ((normal / 0.65)**2 + (tangent / 1.50)**2))
    return p / p.sum()

q = 1.0 / np.sqrt(2.0)
pools = [
    oriented_pool(1., 0.),
    oriented_pool(0., 1.),
    oriented_pool(q, q),
    oriented_pool(-q, q)
]
perpendicular = [1, 0, 3, 2]
orientation_vote = [1.0, -0.65, -0.175, -0.175]
names = []
votes = []

def new_feature(name, vote, threshold=0.0, border_penalty=1.2):
    i = len(names)
    assert i < 51
    names.append(name)
    votes.append(float(vote))
    # This term cancels in the interior and inhibits the outer h2 boundary.
    w2[i, 3] += border_penalty * U
    b2[i] = -float(threshold) - border_penalty
    return i

def add_abs(i, axis, p, coefficient=1.0):
    w2[i, 4 + 2*axis] += coefficient * p
    w2[i, 5 + 2*axis] += coefficient * p

def add_signed(i, axis, sign, p, coefficient=1.0, opposite=1.0):
    pos = 4 + 2*axis + (0 if sign > 0 else 1)
    neg = 4 + 2*axis + (1 if sign > 0 else 0)
    w2[i, pos] += coefficient * p
    w2[i, neg] -= coefficient * opposite * p

def add_chroma(i, p, coefficient):
    for ch in (12, 13, 14, 15):
        w2[i, ch] += coefficient * p

def add_axis_energy(i, p, coefficient):
    add_abs(i, 0, p, coefficient)
    add_abs(i, 1, p, coefficient)

def add_rg(i, p, coefficient):
    w2[i, 12] += coefficient * p
    w2[i, 13] -= coefficient * p

def add_bg(i, p, coefficient):
    w2[i, 14] += coefficient * p
    w2[i, 15] -= coefficient * p

def point(row, col):
    a = np.zeros((3, 3), dtype=np.float64)
    a[row + 1, col + 1] = 1.0
    return a

# h2 0:8: polarity-coherent, elongated edges, with transverse-edge inhibition.
for axis in range(4):
    for sign in (1, -1):
        i = new_feature(
            f"coherent_edge_axis{axis}_sign{sign}",
            3.0 * orientation_vote[axis] / 2.0, 0.012
        )
        add_signed(i, axis, sign, pools[axis], opposite=0.95)
        add_abs(i, perpendicular[axis], pools[axis], -0.50)

# h2 8:12: orientation-dominant edge energy, independent of polarity.
for axis in range(4):
    i = new_feature(f"orientation_dominance_axis{axis}",
                    orientation_vote[axis], 0.012)
    add_abs(i, axis, U)
    add_abs(i, perpendicular[axis], U, -0.80)

# h2 12:20: sharp corners. Ended edge arms are favored over straight extensions.
for sy in (-1, 1):
    for sx in (-1, 1):
        for t in (1, -1):
            i = new_feature(f"sharp_corner_sy{sy}_sx{sx}_polarity{t}",
                            0.22, 0.028)
            px = 0.36 * point(sy, 0) + 0.14 * point(0, 0)
            py = 0.36 * point(0, sx) + 0.14 * point(0, 0)
            add_signed(i, 0, t*sx, px, opposite=0.85)
            add_signed(i, 1, t*sy, py, opposite=0.85)
            add_abs(i, 0, point(-sy, 0), -0.38)
            add_abs(i, 1, point(0, -sx), -0.38)

# h2 20:28: rounded/slanted transitions joining two differently oriented arms.
for sy in (-1, 1):
    for sx in (-1, 1):
        for t in (1, -1):
            i = new_feature(f"rounded_corner_sy{sy}_sx{sx}_polarity{t}",
                            -0.22, 0.028)
            add_signed(i, 0, t*sx, point(sy, -sx), 0.30, 0.85)
            add_signed(i, 1, t*sy, point(-sy, sx), 0.30, 0.85)
            diagonal_axis = 2 if sx == sy else 3
            add_signed(i, diagonal_axis, t*sy, point(0, 0), 0.40, 0.85)
            add_abs(i, 0, point(-sy, 0), -0.25)
            add_abs(i, 1, point(0, -sx), -0.25)

# h2 28:32: broad versus thin-horizontal, nearly achromatic bright/dark panels.
for name, channel, p, vote, chroma_penalty in [
    ("bright_square_panel",     1, U,  0.95, 0.35),
    ("bright_horizontal_panel", 1, H, -0.70, 0.35),
    ("dark_square_panel",       2, U,  0.55, 0.20),
    ("dark_horizontal_panel",   2, H, -0.65, 0.20)
]:
    i = new_feature(name, vote, 0.008)
    w2[i, channel] += p
    add_chroma(i, p, -chroma_penalty)
    add_axis_energy(i, p, -0.30)

# h2 32:36: dark window bands and bright body bands in both axis directions.
band_h = H.copy()
band_h[0] -= 0.5 * H[1]
band_h[2] -= 0.5 * H[1]
band_v = band_h.T.copy()
for name, channel, kernel, vote in [
    ("dark_horizontal_band", 2, band_h, -0.45),
    ("dark_vertical_band",   2, band_v,  0.45),
    ("light_horizontal_band",1, band_h, -0.20),
    ("light_vertical_band",  1, band_v,  0.20)
]:
    i = new_feature(name, vote, 0.012)
    w2[i, channel] += kernel
    add_chroma(i, U, -0.04)

# h2 36:40: smooth paint/scene hue cues, with deliberately modest head votes.
i = new_feature("red_surface", -0.15, 0.025)
add_rg(i, H, 1.0)
add_bg(i, H, -0.20)
add_axis_energy(i, H, -0.12)

i = new_feature("blue_paint_not_cyan", -0.25, 0.025)
add_bg(i, H, 1.0)
add_rg(i, H, 0.55)
add_axis_energy(i, H, -0.12)

i = new_feature("industrial_yellow", 0.15, 0.025)
add_bg(i, U, -1.0)
add_rg(i, U, 0.20)
w2[i, 12] -= 0.60 * U
w2[i, 13] -= 0.60 * U
add_axis_energy(i, U, -0.12)

i = new_feature("green_surface", -0.06, 0.040)
add_rg(i, U, -1.0)
add_bg(i, U, -1.0)
add_axis_energy(i, U, -0.10)

# h2 40:43: full bright neutral patches and the two white-panel vertical flanks.
i = new_feature("bright_neutral_area", 0.40, 0.65)
w2[i, 0] += U
add_chroma(i, U, -0.45)
add_axis_energy(i, U, -0.35)

for sign in (1, -1):
    i = new_feature(f"white_vertical_flank_sign{sign}", 0.30, 0.035)
    add_signed(i, 0, sign, pools[0], 0.75, 0.95)
    add_abs(i, 1, pools[0], -0.30)
    interior = np.zeros((3, 3), dtype=np.float64)
    interior[:, 2 if sign > 0 else 0] = 1.0 / 3.0
    w2[i, 1] += 0.40 * interior
    add_chroma(i, interior, -0.25)

# h2 43:47: smooth sky color and weak achromatic texture/texture-aspect cues.
i = new_feature("smooth_sky_color", 0.22, 0.070, border_penalty=0.7)
w2[i, 13] += 0.65 * U
w2[i, 14] += 0.35 * U
w2[i, 12] -= 0.90 * U
w2[i, 15] -= 0.90 * U
w2[i, 0] += 0.10 * U
add_axis_energy(i, U, -0.08)

i = new_feature("neutral_detail", 0.14, 0.018)
add_axis_energy(i, U, 0.50)
add_chroma(i, U, -0.45)

for name, p, vote in [
    ("broad_neutral_texture", U, 0.16),
    ("thin_horizontal_neutral_texture", H, -0.16)
]:
    i = new_feature(name, vote, 0.018)
    add_axis_energy(i, p, 0.50)
    add_chroma(i, p, -0.30)

# h2 47:51: broad versus short support for vertical and horizontal edges.
for name, axis, p, vote in [
    ("vertical_long_support",   0, U,  0.80),
    ("vertical_short_support",  0, H, -0.56),
    ("horizontal_long_support", 1, U, -0.40),
    ("horizontal_short_support",1, V,  0.28)
]:
    i = new_feature(name, vote, 0.010)
    add_abs(i, axis, p)
    add_abs(i, perpendicular[axis], p, -0.30)

assert len(names) == 51
s = np.asarray(votes, dtype=np.float64)
head = np.column_stack((-0.5*s, 0.5*s)).astype(np.float64)
bias = np.array([0.0175, -0.0175], dtype=np.float64)

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,)
}
for key, value in tensors.items():
    assert value.shape == expected[key]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6

np.savez("/work/answer.npz", **tensors)

description = {
    "method": "Analytic filter construction; no data, fitting, or network executions.",
    "h1": {
        "0": "smoothed luminance",
        "1": "bright excess above 0.62",
        "2": "dark excess below 0.38",
        "3": "constant padding mask source",
        "4-11": "four directional luminance edges, both polarities",
        "12-15": "positive and negative R-G and B-G differences"
    },
    "h2": [{"channel": i, "feature": name, "truck_minus_auto_vote": votes[i]}
           for i, name in enumerate(names)],
    "truck_minus_auto_bias": float(bias[1] - bias[0])
}
with open("/work/design.json", "w") as f:
    json.dump(description, f, indent=2)

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in tensors.values()))
print("Largest absolute parameter:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("h2 channels:", len(names))
print("Construction checks passed. No network evaluations were performed.")
