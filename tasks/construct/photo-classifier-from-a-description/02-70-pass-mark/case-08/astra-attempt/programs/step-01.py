# WHY: Construct fixed analytic image filters and a hand-designed decision rule.
# Only weights and input-domain bounds are computed; no images or network
# activations/outputs are generated or evaluated.
import json
from pathlib import Path
import numpy as np

out = Path("/work")
out.mkdir(parents=True, exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
luminance = np.array([0.299, 0.587, 0.114], dtype=np.float64)
sx = np.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.
sy = sx.T.copy()
directions = [sx, sy, (sx + sy) / np.sqrt(2.),
              (sx - sy) / np.sqrt(2.)]
lap = np.array([[-1., -4., -1.],
                [-4., 20., -4.],
                [-1., -4., -1.]]) / 40.

# 0:8: positive and negative derivatives in four orientations.
for d, kernel in enumerate(directions):
    w1[2*d] = luminance[:, None, None] * kernel
    w1[2*d+1] = -w1[2*d]

# 8: exact nonnegative shifted luminance; average pooling preserves its mean.
w1[8, :, 1, 1] = luminance
b1[8] = 1.

# 9:13: positive/negative red-blue and red-green opponent components.
w1[9, :, 1, 1] = [0.5, 0., -0.5]
w1[10] = -w1[9]
w1[11, :, 1, 1] = [0.5, -0.5, 0.]
w1[12] = -w1[11]

# 13:15: both polarities of isotropic fine-scale curvature.
w1[13] = luminance[:, None, None] * lap
w1[14] = -w1[13]

# 15: a constant channel. Its padding supplies exact border masks in layer 2.
b1[15] = 1.

# Analytic, input-independent bounds for each pooled first-layer channel.
h1_upper = np.maximum(0., np.abs(w1).sum(axis=(1, 2, 3)) + b1)

features = []
offsets = []
votes = []
names = []
mask_margins = []
center = np.zeros((3, 3), dtype=np.float64)
center[1, 1] = 1.
patch = np.full((3, 3), 1./9., dtype=np.float64)
perpendicular = [1, 0, 3, 2]

tangent = []
t = np.zeros((3, 3)); t[:, 1] = 1./3.; tangent.append(t)
t = np.zeros((3, 3)); t[1, :] = 1./3.; tangent.append(t)
t = np.zeros((3, 3)); t[0, 2], t[1, 1], t[2, 0] = .2, .6, .2
tangent.append(t)
t = np.zeros((3, 3)); t[0, 0], t[1, 1], t[2, 2] = .2, .6, .2
tangent.append(t)

flank = []
t = np.zeros((3, 3)); t[:, 0] = 1./6.; t[:, 2] = 1./6.
flank.append(t)
t = np.zeros((3, 3)); t[0, :] = 1./6.; t[2, :] = 1./6.
flank.append(t)
t = np.zeros((3, 3)); t[0, 0] = t[2, 2] = .5
flank.append(t)
t = np.zeros((3, 3)); t[0, 2] = t[2, 0] = .5
flank.append(t)

def empty():
    return np.zeros((16, 3, 3), dtype=np.float64)

def put_signed(a, direction, polarity, kernel, gain=1.):
    selected = 2*direction + polarity
    opposite = 2*direction + (1-polarity)
    a[selected] += gain * kernel
    a[opposite] -= gain * kernel

def put_abs(a, direction, kernel, gain=1.):
    a[2*direction] += gain * kernel
    a[2*direction+1] += gain * kernel

def put_luma(a, kernel, gain=1.):
    a[8] += gain * kernel
    a[15] -= gain * kernel

def put_colors(a, coefficients, kernel):
    for ch, coefficient in coefficients.items():
        a[ch] += coefficient * kernel

def add(name, a, offset, vote, mask="interior"):
    # Bound the unmasked preactivation using only weights and the input domain.
    upper = float(offset + (np.maximum(a, 0.) *
                            h1_upper[:, None, None]).sum())
    margin = float(np.ceil(max(0., upper)) + 1.)
    if mask == "interior":
        # Zero on the full h2 border, unchanged at every interior position.
        for r, c in [(0, 1), (2, 1), (1, 0), (1, 2)]:
            a[15, r, c] += margin
        offset -= 4. * margin
    else:
        # Only the selected border has a missing neighbor in this direction.
        r, c = {"top": (0, 1), "bottom": (2, 1),
                "left": (1, 0), "right": (1, 2)}[mask]
        a[15, r, c] -= margin
    features.append(a)
    offsets.append(offset)
    votes.append(vote)
    names.append(name)
    mask_margins.append(margin)

# 0:8: elongated, sign-consistent edges; transverse gradients inhibit them.
edge_votes = [.65, .95, -.80, -.80]
for d in range(4):
    for polarity in range(2):
        a = empty()
        put_signed(a, d, polarity, tangent[d])
        put_abs(a, perpendicular[d], tangent[d], -.45)
        add(f"long_edge_d{d}_p{polarity}", a, -.015, edge_votes[d])

# 8:16: cleaner isolated steps, with penalties for opposite flanking edges
# and fine curvature. These reduce responses to thin hairs and busy texture.
clean_votes = [.45, .65, -.55, -.55]
for d in range(4):
    for polarity in range(2):
        a = empty()
        put_signed(a, d, polarity, tangent[d])
        put_abs(a, perpendicular[d], tangent[d], -.75)
        a[2*d + (1-polarity)] -= .30 * flank[d]
        a[13] -= .20 * tangent[d]
        a[14] -= .20 * tangent[d]
        add(f"isolated_step_d{d}_p{polarity}", a, -.020, clean_votes[d])

# 16:24: lower-frequency signed derivatives of pooled luminance.
coarse_votes = [.15, .25, -.20, -.20]
for d, kernel in enumerate(directions):
    for polarity in range(2):
        a = empty()
        put_luma(a, kernel, .5 if polarity == 0 else -.5)
        add(f"coarse_edge_d{d}_p{polarity}", a, -.020, coarse_votes[d])

# 24:28: bright/dark horizontal and vertical bands with opposing boundaries.
for d in [1, 0]:
    for polarity in range(2):
        a = empty()
        lo = np.zeros((3, 3))
        hi = np.zeros((3, 3))
        if d == 1:
            lo[0, :] = 1./3.
            hi[2, :] = 1./3.
        else:
            lo[:, 0] = 1./3.
            hi[:, 2] = 1./3.
        put_signed(a, d, polarity, lo, .5)
        put_signed(a, d, 1-polarity, hi, .5)
        put_abs(a, perpendicular[d], patch, -.25)
        add(f"parallel_band_d{d}_p{polarity}", a, -.025,
            .35 if d == 1 else .20)

# 28:32: rectilinear versus oblique local gradient dominance, with a
# second hinge reducing the influence of a single extreme response.
axis_scale = 1. / (np.sqrt(2.) - 1.)
for threshold, gain in [(.010, .35), (.130, -.18)]:
    for sign in [1., -1.]:
        a = empty()
        for d in [0, 1]:
            put_abs(a, d, center, -sign * axis_scale)
        for d in [2, 3]:
            put_abs(a, d, center, sign * axis_scale)
        add(f"orientation_balance_s{int(sign)}_t{threshold}",
            a, -threshold, sign * gain)

# 32:36: fine texture, general edge density, and two coarse-curvature
# references. Their head weights compare fine detail with broader structure.
a = empty()
a[13] = patch.copy()
a[14] = patch.copy()
add("fine_texture_density", a, -.005, -1.25)

a = empty()
for d in range(4):
    put_abs(a, d, patch, .25)
add("general_gradient_density", a, -.010, -.25)

for polarity in range(2):
    a = empty()
    put_luma(a, lap, 1. if polarity == 0 else -1.)
    add(f"coarse_curvature_p{polarity}", a, -.010, .35)

# 36:43: low/moderate warm color favors fur; very saturated yellow,
# blue/cyan, and red paint supply truck evidence. Hinge pairs limit outliers.
warm = {9: 1., 10: -1., 11: -1.2, 12: -1.}
blue = {9: -1., 10: 1.}
red = {9: -1., 10: 1., 11: 2., 12: -2.}

for threshold, vote, label in [
        (.025, -.80, "warm_fur"),
        (.160,  .80, "warm_vote_cap"),
        (.320,  .90, "saturated_yellow")]:
    a = empty()
    put_colors(a, warm, patch)
    add(label, a, -threshold, vote)

for threshold, vote, label in [
        (.100, .50, "blue_paint"),
        (.400, -.30, "blue_vote_cap")]:
    a = empty()
    put_colors(a, blue, patch)
    add(label, a, -threshold, vote)

for threshold, vote, label in [
        (.140, .55, "red_paint"),
        (.450, -.30, "red_vote_cap")]:
    a = empty()
    put_colors(a, red, patch)
    add(label, a, -threshold, vote)

# Border-spanning kernels use real image cells on the selected boundary.
border_kernel = {}
t = np.zeros((3, 3)); t[1:3, :] = 1./6.; border_kernel["top"] = t
t = np.zeros((3, 3)); t[0:2, :] = 1./6.; border_kernel["bottom"] = t
t = np.zeros((3, 3)); t[:, 1:3] = 1./6.; border_kernel["left"] = t
t = np.zeros((3, 3)); t[:, 0:2] = 1./6.; border_kernel["right"] = t

# 43:47: blue sky and neutral bright sky at top versus bottom.
# A border occupies one row/column of the following 2x2 pool, hence x2 votes.
sky_blue = {9: -1., 10: 1., 11: .5, 12: -.5}
for side, vote in [("top", .75), ("bottom", -.35)]:
    a = empty()
    put_colors(a, sky_blue, border_kernel[side])
    put_luma(a, border_kernel[side], .12)
    add(f"{side}_blue_sky", a, -.025, 2.*vote, side)

for side, vote in [("top", .40), ("bottom", -.40)]:
    a = empty()
    put_luma(a, border_kernel[side], .5)
    put_colors(a, {9: -.6, 12: -.3}, border_kernel[side])
    add(f"{side}_neutral_brightness", a, -.050, 2.*vote, side)

# 47:51: warm material reaching the image boundaries, a weak close-up/fur cue.
for side, vote in [("top", -.06), ("bottom", -.12),
                   ("left", -.08), ("right", -.08)]:
    a = empty()
    put_colors(a, warm, border_kernel[side])
    add(f"{side}_warm_coverage", a, -.030, 2.*vote, side)

assert len(features) == 51
w2 = np.stack(features).astype(np.float64)
b2 = np.asarray(offsets, dtype=np.float64)
score_weights = np.asarray(votes, dtype=np.float64)
head = np.column_stack((-.5 * score_weights, .5 * score_weights))
bias = np.array([.020, -.020], dtype=np.float64)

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
    assert np.abs(value).max() <= 1e6
assert sum(v.size for v in tensors.values()) == 7947

np.savez(out / "answer.npz", **tensors)
(out / "design.json").write_text(json.dumps({
    "method": "fixed analytic construction; no images or network evaluations",
    "h1": {
        "0:8": "signed luminance derivatives, four orientations",
        "8": "shifted luminance",
        "9:13": "signed opponent-color components",
        "13:15": "signed fine curvature",
        "15": "constant for exact boundary masks"
    },
    "h2_names": names,
    "truck_minus_cat_head": votes,
    "truck_minus_cat_bias": -.040,
    "h1_domain_upper_bounds": h1_upper.tolist(),
    "mask_margins": mask_margins
}, indent=2))

print("Wrote /work/answer.npz")
print("Parameters:", sum(v.size for v in tensors.values()))
print("Largest absolute submitted weight:",
      max(float(np.abs(v).max()) for v in tensors.values()))
print("All shapes, dtypes, finite values and magnitude bounds verified.")
print("Network executions: none.")
print("Layer-2 blocks: 0:8 long edges; 8:16 isolated steps; 16:24 coarse edges;")
print("24:28 bands; 28:32 orientation balance; 32:36 texture/curvature;")
print("36:43 colors; 43:47 sky/brightness; 47:51 warm border coverage.")
