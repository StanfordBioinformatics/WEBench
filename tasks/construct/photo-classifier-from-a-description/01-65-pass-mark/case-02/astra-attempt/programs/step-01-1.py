# WHY: Write an explicitly hand-designed color-context CNN, then check its
# tensors and conservative input-domain bounds without evaluating any input.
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
bias = np.array([0.39, -0.39], dtype=np.float64)

smooth = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.
wide = np.ones((3, 3), dtype=np.float64) / 9.
medium = smooth.copy()
luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)

features = {}
first_description = []

def color_pair(name, start, rgb_coefficients, luminance_penalty,
               threshold, width):
    # The design coordinates are RGB in [0,1], converted algebraically
    # to the specified x = 2*RGB - 1 encoding.
    a = np.asarray(rgb_coefficients, dtype=np.float64) - luminance_penalty*luma
    filt = 0.5*a[:, None, None]*smooth[None, :, :]
    w1[start] = filt
    w1[start + 1] = filt
    b1[start] = 0.5*a.sum() - threshold
    b1[start + 1] = b1[start] - width

    f = np.zeros(16, dtype=np.float64)
    f[start] = 1./width
    f[start + 1] = -1./width
    features[name] = f
    first_description.append({
        "channels": [start, start+1],
        "feature": name,
        "rgb_projection": a.tolist(),
        "lower_hinge": threshold,
        "hinge_width": width,
        "mechanism": "smoothed color projection; paired ReLUs give a capped hue measure"
    })

color_pair("vegetation", 0, [-0.62, 1., -0.38], 0.025, 0.002, 0.050)
color_pair("green_over_red", 2, [-1., 1., 0.], 0.020, 0.002, 0.055)
color_pair("yellow_over_blue", 4, [0., 1., -1.], 0.020, 0.002, 0.075)
color_pair("warm_red", 6, [1., -1.4, 0.4], 0.030, 0.005, 0.100)
color_pair("magenta", 8, [0.5, -1., 0.5], 0.025, 0.005, 0.080)
color_pair("blue_over_red", 10, [-1., 0., 1.], 0.040, 0.006, 0.130)

w1[12] = 0.5*luma[:, None, None]*smooth[None, :, :]
b1[12] = 0.5
features["luminance"] = np.eye(16, dtype=np.float64)[12]
first_description.append({"channels": [12], "feature": "smoothed luminance"})

color_pair("relative_vegetation", 13, [-0.70, 1., -0.30],
           0.045, 0.001, 0.025)

b1[15] = 1.
first_description.append({
    "channels": [15],
    "feature": "constant one, used to restrict selected second-layer cues to image borders"
})

V = features["vegetation"]
S = features["green_over_red"]
Y = features["yellow_over_blue"]
R = features["warm_red"]
M = features["magenta"]
C = features["blue_over_red"]
L = features["luminance"]
D = features["relative_vegetation"]

border_kernels = {}
border_gates = {
    "top": (0, 1),
    "bottom": (2, 1),
    "left": (1, 0),
    "right": (1, 2)
}
for side in border_gates:
    k = np.zeros((3, 3), dtype=np.float64)
    if side == "top":
        k[1:3, :] = 1./6.
    elif side == "bottom":
        k[0:2, :] = 1./6.
    elif side == "left":
        k[:, 1:3] = 1./6.
    else:
        k[:, 0:2] = 1./6.
    border_kernels[side] = k

second_description = []
cursor = 0

def cue_pair(name, projection, kernel, lower, upper, coefficient, border=None):
    global cursor
    assert upper > lower
    i = cursor
    assert i + 1 < 51
    filt = projection[:, None, None]*kernel[None, :, :]
    w2[i] = filt
    w2[i+1] = filt
    b2[i] = -lower
    b2[i+1] = -upper

    pool_correction = 1.
    if border is not None:
        # The constant's adjacent cell is absent exactly at this border.
        # Four exceeds every possible positive color-cue projection used here,
        # so all other rows/columns are suppressed.
        rr, cc = border_gates[border]
        w2[i, 15, rr, cc] -= 4.
        w2[i+1, 15, rr, cc] -= 4.
        # Only one of the two pooled rows/columns can survive.
        pool_correction = 2.

    h = coefficient*pool_correction/(upper-lower)
    head[i] = [-0.5*h, 0.5*h]
    head[i+1] = [0.5*h, -0.5*h]
    second_description.append({
        "channels": [i, i+1],
        "cue": name,
        "hinges": [lower, upper],
        "deer_minus_cat_coefficient": coefficient,
        "border": border,
        "pool_correction": pool_correction
    })
    cursor += 2

gold = V + 0.15*Y - 0.20*R
sky = 0.45*S + 0.45*C + 0.50*L
relative_green = D - 0.30*C

cue_pair("wide vegetation coverage", V, wide, 0.08, 0.78, 0.95)
cue_pair("central-weighted vegetation coverage", V, medium, 0.12, 0.82, 0.10)
cue_pair("joint green-over-red and green-over-blue",
         0.5*S + 0.5*Y, wide, 0.50, 0.90, 0.24)
cue_pair("yellow-green habitat", gold, wide, 0.22, 0.88, 0.14)

for side in ["top", "bottom", "left", "right"]:
    cue_pair(side + " vegetation", V, border_kernels[side],
             0.12, 0.80, 0.10, border=side)

cue_pair("wide bright cyan/blue sky", sky, wide, 0.83, 1.13, 0.30)
cue_pair("central-weighted bright cyan/blue sky", sky, medium, 0.83, 1.13, 0.05)
cue_pair("top-border sky", sky, border_kernels["top"],
         0.83, 1.13, 0.55, border="top")

cue_pair("wide warm-red counterevidence", R - 0.20*V, wide, 0.25, 0.90, -0.25)
cue_pair("central warm-red counterevidence", R - 0.20*V, medium, 0.35, 0.95, -0.05)
cue_pair("wide magenta counterevidence", M - 0.55*S, wide, 0.18, 0.80, -0.18)
cue_pair("central magenta counterevidence", M - 0.55*S, medium, 0.25, 0.90, -0.04)

cue_pair("wide high-gain relative vegetation", relative_green, wide, 0.18, 0.82, 0.24)
cue_pair("central high-gain relative vegetation", relative_green, medium, 0.18, 0.82, 0.04)

for side in ["top", "bottom", "left", "right"]:
    cue_pair(side + " relative vegetation", relative_green, border_kernels[side],
             0.20, 0.85, 0.02, border=side)

cue_pair("bottom yellow-green ground", gold, border_kernels["bottom"],
         0.22, 0.88, 0.06, border="bottom")
for side in ["left", "right"]:
    cue_pair(side + " sky", sky, border_kernels[side],
             0.83, 1.13, 0.045, border=side)

cue_pair("mutually supported vegetation",
         0.70*V + 0.30*D - 0.20*R - 0.20*M,
         wide, 0.55, 0.90, 0.10)

assert cursor == 50
# Channel 50 is deliberately inactive.
second_description.append({"channels": [50], "cue": "constant zero; inactive"})

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
schema = {
    "w1": (16,3,3,3), "b1": (16,), "w2": (51,16,3,3),
    "b2": (51,), "head": (51,2), "bias": (2,)
}
for name, shape in schema.items():
    a = tensors[name]
    assert a.shape == shape
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6

np.savez(out/"answer.npz", **tensors)

# Interval analysis over the entire stated input box, not a forward pass.
# ReLU and both pools preserve the following nonnegative upper bounds.
u1 = np.maximum(0., np.abs(w1).sum(axis=(1,2,3)) + b1)
u2 = np.maximum(
    0.,
    (np.maximum(w2, 0.) * u1[None, :, None, None]).sum(axis=(1,2,3)) + b2
)
logit_lower = bias + (np.minimum(head, 0.) * u2[:, None]).sum(axis=0)
logit_upper = bias + (np.maximum(head, 0.) * u2[:, None]).sum(axis=0)
assert np.isfinite(logit_lower).all() and np.isfinite(logit_upper).all()

design = {
    "method": "hand-written color-context heuristic; no examples or fitting",
    "first_layer": first_description,
    "second_layer": second_description,
    "head": "symmetric logits; deer-minus-cat score is cue sum minus 0.78",
    "interval_logit_lower": logit_lower.tolist(),
    "interval_logit_upper": logit_upper.tolist()
}
(out/"design.json").write_text(json.dumps(design, indent=2))

print("Saved:", out/"answer.npz")
print("Tensor entries:", sum(a.size for a in tensors.values()))
print("Nonzero entries:", sum(np.count_nonzero(a) for a in tensors.values()))
print("Maximum absolute weight:", max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Conservative input-domain logit intervals:",
      list(zip(logit_lower.tolist(), logit_upper.tolist())))
print("Network evaluations: none. Photographs or accuracy measurements: none.")
print("Unit/block description saved to /work/design.json")
