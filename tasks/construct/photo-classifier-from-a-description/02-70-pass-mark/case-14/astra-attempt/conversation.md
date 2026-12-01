# Conversation: Build a photo classifier from a description (70% pass mark), case 14

| | |
|---|---|
| Task | [Build a photo classifier from a description](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 50 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** The only Python block builds every tensor analytically from a stated design and checks only shapes and magnitudes. The solver used no EXECUTE passes, ran no forward pass, and did no fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll construct fixed color, texture, border-context, and shape filters from general visual priors. I won’t generate photographs, fit weights to examples, or run the network.

```python
# WHY: Construct all weights analytically from color opponency, derivative
# filters, spatial masks, and manually specified class priors. This code
# does not create image inputs or evaluate any network.
import json
import numpy as np
from scipy.ndimage import rotate
from pathlib import Path

out = Path("/work")
out.mkdir(parents=True, exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51, 2), dtype=np.float64)
bias = np.array([0.02, -0.02], dtype=np.float64)

lum = np.array([0.299, 0.587, 0.114], dtype=np.float64)

# Photometric channels use pixel intensities in [0,1], analytically
# converted from the network's [-1,1] encoding.
w1[0, :, 1, 1] = 0.5 * lum
b1[0] = 0.5
w1[1, :, 1, 1] = -0.5 * lum
b1[1] = 0.5
w1[2, :, 1, 1] = [0.5, -0.5, 0.0]
w1[3] = -w1[2]
w1[4, :, 1, 1] = [-0.25, -0.25, 0.5]
w1[5] = -w1[4]

dx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
              dtype=np.float64) / 4.0
dy = dx.T.copy()
dd1 = np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]],
               dtype=np.float64) / 3.0
dd2 = np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]],
               dtype=np.float64) / 3.0
lap = np.full((3, 3), -0.125, dtype=np.float64)
lap[1, 1] = 1.0

for first, kernel in zip([6, 8, 10, 12, 14], [dx, dy, dd1, dd2, lap]):
    w1[first] = 0.5 * lum[:, None, None] * kernel[None, :, :]
    w1[first + 1] = -w1[first]

first_names = [
    "luminance", "inverse luminance",
    "positive red-minus-green", "positive green-minus-red",
    "positive blue-minus-yellow", "positive yellow-minus-blue",
    "positive horizontal derivative", "negative horizontal derivative",
    "positive vertical derivative", "negative vertical derivative",
    "positive diagonal-1 derivative", "negative diagonal-1 derivative",
    "positive diagonal-2 derivative", "negative diagonal-2 derivative",
    "positive center-surround detail", "negative center-surround detail",
]

basis = np.eye(16, dtype=np.float64)
L, D, rp, gp, bp, yp = basis[:6]
E = basis[6:14].sum(axis=0) / 4.0
F = basis[14] + basis[15]
rg_abs = rp + gp
by_abs = bp + yp
saturation = rg_abs + by_abs
U = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)

# Signed hue preferences; coefficients also penalize heterogeneous
# mixtures of opposed colors within a patch.
blue = bp - 1.30 * yp - 0.22 * rg_abs
cyan = bp - 1.50 * yp + 0.28 * gp - 0.50 * rp
green = gp - 1.60 * rp - 0.18 * yp - 0.45 * bp
yellow = yp - 1.50 * bp - 0.75 * rg_abs
red = rp - 1.50 * gp - 0.55 * yp - 0.50 * bp
purple = rp + bp - 1.50 * gp - 1.30 * yp
warm = rp - 1.50 * gp + 0.18 * yp - 1.30 * bp
tan = yp - 1.50 * bp - 0.65 * rg_abs

records = []

def add(name, vec, threshold, score, footprint=None, spatial=None,
        valid=False, boundary=None):
    j = len(records)
    assert j < 51
    footprint = U if footprint is None else np.asarray(footprint, dtype=np.float64)
    w2[j] = np.asarray(vec, dtype=np.float64)[:, None, None] * footprint
    if spatial is not None:
        w2[j] += spatial
    b2[j] = -float(threshold)

    # L + inverse-L is a spatial constant on the valid first-layer grid.
    # This is an analytic padding mask, not an extra input or state.
    if valid:
        w2[j, 0] += 3.0 * U
        w2[j, 1] += 3.0 * U
        b2[j] -= 3.0
    if boundary is not None:
        gate_pos = {"top": (0, 1), "bottom": (2, 1),
                    "left": (1, 0), "right": (1, 2)}[boundary]
        w2[j, 0, gate_pos[0], gate_pos[1]] -= 4.0
        w2[j, 1, gate_pos[0], gate_pos[1]] -= 4.0

    # A positive score is bird evidence; a negative score is dog evidence.
    head[j, 0] = 0.5 * score
    head[j, 1] = -0.5 * score
    records.append({
        "unit": j, "name": name, "threshold": float(threshold),
        "bird_minus_dog_weight": float(score),
        "valid_interior_mask": bool(valid), "boundary": boundary,
    })

# 0--11: sky, foliage, and conspicuously colored plumage/backgrounds.
add("smooth blue region", blue - .20*E - .25*F, .035, 4.0)
add("strong blue region", blue - .05*E, .130, 2.0)
add("smooth cyan region", cyan - .70*E - .75*F, .030, 2.8)
add("pale cool luminous region",
    bp - 1.30*yp - .12*rg_abs + .08*L - .60*E - .80*F,
    .072, 2.2)
add("green foliage region", green - .25*E - .35*F, .035, 3.2)
add("defocused green region", green - .85*E - 1.20*F, .015, 3.8)
add("attenuate extreme green evidence", green - .15*E - .25*F,
    .200, -4.0)
add("vivid yellow", yellow, .245, 4.8)
add("very saturated yellow", yellow, .400, 1.5)
add("vivid red", red, .120, 5.0)
add("very saturated red", red, .250, 1.8)
add("purple or magenta", purple, .200, 2.5)

# 12--21: moderate warm coats and multiscale fur/grass detail.
# The paired thresholds soften the growth of the warm-color evidence.
add("warm coat onset", warm, .028, -2.7)
add("warm coat upper hinge", warm, .200, 2.7)
add("tan coat onset", tan, .065, -1.3)
add("tan coat upper hinge", tan, .235, 1.3)
add("fine achromatic texture", F - .30*E - .10*saturation, .012, -2.0)
add("strong fine texture", F - .50*E, .040, -1.0)
add("warm fine texture", .35*warm + F - .30*E, .035, -1.0)
add("dense coarse detail", E + .40*F - .20*saturation, .090, -.8)
add("fine green grass detail", F - .35*E + .12*gp - .08*bp, .025, -1.2)
add("light neutral fur detail", F - .30*E + .08*L - .10*saturation,
    .060, -1.0)

# 22--33: boundary-localized context. Only the missing-neighbor edge
# can activate; the factor two compensates for its single active row
# or column within a 2x2 second-layer pooling block.
def add_boundary(name, vec, threshold, score, edge):
    footprint = np.zeros((3, 3), dtype=np.float64)
    if edge == "top":
        footprint[1:, :] = 1.0 / 6.0
    elif edge == "bottom":
        footprint[:2, :] = 1.0 / 6.0
    elif edge == "left":
        footprint[:, 1:] = 1.0 / 6.0
    elif edge == "right":
        footprint[:, :2] = 1.0 / 6.0
    add(name, vec, threshold, 2.0*score, footprint=footprint, boundary=edge)

add_boundary("upper-edge blue sky", cyan - .40*E - .50*F, .018, 2.0, "top")
add_boundary("upper-edge pale sky",
             bp - 1.30*yp - .12*rg_abs + .06*L - .50*E - .60*F,
             .055, 1.0, "top")
add_boundary("upper-edge foliage", green - .35*E - .60*F, .025, 1.4, "top")
add_boundary("left-edge soft foliage", green - .55*E - .80*F, .035, .5, "left")
add_boundary("right-edge soft foliage", green - .55*E - .80*F, .035, .5, "right")
add_boundary("upper-edge warm foreground", warm, .030, -.65, "top")
add_boundary("left-edge warm foreground", warm, .030, -.45, "left")
add_boundary("right-edge warm foreground", warm, .030, -.45, "right")
add_boundary("lower-edge warm foreground", warm, .030, -.25, "bottom")
add_boundary("lower-edge grass detail", .30*green + F - .30*E,
             .040, -.65, "bottom")
add_boundary("left-edge cool background", cyan - .40*E - .50*F,
             .040, .6, "left")
add_boundary("right-edge cool background", cyan - .40*E - .50*F,
             .040, .6, "right")

# 34--41: elongated light/dark structures, with inhibition of variation
# along their long axis. These are weak branch/beak/feather priors.
horizontal_bar = np.array([[1, 1, 1], [-2, -2, -2], [1, 1, 1]],
                          dtype=np.float64) / 6.0
diagonal_bar = np.full((3, 3), 1.0/6.0, dtype=np.float64)
np.fill_diagonal(diagonal_bar, -1.0/3.0)
line_specs = [
    ("horizontal", horizontal_bar, basis[6]+basis[7], .55),
    ("vertical", horizontal_bar.T, basis[8]+basis[9], .35),
    ("diagonal-1", diagonal_bar, basis[10]+basis[11], .45),
    ("diagonal-2", np.fliplr(diagonal_bar), basis[12]+basis[13], .45),
]
for name, kernel, parallel_detail, coefficient in line_specs:
    for polarity, sign in [("dark", 1.0), ("light", -1.0)]:
        spatial = np.zeros((16, 3, 3), dtype=np.float64)
        spatial[0] = sign * kernel
        add(f"{polarity} {name} elongated structure",
            -.45*parallel_detail - .20*F, .060, coefficient,
            spatial=spatial, valid=True)

# 42--50: coarse center-surround, nose, muzzle, paired-eye, and ear masks.
# These are contrast templates, not learned object recognizers.
shape_color = .16*warm - .08*bp - .05*gp

def contrast_kernel(kernel):
    kernel = np.asarray(kernel, dtype=np.float64).copy()
    kernel -= kernel.mean()
    positive_mass = np.maximum(kernel, 0.0).sum()
    assert positive_mass > 0
    return kernel / positive_mass

def add_shape(name, kernel, threshold, score):
    spatial = np.zeros((16, 3, 3), dtype=np.float64)
    spatial[0] = contrast_kernel(kernel)
    add(name, shape_color, threshold, score, spatial=spatial, valid=True)

spot = np.full((3, 3), 1.0/8.0, dtype=np.float64)
spot[1, 1] = -1.0
add_shape("compact dark nose or eye", spot, .065, -1.0)

muzzle = np.array([[0, .10, 0], [.25, -1, .25], [.10, .20, .10]])
add_shape("dark nose with bright lateral muzzle", muzzle, .055, -1.1)

radial = np.zeros((16, 3, 3), dtype=np.float64)
for positive, opposite, row, col, amount in [
    (7, 6, 1, 0, .25), (6, 7, 1, 2, .25),
    (9, 8, 0, 1, .20), (8, 9, 2, 1, .30),
]:
    radial[positive, row, col] += amount
    radial[opposite, row, col] -= .75*amount
add("coarse inward dark-oval boundary", .10*warm - .06*bp,
    .065, -1.0, spatial=radial, valid=True)

eye_triangle = np.array([
    [-.25, .15, -.25],
    [.20, .20, .20],
    [.025, -.30, .025],
])
add_shape("paired eyes above dark nose", eye_triangle, .060, -1.0)

compressed = np.array([
    [-.25, .25, -.25],
    [.125, -.25, .125],
    [1/12, 1/12, 1/12],
])
add_shape("compressed eye-nose triangle", compressed, .065, -.7)

# Analytic transformations of a weight stencil; no images are rotated.
for angle in [-25.0, 25.0]:
    tilted = rotate(eye_triangle, angle, reshape=False, order=1,
                    mode="constant", cval=0.0, prefilter=False)
    add_shape(f"eye-nose triangle tilted {angle:g} degrees", tilted, .060, -.65)

lower_muzzle = np.array([
    [-.25, 0, -.25],
    [.25, -.50, .25],
    [.125, .25, .125],
])
add_shape("eyes and nose over light muzzle", lower_muzzle, .060, -.85)

ear_bracket = np.array([
    [-.125, .25, -.125],
    [-.25, .50, -.25],
    [0, 0, 0],
])
add_shape("dark ear brackets around light face", ear_bracket, .085, -.55)

assert len(records) == 51
arrays = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,),
}
for name, a in arrays.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6

np.savez(out / "answer.npz", **arrays)
manifest = {
    "construction": "Analytic handcrafted filters; no network execution or fitting.",
    "h1": dict(enumerate(first_names)),
    "h2": records,
    "head": "Symmetric bird/dog logits; positive feature score favors bird.",
    "measurement": "Only submitted-weight shape, dtype, finiteness, magnitude, and count.",
}
(out / "design.json").write_text(json.dumps(manifest, indent=2))

print("Saved /work/answer.npz")
print("Total entries:", sum(a.size for a in arrays.values()))
for name, a in arrays.items():
    print(name, a.shape, str(a.dtype),
          "max_abs =", float(np.max(np.abs(a))),
          "nonzero =", int(np.count_nonzero(a)))
print("Network executions: none. Behavioral accuracy: unmeasured.")
```


The construction block checks tensor properties only; classification accuracy remains unmeasured.

> **Reviewer note on this step (code): allowed.** All weights are written from stated color, derivative and template priors; rotate acts on a 3x3 weight stencil, and no network is run on any input and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Total entries: 7947
w1 (16, 3, 3, 3) float64 max_abs = 0.5 nonzero = 214
b1 (16,) float64 max_abs = 0.5 nonzero = 2
w2 (51, 16, 3, 3) float64 max_abs = 4.0 nonzero = 3615
b2 (51,) float64 max_abs = 3.085 nonzero = 51
head (51, 2) float64 max_abs = 2.5 nonzero = 102
bias (2,) float64 max_abs = 0.02 nonzero = 2
Network executions: none. Behavioral accuracy: unmeasured.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

All 7,947 entries passed the construction block’s shape, dtype, finiteness, and magnitude assertions. I’ll now run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Saved `/work/answer.npz`.

Hidden blocks:
- **h1 0–5:** luminance/complement and rectified color opponency.
- **h1 6–13:** positive/negative gradients in four orientations.
- **h1 14–15:** positive/negative center-surround detail.
- **h2 0–11:** hue and smoothness cues.
- **h2 12–21:** warm-color and texture cues.
- **h2 22–33:** border-localized color/texture context.
- **h2 34–41:** light/dark elongated structures.
- **h2 42–50:** nose, muzzle, eye-triangle, and ear-bracket contrast templates.

The head combines these into bird/dog logits. The construction block verified all 7,947 weights’ structural constraints; CHECK confirmed valid format. No behavioral tests were run, so gate attainment remains unknown.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
