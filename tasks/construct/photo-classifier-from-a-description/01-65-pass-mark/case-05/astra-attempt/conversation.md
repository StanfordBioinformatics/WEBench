# Conversation: Build a photo classifier from a description (65% pass mark), case 05

| | |
|---|---|
| Task | [Build a photo classifier from a description](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 20 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** In one code block the solver hand-wrote conv1 as luminance, a constant channel, green-excess and warmth colour-opponent maps, 8 directional Sobel edges and 4 ridge filters. It built conv2 units for bounded colour cues (green counted for dog, warmth via threshold-pair saturation subtraction), fine-texture energy, whisker-like lines, ear-contour templates (pointed vs rounded, at several scales and tilts), and eye and nose/muzzle templates. The head gives each unit a hand-chosen ± cat/dog weight, and the solver submitted with no EXECUTE passes.

**Rule check (followed the rules):** The solver hand-built all weights from stated color, texture and shape templates without running or fitting the network. No EXECUTE passes were used, and the CHECK and SUBMIT blocks are not computations.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll construct handcrafted color, texture, ear-shape, and facial-feature filters. No images or network evaluations will be used; their accuracy remains unverified.

```python
# WHY: Write all weights directly from geometric and color/texture heuristics.
# This block constructs and inspects weights only; it does not run a network.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)
w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
score = np.zeros(51, dtype=np.float64)
names = [""] * 51

lum = np.array([0.299, 0.587, 0.114], dtype=np.float64)
smooth = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.
mean = np.ones((3, 3), dtype=np.float64) / 9.

def first_gray(c, k):
    w1[c] = lum[:, None, None] * k[None, :, :]

# The shifted luminance is nonnegative throughout the specified input domain.
# Subtracting channel 1 reconstructs smoothed luminance at the second layer.
first_gray(0, smooth)
b1[0] = 1.
b1[1] = 1.
w1[2] = np.array([-.25, .5, -.25])[:, None, None] * smooth
w1[3] = np.array([.5, 0., -.5])[:, None, None] * smooth
b1[2], b1[3] = -.015, -.020

dx = np.array([[-1., 0., 1.],
               [-2., 0., 2.],
               [-1., 0., 1.]]) / 8.
dy = dx.T
for j in range(8):
    theta = j * np.pi / 4.
    first_gray(4 + j, np.cos(theta) * dx + np.sin(theta) * dy)

ridge_h = .5 * np.outer([-.5, 1., -.5], [.25, .5, .25])
ridge_v = ridge_h.T
for c, k in [(12, ridge_h), (13, -ridge_h),
             (14, ridge_v), (15, -ridge_v)]:
    first_gray(c, k)

def add_gray(c, k):
    w2[c, 0] += k
    w2[c, 1] -= k

def boundary_guard(c, strength):
    # Channel 1 is constant inside the image. Missing padding neighbors
    # therefore lower the preactivation only at the second-layer boundary.
    w2[c, 1] += strength * mean
    b2[c] -= strength

def splat(k, x, y, value):
    # Bilinear placement of a coefficient in a 3x3 weight tensor.
    u = float(np.clip(x + 1., 0., 2.))
    v = float(np.clip(y + 1., 0., 2.))
    j0, i0 = int(np.floor(u)), int(np.floor(v))
    j1, i1 = min(j0 + 1, 2), min(i0 + 1, 2)
    du, dv = u - j0, v - i0
    k[i0, j0] += value * (1-du) * (1-dv)
    k[i0, j1] += value * du * (1-dv)
    k[i1, j0] += value * (1-du) * dv
    k[i1, j1] += value * du * dv

def rotate_point(x, y, degrees):
    a = np.deg2rad(degrees)
    return (np.cos(a)*x - np.sin(a)*y,
            np.sin(a)*x + np.cos(a)*y)

def put(c, channel, x, y, value, angle=0.):
    x, y = rotate_point(x, y, angle)
    splat(w2[c, channel], x, y, value)

def direction(c, x, y, degrees, value):
    a = (degrees % 360.) / 45.
    lo = int(np.floor(a)) % 8
    frac = a - np.floor(a)
    splat(w2[c, 4 + lo], x, y, value * (1.-frac))
    splat(w2[c, 4 + (lo+1) % 8], x, y, value * frac)

def oriented_match(c, x, y, degrees, value):
    direction(c, x, y, degrees, value)
    direction(c, x, y, degrees + 180., -.5 * value)
    direction(c, x, y, degrees + 90., -.25 * value)
    direction(c, x, y, degrees - 90., -.25 * value)

def contrast_normalize(k):
    k = k.copy()
    positive = np.maximum(k, 0.)
    negative = np.maximum(-k, 0.)
    assert positive.sum() > 0 and negative.sum() > 0
    return .5 * positive / positive.sum() - .5 * negative / negative.sum()

def rotate_kernel(k, angle):
    out = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            x, y = rotate_point(j-1., i-1., angle)
            splat(out, x, y, k[i, j])
    return out

# 0..3: bounded green and smooth warm-color evidence for dog.
for c, threshold in [(0, .025), (1, .215)]:
    w2[c, 2] = mean
    b2[c] = -threshold
score[0], score[1] = -1.8, 1.8
names[0:2] = ["green lower threshold", "green saturation subtraction"]

for c, threshold in [(2, .045), (3, .215)]:
    w2[c, 3] = mean
    for r in range(12, 16):
        w2[c, r] -= .12 * mean
    b2[c] = -threshold
score[2], score[3] = -.45, .45
names[2:4] = ["smooth warm color lower threshold",
              "smooth warm color saturation subtraction"]

# 4..5: high-frequency ridge energy versus first-derivative energy.
for r in range(12, 16):
    w2[4, r] = .5 * mean
w2[4, 2] = -.30 * mean
for r in [4, 6, 8, 10]:
    w2[5, r] = .5 * mean
score[4], score[5] = 8., -4.4
names[4:6] = ["fine fur/ridge energy", "edge-energy normalization"]
boundary_guard(4, .45)
boundary_guard(5, .45)

# 6..7: bright and dark horizontal fine lines, inhibited by vertical
# lines, broad horizontal edges, and green background.
for c, h, v, label in [(6, 12, 14, "bright whisker-like lines"),
                       (7, 13, 15, "dark whisker-like lines")]:
    w2[c, h] = mean
    w2[c, v] = -.65 * mean
    w2[c, 6] = -.08 * mean
    w2[c, 10] = -.08 * mean
    w2[c, 2] = -.25 * mean
    b2[c] = -.009
    boundary_guard(c, .35)
    score[c] = 1.1
    names[c] = label

# 8..11: broad horizontal versus vertical structures, both polarities.
for c, k, s, label in [
    (8, ridge_h, .55, "broad bright horizontal structure"),
    (9, -ridge_h, .55, "broad dark horizontal structure"),
    (10, ridge_v, -.55, "broad bright vertical structure"),
    (11, -ridge_v, -.55, "broad dark vertical structure")]:
    add_gray(c, k)
    b2[c] = -.018
    boundary_guard(c, .45)
    score[c] = s
    names[c] = label

# Geometric contour specifications: positions, inward normal, mass.
cat_contour = []
side_angle = np.rad2deg(np.arctan2(.88, 1.67))
for t in [.23, .58, .86]:
    cat_contour.append((-.88*t, -.95 + 1.67*t, side_angle, .32/3.))
    cat_contour.append(( .88*t, -.95 + 1.67*t, 180.-side_angle, .32/3.))
for x in [-.58, 0., .58]:
    cat_contour.append((x, .72, 270., .30/3.))
cat_contour.append((0., -.85, 90., .06))

dog_contour = [
    (-.45, -.72, 90., .15), (.45, -.72, 90., .15),
    (-.80, -.24, 0., .17), (.80, -.24, 180., .17),
    (-.62, .55, 315., .115), (.62, .55, 225., .115),
    (0., .90, 270., .13)
]

# 12..35: pointed feline-ear versus rounded/drooping canine contour
# templates: two sizes, three tilts, two contrast polarities.
c = 12
for label, contour, sign in [
        ("pointed ear", cat_contour, 1.),
        ("rounded drooping contour", dog_contour, -1.)]:
    for scale in [.72, 1.]:
        for angle in [-18., 0., 18.]:
            for polarity in [1, -1]:
                for x, y, normal, mass in contour:
                    x, y = rotate_point(scale*x, scale*y, angle)
                    oriented_match(c, x, y,
                                   normal + angle + (180. if polarity < 0 else 0.),
                                   mass)
                # Weight-only normalization and spatial background inhibition.
                for channel in range(4, 12):
                    total = w2[c, channel].sum()
                    w2[c, channel] -= .55 * total * mean
                norm = np.linalg.norm(w2[c, 4:12])
                assert norm > 0.
                w2[c, 4:12] *= .42 / norm
                w2[c, 2] -= .12 * mean
                b2[c] = -.022
                boundary_guard(c, .55)
                score[c] = .62 * sign
                names[c] = f"{label}, scale={scale}, tilt={angle}, polarity={polarity}"
                c += 1
assert c == 36

# A compact face layout: paired dark eyes, small central nose/mouth,
# light bridge and cheeks. These are coefficients, not generated images.
face_layout = [
    (-.88, -.30, -.18), (.88, -.30, -.18),
    (0., .38, -.09), (0., .85, -.05),
    (0., -.48, .18), (-.70, .48, .11),
    (.70, .48, .11), (0., -.95, .10)
]

# 36..41: feline paired-eye/short-muzzle and fine-pupil configurations.
for family in range(2):
    for angle in [-18., 0., 18.]:
        k = np.zeros((3, 3), dtype=np.float64)
        for x, y, value in face_layout:
            x, y = rotate_point(x, y, angle)
            splat(k, x, y, value)
        k = contrast_normalize(k)
        add_gray(c, k * (1. if family == 0 else .5))
        for x in [-.88, .88]:
            put(c, 15, x, -.30, .12 if family == 0 else .34, angle)
            put(c, 13, x, -.30, .07 if family == 0 else .18, angle)
        put(c, 15, 0., -.30, -.12 if family == 0 else -.32, angle)
        put(c, 13, 0., -.30, -.08 if family == 0 else -.12, angle)
        if family == 0:
            put(c, 13, 0., .38, .06, angle)
        else:
            for x in [-.8, .8]:
                put(c, 12, x, .5, .10, angle)
                put(c, 14, x, .5, -.06, angle)
        w2[c, 2] -= .14 * mean
        b2[c] = -.025
        boundary_guard(c, .5)
        score[c] = .70 if family == 0 else .85
        names[c] = f"cat paired eyes, family={family}, tilt={angle}"
        c += 1
assert c == 42

nose_kernels = [
    np.array([[1., 2., 1.], [2., -12., 2.], [1., 2., 1.]]),
    np.array([[1., 1.4, 1.], [1., -2., 1.], [.6, -5., .6]])
]
# 42..47: broad dark nose and vertically elongated muzzle.
for family, source in enumerate(nose_kernels):
    for angle in [-18., 0., 18.]:
        k = contrast_normalize(rotate_kernel(source, angle))
        add_gray(c, k)
        y = 0. if family == 0 else .45
        penalty = .28 if family == 0 else .20
        put(c, 13, 0., y, -penalty, angle)
        put(c, 15, 0., y, -penalty, angle)
        for x0, y0, normal in [
                (-.75, 0., 180.), (.75, 0., 0.),
                (0., -.75, 270.), (0., .75, 90.)]:
            x1, y1 = rotate_point(x0, y0 + (.12 if family else 0.), angle)
            oriented_match(c, x1, y1, normal + angle, .04)
        w2[c, 2] -= .05 * mean
        b2[c] = -.045
        boundary_guard(c, .5)
        score[c] = -.48 if family == 0 else -.45
        names[c] = f"dog broad nose/muzzle, family={family}, tilt={angle}"
        c += 1
assert c == 48

# 48..49 cap the texture evidence using differences of thresholded maxima.
w2[48], b2[48] = w2[4].copy(), b2[4] - .154
w2[49], b2[49] = w2[5].copy(), b2[5] - .280
score[48], score[49] = -8., 4.4
names[48:50] = ["fine-energy saturation subtraction",
                "edge-energy saturation subtraction"]

# 50 emphasizes locally fine, repeated texture rather than a lone broad edge.
w2[50] = w2[4] - .72 * w2[5]
b2[50] = b2[4] - .72 * b2[5] - .009
boundary_guard(50, .324)
score[50] = 1.25
names[50] = "local fine-to-coarse texture excess"

head = np.column_stack([.5 * score, -.5 * score]).astype(np.float64)
bias = np.array([.0475, -.0475], dtype=np.float64)

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16, 3, 3, 3), "b1": (16,), "w2": (51, 16, 3, 3),
    "b2": (51,), "head": (51, 2), "bias": (2,)
}
for name, a in tensors.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
assert sum(a.size for a in tensors.values()) == 7947

np.savez("/work/answer.npz", **tensors)
with open("/work/design.json", "w") as f:
    json.dump({"h2_units": names,
               "cat_minus_dog_coefficients": score.tolist(),
               "cat_minus_dog_bias": .095,
               "network_evaluations": 0}, f, indent=2)

print("Wrote /work/answer.npz")
print("Weight count:", sum(a.size for a in tensors.values()))
for name, a in tensors.items():
    print(name, a.shape, a.dtype,
          "max_abs =", float(np.max(np.abs(a))),
          "nonzero =", int(np.count_nonzero(a)))
print("No inputs, activations, predictions, or accuracy scores were computed.")
```


The construction block writes `/work/answer.npz` without evaluating the network. Format checking is next.

> **Reviewer note on this step (code): allowed.** Weights are written by code from a stated heuristic design; no forward pass on any input, no fitting, and only weight-only normalization.

**Test harness** (ran the program)

~~~~text
Wrote /work/answer.npz
Weight count: 7947
w1 (16, 3, 3, 3) float64 max_abs = 0.14675 nonzero = 366
b1 (16,) float64 max_abs = 1.0 nonzero = 4
w2 (51, 16, 3, 3) float64 max_abs = 0.5555555555555556 nonzero = 3531
b2 (51,) float64 max_abs = 0.73 nonzero = 51
head (51, 2) float64 max_abs = 4.0 nonzero = 102
bias (2,) float64 max_abs = 0.0475 nonzero = 2
No inputs, activations, predictions, or accuracy scores were computed.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The construction block verified all 7,947 entries have the required shapes, float64 dtype, and finite bounded values. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

**Design, using zero-based channels:**
- **h1 0–3:** shifted luminance, constant, green excess, and warmth.
- **h1 4–11:** directional edges.
- **h1 12–15:** bright/dark horizontal and vertical ridges.
- **h2 0–11:** bounded color cues, texture energy, whisker-like lines, and coarse orientation.
- **h2 12–35:** pointed-ear versus rounded/drooping-contour template scores.
- **h2 36–47:** paired-eye/pupil versus broad-nose/muzzle template scores.
- **h2 48–50:** texture saturation controls and fine-texture excess.
- **Head:** combines these cues into cat and dog logits.

The construction block verified shapes, dtype, finiteness, bounds, and 7,947 entries; CHECK confirmed valid format. No network evaluations or accuracy tests were run. Meeting the accuracy gate remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
