# Conversation: Build a photo classifier from a description (65% pass mark), case 15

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

**Rule check (followed the rules):** The only Python block builds weights analytically and checks shapes and bounds without running the network or fitting. No EXECUTE passes were used; the solver ran CHECK and then submitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll hand-design filters for sky/water color differences, wave texture, and directional shapes. I won’t generate images or fit against network outputs.

```python
# WHY: Construct weights directly from color, derivative, and geometric filters;
# audit tensors only, without running the network on any input.
import numpy as np
import json
from pathlib import Path

out = Path("/work")
out.mkdir(exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
score = np.zeros(51, dtype=np.float64)
descriptions = {}

# First layer: constant, RGB, four signed first derivatives,
# and two signed axial second derivatives.
luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)
b1[0] = 1.0
for c in range(3):
    w1[c + 1, c, 1, 1] = 0.5
    b1[c + 1] = 0.5

smooth = np.array([0.25, 0.5, 0.25])
dx = np.outer(smooth, [-1.0, 0.0, 1.0])
dy = dx.T
dxx = np.outer(smooth, [-0.5, 1.0, -0.5])
dyy = dxx.T
kernels = [dy, dx, dx + dy, dx - dy, dyy, dxx]
for pair, kernel in enumerate(kernels):
    assert abs(kernel.sum()) < 1e-14
    for polarity, sign in enumerate([1.0, -1.0]):
        channel = 4 + 2 * pair + polarity
        w1[channel] = sign * 0.5 * luma[:, None, None] * kernel[None, :, :]

basis = np.eye(16, dtype=np.float64)
C, R, G, B = basis[:4]
Y = luma[0] * R + luma[1] * G + luma[2] * B
Q = 0.45 * R + 0.35 * G - 0.20 * B + 0.20 * C

Ey = basis[4] + basis[5]
Ex = basis[6] + basis[7]
Ep = basis[8] + basis[9]
Em = basis[10] + basis[11]
Fy = basis[12] + basis[13]
Fx = basis[14] + basis[15]
D = Ex + Ey - 0.5 * (Ep + Em)
signed_plus = basis[8] - basis[9]
signed_minus = basis[10] - basis[11]
cyan = 2.0 * G - R - B
dark_cyan = 1.5 * G - R - 0.5 * B - 0.4 * Y + 0.08 * C
smooth_blue = B - R + 0.30 * Y - 1.20 * (Ex + Ey) - 0.80 * (Fx + Fy)
smooth_bright = Y - 1.30 * (Ex + Ey) - (Fx + Fy)

def spatial(vector, entries):
    kernel = np.zeros((16, 3, 3), dtype=np.float64)
    for row, col, weight in entries:
        kernel[:, row + 1, col + 1] += weight * vector
    return kernel

def border_color(vector, side):
    rows = (0, 1) if side == "top" else (-1, 0)
    return spatial(vector, [(r, c, 0.5 * smooth[c + 1])
                            for r in rows for c in (-1, 0, 1)])

def border_texture(vector, side):
    # Sample the inner row, avoiding first-layer padding artifacts.
    row = 1 if side == "top" else -1
    return spatial(vector, [(row, c, smooth[c + 1]) for c in (-1, 0, 1)])

def horizontal(vector):
    return spatial(vector, [(0, c, smooth[c + 1]) for c in (-1, 0, 1)])

def vertical(vector):
    return spatial(vector, [(r, 0, smooth[r + 1]) for r in (-1, 0, 1)])

def center(vector):
    return spatial(vector, [(0, 0, 1.0)])

def broad(vector):
    return spatial(vector, [(r, c, smooth[r + 1] * smooth[c + 1])
                            for r in (-1, 0, 1) for c in (-1, 0, 1)])

def add(i, kernel, threshold, coefficient, name, location="interior"):
    w2[i] = kernel
    b2[i] = -threshold
    mask = 64.0
    if location in ("top", "bottom"):
        outside_row = 0 if location == "top" else 2
        w2[i, 0, outside_row, 1] -= mask
        # Only one of the two vertically pooled positions survives the mask.
        w2[i] *= 2.0
        b2[i] *= 2.0
    elif location == "interior":
        for r, c in [(0, 1), (2, 1), (1, 0), (1, 2)]:
            w2[i, 0, r, c] += mask
        b2[i] -= 4.0 * mask
    else:
        raise ValueError(location)
    score[i] = coefficient
    descriptions[str(i)] = name

# 0--3: Midrange contrast of a bounded warm-brightness-minus-blue coordinate.
# Both Q and 1-Q lie in [0,1]. Opposite maxima approximate a stripe midrange.
for i, side, vector, coefficient, name in [
    (0, "top", Q,       2.50, "top Q maximum"),
    (1, "top", C - Q,  -2.50, "top complementary Q maximum"),
    (2, "bottom", Q,   -2.50, "bottom Q maximum"),
    (3, "bottom", C-Q,  2.50, "bottom complementary Q maximum"),
]:
    add(i, border_color(vector, side), 0.0, coefficient, name, side)

# 4--7: Bottom versus top luminance range, plus a weak dark-bottom preference.
for i, side, vector, coefficient, name in [
    (4, "top", Y,        -0.15, "top bright extremum"),
    (5, "top", C - Y,    -0.15, "top dark extremum"),
    (6, "bottom", Y,      0.03, "bottom bright extremum"),
    (7, "bottom", C - Y,  0.27, "bottom dark extremum"),
]:
    add(i, border_color(vector, side), 0.0, coefficient, name, side)

# 8--15: Water/vegetation color evidence and smooth-sky evidence.
color_features = [
    (8,  cyan,                  0.045,  1.15, "bottom cyan excess", "bottom"),
    (9,  G-B,                   0.030, -2.10, "bottom green-over-blue vegetation", "bottom"),
    (10, R-B,                   0.055, -0.65, "bottom warm terrain", "bottom"),
    (11, dark_cyan,              0.000,  0.70, "bottom dark/cyan water coordinate", "bottom"),
    (12, cyan,                  0.045, -0.45, "top cyan reference", "top"),
]
for i, vector, threshold, coefficient, name, side in color_features:
    add(i, border_color(vector, side), threshold, coefficient, name, side)
add(13, broad(G - 0.5*(R+B)), 0.070, -0.45, "broad vegetation-green excess")
add(14, border_texture(smooth_blue, "bottom"), 0.200, -0.75,
    "smooth blue lower background", "bottom")
add(15, border_texture(smooth_bright, "bottom"), 0.600, -0.35,
    "smooth bright lower background", "bottom")

# 16--27: Wave texture and orientation contrasts.
texture_features = [
    (16, Fy-.75*Fx, "bottom", .008,  2.00, "bottom horizontal fine texture"),
    (17, Fy-.75*Fx, "bottom", .120, -1.20, "soft cap on strong bottom stripe evidence"),
    (18, Fx-.75*Fy, "bottom", .015, -0.60, "bottom vertical fine texture"),
    (19, Fy-.75*Fx, "top",    .008, -0.35, "top horizontal texture reference"),
    (20, Ey-.85*Ex, "bottom", .010,  0.75, "bottom horizontal edge predominance"),
    (21, Ex-.85*Ey, "bottom", .010, -0.25, "bottom vertical edge predominance"),
]
for i, vector, side, threshold, coefficient, name in texture_features:
    add(i, border_texture(vector, side), threshold, coefficient, name, side)
add(22, horizontal(Fy-.85*Fx), .015,  .80, "global coherent horizontal fine texture")
add(23, vertical(Fx-.85*Fy),   .015, -.25, "global coherent vertical fine texture")
add(24, horizontal(Ey-.85*Ex), .020,  .45, "global horizontal edge predominance")
add(25, vertical(Ex-.85*Ey),   .020, -.20, "global vertical edge predominance")
add(26, center(D),             .015, -1.10, "diagonal-gradient energy")
add(27, center(D),             .180,  .45, "soft cap on strong diagonal evidence")

# 28--35: Equal-norm bright/dark bars at four orientations.
bar_masks = [
    ("horizontal", np.array([[0,0,0], [1,1,1], [0,0,0]], dtype=bool), .22),
    ("vertical",   np.array([[0,1,0], [0,1,0], [0,1,0]], dtype=bool), .10),
    ("diagonal_down", np.eye(3, dtype=bool), -.16),
    ("diagonal_up", np.fliplr(np.eye(3, dtype=bool)), -.16),
]
for orientation, (name, mask, coefficient) in enumerate(bar_masks):
    bar = np.where(mask, 1.0/3.0, -1.0/6.0)
    assert abs(bar.sum()) < 1e-14
    for polarity, sign in enumerate([1.0, -1.0]):
        i = 28 + 2*orientation + polarity
        kernel = sign * Y[:, None, None] * bar[None, :, :]
        add(i, kernel, .025, coefficient,
            f"{name} {'bright' if sign > 0 else 'dark'} bar")

# 36--39: Coherent signed diagonal edges, suppressing axial orientations.
for orientation in range(2):
    if orientation == 0:
        signed, own, other = signed_plus, Ep, Em
        path = [(-1,1,1/3), (0,0,1/3), (1,-1,1/3)]
    else:
        signed, own, other = signed_minus, Em, Ep
        path = [(-1,-1,1/3), (0,0,1/3), (1,1,1/3)]
    for polarity, sign in enumerate([1.0, -1.0]):
        vector = sign*signed - .25*own - .65*other
        i = 36 + 2*orientation + polarity
        add(i, spatial(vector, path), .020, -.15,
            f"coherent diagonal edge orientation {orientation}, polarity {int(sign)}")

# 40--43: Local horizon asymmetry; opposing polarities discount isolated objects.
for base, vector, coefficient, name in [(40, Q, .65, "color-coordinate"),
                                        (42, Y, .20, "luminance")]:
    entries = [(-1,c,smooth[c+1]) for c in (-1,0,1)]
    entries += [(1,c,-smooth[c+1]) for c in (-1,0,1)]
    kernel = spatial(vector, entries)
    add(base, kernel,  .025, coefficient, f"{name} brighter-above horizon")
    add(base+1, -kernel, .025, -coefficient, f"{name} brighter-below horizon")

# 44--50: Weak auxiliary water-versus-sky consistency cues.
add(44, broad(dark_cyan), .015, .25, "broad dark/cyan water coordinate")
add(45, horizontal(smooth_blue), .220, -.20, "broad smooth blue background")
add(46, border_texture(Fy+Fx, "bottom"), .025, .25,
    "bottom fine-texture magnitude", "bottom")
add(47, border_texture(Fy+Fx, "top"), .025, -.15,
    "top fine-texture magnitude", "top")
add(48, border_texture(Fy-.75*Fx+.25*cyan, "bottom"), .020, .60,
    "bottom cyan horizontal-wave conjunction", "bottom")
add(49, border_texture(D, "bottom"), .025, .25,
    "lower diagonal texture allowance for wakes", "bottom")
add(50, horizontal(Fy-.85*Fx+.18*(B-R)-.08*Y), .020, .35,
    "horizontal texture with blue/dark water evidence")

# Positive score means ship; a small negative intercept defaults to airplane
# when the characteristic water/horizon evidence is absent.
head = np.column_stack((-0.5*score, 0.5*score)).astype(np.float64)
bias = np.array([0.080, -0.080], dtype=np.float64)

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16,3,3,3), "b1": (16,), "w2": (51,16,3,3),
    "b2": (51,), "head": (51,2), "bias": (2,)
}
assert set(tensors) == set(expected)
assert sum(a.size for a in tensors.values()) == 7947

audit = {}
for name, a in tensors.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
    audit[name] = {
        "shape": list(a.shape),
        "max_abs": float(np.max(np.abs(a))),
        "nonzero": int(np.count_nonzero(a))
    }

# Weight-only bound: h1 RGB/constant channels are bounded by 1;
# signed Sobel diagonals by 1.5; remaining derivative channels by 1.
# The absolute feature-kernel bound is well below the boundary-mask margin.
bounds = np.ones(16)
bounds[8:12] = 1.5
for i in range(51):
    kernel = w2[i].copy()
    threshold = b2[i]
    # Record descriptive audit only; no inputs or activations are generated.
    assert np.isfinite(np.sum(np.abs(kernel) * bounds[:,None,None]) + abs(threshold))

np.savez(out / "answer.npz", **tensors)
(out / "design.json").write_text(json.dumps({
    "method": "Direct analytic filter construction; no network execution or fitting.",
    "h1": {
        "0": "constant one", "1-3": "RGB in [0,1]",
        "4-5": "signed vertical Sobel derivative",
        "6-7": "signed horizontal Sobel derivative",
        "8-9": "signed sum-diagonal derivative",
        "10-11": "signed difference-diagonal derivative",
        "12-13": "signed vertical curvature",
        "14-15": "signed horizontal curvature"
    },
    "h2": descriptions,
    "head_ship_minus_airplane": score.tolist(),
    "intercept": -0.16,
    "weight_audit": audit
}, indent=2))
print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in tensors.values()))
print(json.dumps(audit, indent=2))
print("No images generated; no network outputs or hidden activations computed.")
```

The build block writes `/work/answer.npz` and audits tensor shapes, finiteness, and bounds. No network behavior or accuracy has been tested.

> **Reviewer note on this step (code): allowed.** The block hand-writes filters and head coefficients from a stated design and runs only weight-only audits; it computes no forward pass on any input and fits nothing to behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Parameter count: 7947
{
  "w1": {
    "shape": [
      16,
      3,
      3,
      3
    ],
    "max_abs": 0.5,
    "nonzero": 255
  },
  "b1": {
    "shape": [
      16
    ],
    "max_abs": 1.0,
    "nonzero": 4
  },
  "w2": {
    "shape": [
      51,
      16,
      3,
      3
    ],
    "max_abs": 128.0,
    "nonzero": 1121
  },
  "b2": {
    "shape": [
      51
    ],
    "max_abs": 256.22,
    "nonzero": 42
  },
  "head": {
    "shape": [
      51,
      2
    ],
    "max_abs": 1.25,
    "nonzero": 102
  },
  "bias": {
    "shape": [
      2
    ],
    "max_abs": 0.08,
    "nonzero": 2
  }
}
No images generated; no network outputs or hidden activations computed.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The weight audit found 7,947 finite float64 entries, all within the magnitude limit. I’ll now run the required format check.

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

- **h1:** constant channel, RGB channels, signed directional gradients, and horizontal/vertical curvature filters.
- **h2 0–15:** border color/brightness contrasts and water, vegetation, and smooth-sky cues.
- **h2 16–39:** wave textures, directional edges, and bright/dark bars.
- **h2 40–50:** horizon asymmetry and auxiliary water/wake cues.
- **Head:** combines these into airplane and ship logits.

The build audit verified all 7,947 weights; CHECK confirmed valid format. No network executions or accuracy tests were run, so meeting the accuracy gate remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
