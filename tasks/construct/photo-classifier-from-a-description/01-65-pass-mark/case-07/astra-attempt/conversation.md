# Conversation: Build a photo classifier from a description (65% pass mark), case 07

| | |
|---|---|
| Task | [Build a photo classifier from a description](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 16 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Hand-wrote conv1 as RGB+1 channels, positive colour differences (B-R, G-R, B-G), Sobel-like luminance edges in both polarities, a dark centre-surround detail filter and a constant-one channel. conv2 forms 17 cues (foliage/green, cyan/blue sky, pink/warm/magenta, smooth bright background, outdoor colour at each border, neutral/warm texture), each as three thresholded copies whose head weights give a bounded ramp. The constant channel with zero padding gates cues to the interior or to the top/bottom/left/right border, and the head weighs each cue toward bird (foliage, sky, smooth upper background) or cat (warm colours, texture).

**Rule check (followed the rules):** The solver hand-designed all weights and checked spatial guards with interval bounds over the whole domain. It used no EXECUTE passes, ran no forward pass on a specific input and fitted nothing.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll construct one unfitted heuristic: broad foliage/sky colors favor bird; warm colors and fine neutral texture favor cat. Border-specific brightness cues help identify sky backgrounds. No images or network executions are used.

```python
# WHY: Assemble hand-designed weights, then audit tensor structure and
# full-domain bounds for the spatial guards. No network is run on an input.
import os
import json
import numpy as np

os.makedirs("/work", exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51, 2), dtype=np.float64)
bias = np.array([-0.24, 0.24], dtype=np.float64)

# First block: nonnegative RGB coordinates and positive color differences.
for c in range(3):
    w1[c, c, 1, 1] = 1.0
    b1[c] = 1.0
for out, pos, neg in [(3, 2, 0), (4, 1, 0), (5, 2, 1)]:
    w1[out, pos, 1, 1] = 1.0
    w1[out, neg, 1, 1] = -1.0

# Four signed luminance derivatives.
luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)
sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
              dtype=np.float64) / 8.0
sy = sx.T.copy()
sd = np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]],
              dtype=np.float64) / 8.0
sa = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]],
              dtype=np.float64) / 8.0
for j, kernel in enumerate([sx, sy, sd, sa]):
    filt = luma[:, None, None] * kernel[None, :, :]
    w1[6 + 2*j] = filt
    w1[7 + 2*j] = -filt

# Fine dark-detail detector and an exact constant channel.
dark_detail = np.full((3, 3), 1.0 / 16.0, dtype=np.float64)
dark_detail[1, 1] = -0.5
w1[14] = luma[:, None, None] * dark_detail[None, :, :]
b1[15] = 1.0

basis = np.eye(16, dtype=np.float64)
R, G, B, BR, GR, BG = basis[:6]
L = 0.299*R + 0.587*G + 0.114*B
# Exactly the pooled RGB range, before any second-layer spatial averaging.
S = BR + GR + BG + R - B
E = basis[6:14].sum(axis=0) / 4.0
EX = basis[6] + basis[7]
D = basis[14]
P = BR + GR + BG

box = np.ones((3, 3), dtype=np.float64) / 9.0
point = np.zeros((3, 3), dtype=np.float64)
point[1, 1] = 1.0
horizontal = np.zeros((3, 3), dtype=np.float64)
horizontal[1, :] = 1.0 / 3.0
vertical = horizontal.T.copy()

# Every cue uses three thresholds. Their head coefficients form a
# weighted sum of two bounded threshold differences.
cues = []
def cue(name, vector, kernel, thresholds, strength, guard=None):
    cues.append(dict(name=name, vector=vector, kernel=kernel,
                     thresholds=thresholds, strength=strength, guard=guard))

cue("broad foliage", G - 0.65*R - 0.35*B, box,
    (0.025, 0.16, 0.40), 0.64)
cue("strict green", G - R - BR, box,
    (0.02, 0.13, 0.34), 0.30)
cue("olive/yellow-green", 2.6*G - 1.6*R - B - 2.6*GR, box,
    (0.03, 0.20, 0.50), 0.12)
cue("cyan", B - R - BG, box,
    (0.02, 0.13, 0.35), 0.50)
cue("blue sky", B - R - 0.60*BG, box,
    (0.025, 0.18, 0.45), 0.43)
cue("local pink/red", R - 1.45*G + 0.45*B - 1.70*BG, point,
    (0.045, 0.20, 0.48), -0.20)
cue("broad warm color", R - 1.65*G + 0.65*B - 2.0*BG, box,
    (0.035, 0.17, 0.42), -0.23)
cue("magenta", B - G - BR, box,
    (0.025, 0.13, 0.34), -0.12)
cue("smooth neutral brightness", L - 1.5*E - D - 0.30*S, box,
    (1.15, 1.52, 1.88), 0.33, "interior")
cue("smooth bright upper background", L - 1.4*EX - 0.35*S,
    horizontal, (1.15, 1.52, 1.88), 0.37, "top")

for side, kernel in [
    ("top", horizontal), ("bottom", horizontal),
    ("left", vertical), ("right", vertical)
]:
    cue("outdoor color at " + side, G - R, kernel,
        (0.008, 0.10, 0.28), 0.06, side)

cue("fine neutral texture", 2.0*D - 0.55*E - 0.16*S, box,
    (0.007, 0.05, 0.15), -0.12, "interior")
cue("coarser neutral texture", E - 0.18*S, box,
    (0.035, 0.13, 0.30), -0.07, "interior")
cue("fine warm texture", 2.0*D - 0.40*E - 0.18*P, box,
    (0.01, 0.065, 0.18), -0.08, "interior")
assert len(cues) == 17

guard_size = 16.0
outside_taps = {
    "top": (0, 1), "bottom": (2, 1),
    "left": (1, 0), "right": (1, 2)
}

# Interval upper bounds over the entire permitted input domain.
h1_upper = np.maximum(
    0.0, np.abs(w1).sum(axis=(1, 2, 3)) + b1
)
guard_certificates = []
manifest = []

for j, spec in enumerate(cues):
    t0, t1, t2 = spec["thresholds"]
    assert t0 < t1 < t2
    a = 0.65 / (t1 - t0)
    b = 0.35 / (t2 - t0)
    coeff = np.array([a+b, -a, -b], dtype=np.float64)
    guard = spec["guard"]
    border = guard in outside_taps

    # One boundary row/column occupies half of a 2x2 pooling block.
    scale = 2.0 if border else 1.0

    upper = float(np.maximum(spec["vector"], 0.0) @ h1_upper)
    if guard == "interior":
        slack = guard_size / 3.0 + t0 - upper
        assert slack > 0.0
        guard_certificates.append((spec["name"], slack))
    elif border:
        slack = guard_size + t0 - upper
        assert slack > 0.0
        guard_certificates.append((spec["name"], slack))

    for k, threshold in enumerate((t0, t1, t2)):
        out = 3*j + k
        w2[out] = (
            spec["vector"][:, None, None]
            * spec["kernel"][None, :, :]
        )
        b2[out] = -threshold

        if guard == "interior":
            w2[out, 15] += guard_size * box
            b2[out] -= guard_size
        elif border:
            row, col = outside_taps[guard]
            w2[out, 15, row, col] -= guard_size

        margin_weight = spec["strength"] * scale * coeff[k]
        head[out, 0] = 0.5 * margin_weight
        head[out, 1] = -0.5 * margin_weight

    manifest.append({
        "h2_channels": [3*j, 3*j+1, 3*j+2],
        "cue": spec["name"],
        "thresholds": list(spec["thresholds"]),
        "bird_margin_strength": spec["strength"],
        "guard": guard
    })

arrays = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16, 3, 3, 3), "b1": (16,),
    "w2": (51, 16, 3, 3), "b2": (51,),
    "head": (51, 2), "bias": (2,)
}
for name, arr in arrays.items():
    assert arr.shape == expected[name]
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 1e6

np.savez("/work/answer.npz", **arrays)
with open("/work/design.json", "w") as f:
    json.dump({
        "method": "Hand-designed; no data, fitting, or network execution",
        "first_layer": {
            "0-2": "RGB plus one",
            "3-5": "Positive B-R, G-R, B-G",
            "6-13": "Four luminance derivatives, both polarities",
            "14": "Positive dark center-surround detail",
            "15": "Constant one"
        },
        "second_layer": manifest,
        "bird_margin_bias": -0.48,
        "guard_bound_slacks": guard_certificates
    }, f, indent=2)

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in arrays.values()))
print("Maximum absolute parameter:",
      max(float(np.max(np.abs(a))) for a in arrays.values()))
print("Minimum certified guard slack:",
      min(slack for _, slack in guard_certificates))
print("Audit: shapes, float64, finiteness, parameter limits passed.")
print("No images or network outputs computed.")
```

> **Reviewer note on this step (code): allowed.** Weights are written by hand from stated color and texture cues, and the only analysis is an interval bound over the full input domain; no input is run and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Parameter count: 7947
Maximum absolute parameter: 17.88
Minimum certified guard slack: 3.0083333333333333
Audit: shapes, float64, finiteness, parameter limits passed.
No images or network outputs computed.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The weight audit passed: all 7,947 parameters are finite and within limits. I’ll now run the required format check; accuracy remains untested.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Design:
- **h1 0–5:** RGB and positive color differences; **6–13:** oriented luminance edges; **14:** dark fine detail; **15:** constant.
- **h2**, three thresholds per cue: **0–14** foliage/sky colors; **15–23** pink/warm/magenta colors; **24–29** smooth bright backgrounds; **30–41** border colors; **42–50** neutral/warm texture.
- **Head:** foliage and sky favor bird; warm colors and texture favor cat.

The Python weight audit confirmed valid finite parameters and spatial-guard bounds; CHECK passed. No behavioral tests were run, so meeting the accuracy gate remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
