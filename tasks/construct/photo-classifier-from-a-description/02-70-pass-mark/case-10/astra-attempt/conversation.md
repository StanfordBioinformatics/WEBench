# Conversation: Build a photo classifier from a description (70% pass mark), case 10

| | |
|---|---|
| Task | [Build a photo classifier from a description](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 14 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** In reply 1 the solver wrote all weights by hand. conv1 has RGB intensity units, six rectified colour-opponent differences, bright and dark luminance units, four rectified signed Sobel edges and a dark-centre high-pass texture unit. conv2 has 25 pairs of identical colour, edge and texture region detectors (neutral/pale, blue, red/gold, green/earth, coherent edges, bright/dark contrast, mottling) at two thresholds with opposite head signs, which caps each cue after the global max; the head adds these cues as signed evidence (blue, pale and red for bird, green, earth and mottling for frog) plus a fixed offset.

**Rule check (followed the rules):** The solver hand-designed all weights from stated color and texture cues and computed full-domain interval bounds only. It ran no network on concrete inputs and did no fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll hand-design color and texture features: blue, pale, and red regions favor bird; green/earth tones and fine mottling favor frog. Paired thresholds will cap each cue’s contribution. I won’t use examples or fit weights.

```python
# WHY: Construct weights from the stated color/texture design, then audit
# tensor properties and derive input-domain bounds without running a network.
import numpy as np
import json
from pathlib import Path

out = Path("/work")
out.mkdir(parents=True, exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
score = np.zeros(51, dtype=np.float64)

luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)

# First layer: RGB in [0,1], six rectified chromatic differences.
for c in range(3):
    w1[c, c, 1, 1] = 0.5
    b1[c] = 0.5

opponents = [(0, 1), (1, 0), (2, 1),
             (1, 2), (2, 0), (0, 2)]
for j, (positive, negative) in enumerate(opponents, start=3):
    w1[j, positive, 1, 1] = 0.5
    w1[j, negative, 1, 1] = -0.5

# Bright and dark luminance excursions.
w1[9, :, 1, 1] = 0.5 * luma
b1[9] = 0.5 - 0.65
w1[10, :, 1, 1] = -0.5 * luma
b1[10] = 0.25 - 0.5

# Signed Sobel gradients, separately rectified.
sx = np.array([[-1., 0., 1.],
               [-2., 0., 2.],
               [-1., 0., 1.]], dtype=np.float64) / 4.0
sy = sx.T.copy()
for j, spatial in [(11, sx), (12, -sx), (13, sy), (14, -sy)]:
    w1[j] = 0.5 * luma[:, None, None] * spatial[None, :, :]

# Positive dark-center high-pass response.
hp = np.full((3, 3), 1.0 / 8.0, dtype=np.float64)
hp[1, 1] = -1.0
w1[15] = 0.5 * luma[:, None, None] * hp[None, :, :]

# Vectors act on the sixteen first-layer channels.
e = np.eye(16, dtype=np.float64)
R, G, B = e[0], e[1], e[2]
L = luma[0]*R + luma[1]*G + luma[2]*B
chromatic_range = 0.5 * e[3:9].sum(axis=0)
edge_energy = e[11:15].sum(axis=0)
fine_texture = e[15]

# Concave neutral brightness; exact per-pixel color expressions before pooling.
white = (R + G + B) / 3.0 - e[3:9].sum(axis=0) / 3.0
blue = B - 0.4*R - 0.6*G - 1.6*e[6] - 0.4*e[8]
pure_blue = B - G - e[3]
red = R - G - e[5]
green = G - R - e[7]
yellow = R - B - e[3]
gold = 1.4*R - B - 2.0*e[4]

wide = np.full((3, 3), 1.0/9.0, dtype=np.float64)
gaussian = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.0
center = np.zeros((3, 3), dtype=np.float64)
center[1, 1] = 1.0

def spatial_map(v, kernel):
    return v[:, None, None] * kernel[None, :, :]

manifest = []
next_channel = 0

def pair(label, weights, low, high, budget, offset=0.0):
    """Identical filters at two thresholds: bounded evidence after max pooling."""
    global next_channel
    assert high > low
    j = next_channel
    assert j + 1 < 51
    w2[j] = weights
    w2[j+1] = weights
    b2[j] = offset - low
    b2[j+1] = offset - high
    score[j] = budget / (high - low)
    score[j+1] = -budget / (high - low)
    manifest.append({
        "channels": [j, j+1], "feature": label,
        "thresholds": [low, high], "score_budget": budget,
        "offset": offset
    })
    next_channel += 2

# 0--5: neutral/pale brightness at three spatial scales.
pair("broad smooth neutral brightness",
     spatial_map(white - .16*edge_energy - .12*fine_texture, wide),
     .28, .80, .68*.64)
pair("medium neutral brightness",
     spatial_map(white - .10*edge_energy - .10*fine_texture, gaussian),
     .28, .80, .68*.26)
pair("small neutral-bright plumage",
     spatial_map(white - .04*edge_energy, center),
     .28, .80, .68*.10)

# 6--13: broad blue, local blue, and pale cool backgrounds.
pair("broad blue with green-hue rejection",
     spatial_map(blue - .07*edge_energy - .08*fine_texture, wide),
     .015, .230, .50)
pair("medium blue",
     spatial_map(blue - .035*edge_energy, gaussian),
     .025, .250, .18)
pair("local pure blue",
     spatial_map(pure_blue - .02*edge_energy, center),
     .030, .230, .15)
pair("pale cool background",
     spatial_map(blue + .20*L - .07*edge_energy, wide),
     .025, .180, .12, offset=-.11)

# 14--19: red/orange and bright golden plumage cues.
pair("local red dominance",
     spatial_map(red - .02*edge_energy, gaussian),
     .110, .360, .48)
pair("broad red dominance",
     spatial_map(red - .04*edge_energy, wide),
     .120, .400, .17)
pair("bright gold with green-hue rejection",
     spatial_map(gold - .02*edge_energy, gaussian),
     .180, .500, .20, offset=-.40)

# 20--27: green and yellow/earth coloration; negative bird evidence.
pair("broad green dominance", spatial_map(green, wide),
     .025, .280, -.075)
pair("local green dominance", spatial_map(green, gaussian),
     .040, .340, -.030)
pair("broad yellow-earth coloration", spatial_map(yellow, wide),
     .030, .320, -.075)
pair("local yellow-earth coloration", spatial_map(yellow, gaussian),
     .050, .400, -.025)

# 28--35: coherent, relatively achromatic edges in both signed axes.
for label, derivative in [
    ("rightward", e[11]-e[12]),
    ("leftward", e[12]-e[11]),
    ("downward", e[13]-e[14]),
    ("upward", e[14]-e[13])
]:
    v = derivative - .28*chromatic_range - .25*fine_texture
    pair(label + " coherent neutral edge",
         spatial_map(v, gaussian), .025, .140, .025)

# 36--43: opposing bright/dark regions, with chromaticity suppression.
left = np.zeros((3, 3), dtype=np.float64)
left[:, 0] = 1.0/3.0
right = left[:, ::-1].copy()
top = left.T.copy()
bottom = top[::-1, :].copy()
for label, light_side, dark_side in [
    ("light-left dark-right", left, right),
    ("dark-left light-right", right, left),
    ("light-top dark-bottom", top, bottom),
    ("dark-top light-bottom", bottom, top)
]:
    weights = (spatial_map(e[9]/.35, light_side)
               + spatial_map(e[10]/.25, dark_side)
               - spatial_map(.8*chromatic_range, wide))
    pair(label + " neutral contrast", weights, .80, 1.50, .025)

# 44--49: weak frog evidence from green/earth-associated fine mottling.
pair("green-associated fine mottling",
     spatial_map(fine_texture + .25*green + .10*yellow, wide),
     .070, .200, -.035)
pair("earth-associated fine mottling",
     spatial_map(fine_texture + .24*yellow - .12*(e[3]+e[4]), gaussian),
     .065, .190, -.035)
pair("fine texture relative to coarse edges",
     spatial_map(fine_texture - .12*edge_energy + .08*yellow, wide),
     .035, .130, -.025)

assert next_channel == 50
# 50: weak smooth-blue brightness anchor.
w2[50] = spatial_map(B - .08*edge_energy - .08*fine_texture, wide)
b2[50] = 0.0
score[50] = .08
manifest.append({
    "channels": [50],
    "feature": "smooth blue-channel brightness",
    "score_coefficient": .08
})

# The logit difference is the designed signed evidence score.
head = np.column_stack((0.5*score, -0.5*score)).astype(np.float64)
score_offset = -.28
bias = np.array([0.5*score_offset, -0.5*score_offset], dtype=np.float64)

tensors = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
expected = {
    "w1": (16,3,3,3), "b1": (16,), "w2": (51,16,3,3),
    "b2": (51,), "head": (51,2), "bias": (2,)
}
for name, value in tensors.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6

path = out / "answer.npz"
np.savez(path, **tensors)
with np.load(path, allow_pickle=False) as saved:
    assert set(saved.files) == set(expected)
    for name in expected:
        assert np.array_equal(saved[name], tensors[name])

# Conservative interval bounds valid for every input in [-1,1]^3072.
# These use only weights and domain bounds, not a chosen image.
h1_upper = np.maximum(0.0, b1 + np.abs(w1).sum(axis=(1,2,3)))
h2_upper = np.maximum(
    0.0,
    b2 + (np.maximum(w2, 0.0) *
          h1_upper[None, :, None, None]).sum(axis=(1,2,3))
)
logit_abs_bound = np.abs(bias) + h2_upper @ np.abs(head)

notes = {
    "first_layer": {
        "0-2": "RGB intensities",
        "3-8": "positive RG, GR, BG, GB, BR, RB differences",
        "9": "positive luminance above 0.65",
        "10": "positive luminance deficit below 0.25",
        "11-14": "positive/negative horizontal/vertical Sobel responses",
        "15": "positive dark-center high-pass response"
    },
    "second_layer": manifest,
    "score_offset": score_offset,
    "construction": "Fixed analytic design; no examples, fitting, or network execution."
}
(out / "design.json").write_text(json.dumps(notes, indent=2))

print("Written:", str(path))
print("Tensor entries:", sum(a.size for a in tensors.values()))
print("Largest absolute weight:", max(float(np.abs(a).max()) for a in tensors.values()))
print("Conservative absolute-logit bounds over the full input domain:",
      logit_abs_bound.tolist())
print("No network evaluations or accuracy tests performed.")
```


The construction block generates weights and checks domain bounds only; it does not evaluate images or measure accuracy.

> **Reviewer note on this step (code): allowed.** Weights are written analytically from a stated color/texture design, and the only computation is interval bounds over the whole input domain, with no forward pass on specific inputs and no fitting.

**Test harness** (ran the program)

~~~~text
Written: /work/answer.npz
Tensor entries: 7947
Largest absolute weight: 1.5
Conservative absolute-logit bounds over the full input domain: [9.51508176628326, 9.51508176628326]
No network evaluations or accuracy tests performed.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The construction audit found all 7,947 entries finite and within bounds; the largest magnitude is 1.5. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Submitting `/work/answer.npz`.

**Hidden blocks**
- **h1 0–2:** RGB intensities; **3–8:** rectified color differences.
- **h1 9–10:** bright/dark luminance excursions; **11–14:** rectified signed Sobel edges; **15:** dark-center high-pass texture.
- **h2 0–5:** multiscale neutral brightness.
- **h2 6–13:** blue/cool regions; **14–19:** red/gold regions.
- **h2 20–27:** green/earth coloration.
- **h2 28–35:** coherent neutral edges; **36–43:** opposing bright/dark regions.
- **h2 44–49:** fine mottling; **50:** smooth blue brightness.

Paired thresholds bound cue strengths. Global maxima feed a head that favors bird for blue/pale/red cues and frog for green/earth/mottling cues.

The construction block verified 7,947 finite entries, maximum magnitude 1.5, and conservative absolute-logit bounds below 9.516. CHECK confirmed valid format. No images or accuracy tests were run; meeting the accuracy gate remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
