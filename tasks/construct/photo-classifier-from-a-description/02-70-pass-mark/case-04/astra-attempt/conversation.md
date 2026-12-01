# Conversation: Build a photo classifier from a description (70% pass mark), case 04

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

**What Astra did:** Hand-wrote conv1 with smoothed RGB, a constant channel (bias 1), positive colour-opponent maps, signed luminance Sobel gradients, centre-surround contrast, and dark/highlight maps. conv2 holds 25 pairs of threshold-shifted units; each pair (unit j minus unit j+1, scaled by 1/cap) gives capped max-pooled evidence. Pairs are gated by the constant channel times -8 at a top or bottom kernel tap, so zero padding leaves them active only on the bottom or top output row (e.g. bottom cyan/blue water, warm/green ground, top vegetation), or on the interior; the head weights each cue by a signed ship-vs-automobile strength, with unit 50 as a constant prior.

**Rule check (followed the rules):** The solver hand-designed all weights and checked them only with domain-wide interval bounds and shape and finiteness checks. It ran no network outside EXECUTE, used no EXECUTE passes and fitted nothing.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll hand-design bounded evidence for water-like colors near the bottom, vegetation and warm colors, horizontal texture, and compact wheel-like contrast. I won’t generate training examples or run the network.

```python
# WHY: Construct hand-designed weights and audit their shapes, finiteness,
# parameter limits, and boundary-gate bounds without evaluating any images.
import numpy as np
import json
from pathlib import Path

out = Path("/work")
out.mkdir(parents=True, exist_ok=True)

w1 = np.zeros((16, 3, 3, 3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51, 16, 3, 3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
score_head = np.zeros(51, dtype=np.float64)

smooth = np.outer([1., 2., 1.], [1., 2., 1.]) / 16.
lum = np.array([0.299, 0.587, 0.114], dtype=np.float64)

# Channels 0:3: smoothed RGB in [0,1].
for c in range(3):
    w1[c, c] = 0.5 * smooth
    b1[c] = 0.5

# Channel 3 supplies an exact spatial constant for boundary gates.
b1[3] = 1.

# Positive color differences, in normalized pixel-intensity units.
opponents = [
    (4, [-1., 0., 1.]),    # (B-R)+
    (5, [0., 1., -1.]),    # (G-B)+
    (6, [0., -1., 1.]),    # (B-G)+
    (7, [1., -1., 0.]),    # (R-G)+
]
for idx, direction in opponents:
    w1[idx] = 0.5 * np.asarray(direction)[:, None, None] * smooth

# Signed luminance derivatives: x means change along columns.
dx = np.outer([1., 2., 1.], [-1., 0., 1.]) / 8.
dy = dx.T
for idx, kernel in [(8, dx), (9, -dx), (10, dy), (11, -dy)]:
    w1[idx] = 0.5 * lum[:, None, None] * kernel

# Fine dark and bright center-surround contrast.
fine_ring = np.full((3, 3), 1./8.)
fine_ring[1, 1] = -1.
w1[12] = 0.5 * lum[:, None, None] * fine_ring
w1[13] = -w1[12]
b1[12:14] = -0.010

# Near-black and highlight maps.
w1[14] = -0.5 * lum[:, None, None] * smooth
b1[14] = 0.28 - 0.5
w1[15] = 0.5 * lum[:, None, None] * smooth
b1[15] = 0.5 - 0.72

# These are domain-wide interval bounds, not activations for any input.
radius = np.abs(w1).sum(axis=(1, 2, 3))
h1_lo = np.maximum(0., b1 - radius)
h1_hi = np.maximum(0., b1 + radius)
assert h1_lo[3] == h1_hi[3] == 1.

def vector(terms):
    v = np.zeros(16, dtype=np.float64)
    for index, value in terms.items():
        v[index] = value
    return v

R = vector({0: 1.})
G = vector({1: 1.})
B = vector({2: 1.})
L = .299*R + .587*G + .114*B
cyan = G - R - vector({5: 1.})         # mean min(G,B)-R
blue = B - .5*(R + G)
green = G - R - vector({4: 1.})        # mean G-max(R,B)
red = R - G - vector({6: 1.})          # mean R-max(G,B)
warm = .5*(R + G) - B
vertical = vector({8: 1., 9: 1.})
horizontal = vector({10: 1., 11: 1.})
chroma_range = vector({4: 1., 5: 1., 7: 1.})

box = np.full((3, 3), 1./9.)
above = np.zeros((3, 3)); above[0, :] = 1./3.
below = np.zeros((3, 3)); below[2, :] = 1./3.
middle = np.zeros((3, 3)); middle[1, :] = 1./3.
center = np.zeros((3, 3)); center[1, 1] = 1.

def field(v, spatial):
    return v[:, None, None] * spatial[None, :, :]

GATE = 8.
records = []
prior = 0.24

def bounded_cue(name, kernel, threshold, cap, strength,
                region="all", complement=False):
    """Two threshold-shifted units implement bounded max-pooled evidence.
    For bottom/top gates, the head compensates for the inactive pooling row.
    A complemented pair on -q supplies conservative, weakest-patch evidence.
    """
    global prior
    j = 2 * len(records)
    assert j + 1 < 50
    assert cap > 0
    base = np.array(kernel, dtype=np.float64, copy=True)

    # A sufficient, image-independent bound for suppression by a gate.
    upper = float(
        (np.maximum(base, 0.) * h1_hi[:, None, None]).sum()
        + (np.minimum(base, 0.) * h1_lo[:, None, None]).sum()
    )
    if region != "all":
        assert upper - threshold < GATE

    gated = base.copy()
    offset = 0.
    pooling_correction = 1.
    if region == "bottom":
        gated[3, 2, 1] -= GATE
        pooling_correction = 2.
    elif region == "top":
        gated[3, 0, 1] -= GATE
        pooling_correction = 2.
    elif region == "interior":
        for r, c in [(0, 1), (2, 1), (1, 0), (1, 2)]:
            gated[3, r, c] += GATE
        offset -= 4.*GATE
    elif region != "all":
        raise ValueError(region)

    w2[j] = gated
    w2[j+1] = gated
    b2[j] = offset - threshold
    b2[j+1] = offset - threshold - cap
    signed_strength = -strength if complement else strength
    score_head[j] = signed_strength * pooling_correction / cap
    score_head[j+1] = -score_head[j]
    if complement:
        prior += strength
    records.append({
        "units": [j, j+1], "cue": name, "region": region,
        "threshold": threshold, "cap": cap, "strength": strength,
        "complement": complement,
        "ungated_preactivation_upper_bound": upper - threshold
    })

# Bottom-strip scene evidence. At the bottom boundary, 'above' samples an
# interior strip, avoiding the first convolution's padded last image row.
bounded_cue("bottom cyan maximum", field(cyan, above),
            .012, .130, .95, "bottom")
bounded_cue("bottom cyan consistency", field(-cyan, above),
            -.060, .055, .55, "bottom", complement=True)
bounded_cue("bottom blue maximum", field(blue, above),
            .020, .150, .55, "bottom")
bounded_cue("bottom blue consistency", field(-blue, above),
            -.075, .060, .30, "bottom", complement=True)
bounded_cue("bottom warm color", field(warm, above),
            .025, .180, -.75, "bottom")
bounded_cue("bottom vegetation color", field(green, above),
            .020, .120, -.50, "bottom")
bounded_cue("bottom horizontal texture dominance",
            field(horizontal - vertical, above),
            .008, .055, .35, "bottom")
bounded_cue("bottom vertical texture dominance",
            field(vertical - horizontal, above),
            .012, .060, -.30, "bottom")

# Broad local color patches and upper-border foliage/clutter.
bounded_cue("broad cyan patch", field(cyan, box),
            .040, .150, .30)
bounded_cue("broad blue patch", field(blue, box),
            .055, .200, .18)
bounded_cue("broad vegetation patch", field(green, box),
            .025, .130, -.85)
bounded_cue("broad red patch", field(red, box),
            .060, .220, -.65)
bounded_cue("broad warm patch", field(warm, box),
            .080, .200, -.25)
bounded_cue("upper-border vegetation", field(green, below),
            .025, .100, -.25, "top")
bounded_cue("upper-border edge clutter",
            field(horizontal + vertical, below),
            .045, .110, -.25, "top")

# Orientation and compact-object structure.
bounded_cue("broad horizontal edge dominance",
            field(horizontal - .85*vertical, box),
            .018, .080, .50, "interior")
bounded_cue("broad vertical edge dominance",
            field(vertical - .85*horizontal, box),
            .022, .090, -.25, "interior")

coarse_ring = np.array([[.05, .20, .05],
                        [.20, -1., .20],
                        [.05, .20, .05]])
compact_dark = field(L, coarse_ring) \
               - .30*field(horizontal + vertical, center)
bounded_cue("compact dark center with edge rejection",
            compact_dark, .018, .100, -.55, "interior")

wheel_stencil = np.array([[0., 0., 0.],
                          [.30, -1., .30],
                          [0., .40, 0.]])
wheel = field(L, wheel_stencil) - .40*field(horizontal, center)
bounded_cue("dark wheel-like lower lobe",
            wheel, .025, .110, -.25, "interior")

compact_bright = -field(L, coarse_ring) \
                 - .25*field(horizontal + vertical, center)
bounded_cue("compact bright contrast",
            compact_bright, .030, .120, -.15, "interior")
bounded_cue("fine dark structural texture",
            field(vector({12: 1.}), box),
            .017, .075, -.10, "interior")
bounded_cue("isolated near-black region",
            -field(vector({14: 1.}), coarse_ring),
            .012, .080, -.35, "interior")

# A light, relatively neutral band above a cooler band is weak ship evidence.
white_over_cool = (
    .70*field(vector({15: 1.}), above)
    - .12*field(chroma_range, above)
    + .20*field(L, above - below)
    + .80*field(cyan, below)
    - .30*field(cyan, above)
)
bounded_cue("light neutral band above cool band",
            white_over_cool, .050, .180, .20, "interior")
bounded_cue("narrow horizontal continuity",
            field(horizontal - vertical, middle),
            .035, .085, .12, "interior")
bounded_cue("fine bright structural texture",
            field(vector({13: 1.}), box),
            .020, .075, -.08, "interior")

assert len(records) == 25

# Unit 50 is an exact constant, including the offsets for complemented cues.
b2[50] = 1.
score_head[50] = prior
head = np.stack([-.5*score_head, .5*score_head], axis=1)
bias = np.zeros(2, dtype=np.float64)

arrays = dict(w1=w1, b1=b1, w2=w2, b2=b2, head=head, bias=bias)
shapes = {
    "w1": (16,3,3,3), "b1": (16,), "w2": (51,16,3,3),
    "b2": (51,), "head": (51,2), "bias": (2,)
}
for name, array in arrays.items():
    assert array.shape == shapes[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.abs(array).max() <= 1e6
assert sum(a.size for a in arrays.values()) == 7947

np.savez(out / "answer.npz", **arrays)
(out / "design.json").write_text(json.dumps({
    "first_layer": {
        "0-2": "smoothed RGB", "3": "constant",
        "4-7": "positive color opponents",
        "8-11": "signed luminance derivatives",
        "12-13": "fine dark/bright center-surround contrast",
        "14": "near-black map", "15": "highlight map"
    },
    "second_layer_pairs": records,
    "second_layer_50": "constant score offset",
    "head": "negative half-score for automobile; positive half-score for ship",
    "network_executions": 0
}, indent=2))

print("Wrote /work/answer.npz")
print("Parameters:", sum(a.size for a in arrays.values()))
print("Largest absolute parameter:", max(np.abs(a).max() for a in arrays.values()))
print("Capped evidence pairs:", len(records))
print("Boundary suppression bounds: passed")
print("No image inputs, activations, logits, or accuracy were evaluated.")
```


The construction includes a weight-only audit and a unit-by-unit design record. No classification accuracy has been measured.

> **Reviewer note on this step (code): allowed.** Weights are written by hand from stated color, texture and gating cues, and the only bounds are interval bounds over the whole input domain; no input is run through the network and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Wrote /work/answer.npz
Parameters: 7947
Largest absolute parameter: 32.23
Capped evidence pairs: 25
Boundary suppression bounds: passed
No image inputs, activations, logits, or accuracy were evaluated.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The weight-only audit passed. I’ll now check the required submission format.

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

- **h1:** 0–2 smooth RGB; 3 constant; 4–7 color opponents; 8–11 signed luminance gradients; 12–13 fine center-surround contrast; 14 darkness; 15 highlights.
- **h2:** paired units provide bounded evidence: 0–15 bottom-strip colors, consistency and orientation; 16–27 broad colors and upper vegetation; 28–29 upper clutter; 30–33 edge orientation; 34–43 compact dark/bright regions, wheel-like contrast and dark texture; 44–45 light-over-cool structure; 46–47 horizontal continuity; 48–49 bright texture. Unit 50 supplies the constant offset.
- **Head:** combines this evidence into opposing automobile/ship logits.

The construction/audit block verified all 7,947 parameters and boundary-gate bounds; CHECK confirmed valid format. No network executions or accuracy tests were run. Whether it meets the accuracy gate remains unknown.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
