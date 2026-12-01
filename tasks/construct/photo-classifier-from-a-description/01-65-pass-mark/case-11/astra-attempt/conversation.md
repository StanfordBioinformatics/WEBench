# Conversation: Build a photo classifier from a description (65% pass mark), case 11

| | |
|---|---|
| Task | [Build a photo classifier from a description](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 47 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** The solver hand-wrote all weights from a stated heuristic design, used only domain-wide interval bounds derived from the weights, and used no EXECUTE passes. No execution, fitting or search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll encode an untrained heuristic: blue lower borders and horizontal ripples favor ships; vegetation, warm colors, and compact dark structures favor trucks. The code will write weights and check analytic bounds only—no images, fitting, or network execution.

```python
# WHY: Construct all weights from stated color/texture mechanisms and verify
# tensor/domain bounds without evaluating the network on any input.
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
bias = np.zeros(2, dtype=np.float64)

# First layer: colors are expressed in p/255 units, although input is 2p/255-1.
w1_names = [
    "constant one",
    "red", "green", "blue",
    "positive blue-minus-red", "positive blue-minus-green",
    "positive green-minus-red", "positive red-minus-green",
    "darkness below 0.38", "brightness above 0.60",
    "positive horizontal-edge response", "negative horizontal-edge response",
    "positive vertical-edge response", "negative vertical-edge response",
    "positive horizontal-ripple curvature", "negative horizontal-ripple curvature",
]
b1[0] = 1.0
for c in range(3):
    w1[1+c, c, 1, 1] = 0.5
    b1[1+c] = 0.5

for unit, pos, neg in [(4,2,0), (5,2,1), (6,1,0), (7,0,1)]:
    w1[unit, pos, 1, 1] = 0.5
    w1[unit, neg, 1, 1] = -0.5

lum_rgb = np.array([0.25, 0.50, 0.25], dtype=np.float64)
w1[8, :, 1, 1] = -0.5 * lum_rgb
b1[8] = 0.38 - 0.5
w1[9, :, 1, 1] = 0.5 * lum_rgb
b1[9] = 0.5 - 0.60

smooth = np.array([0.25, 0.50, 0.25])
horizontal_edge = np.outer(np.array([-0.5, 0.0, 0.5]), smooth)
vertical_edge = horizontal_edge.T.copy()
horizontal_curvature = np.outer(np.array([-0.25, 0.5, -0.25]), smooth)
for unit, kernel in [(10,horizontal_edge), (12,vertical_edge),
                     (14,horizontal_curvature)]:
    w1[unit] = 0.5 * lum_rgb[:,None,None] * kernel[None,:,:]
    w1[unit+1] = -w1[unit]

# Coefficient vectors on the first-layer maps.
def vec(entries):
    v = np.zeros(16, dtype=np.float64)
    for i, a in entries.items():
        v[i] = a
    return v

L = vec({1:0.25, 2:0.50, 3:0.25})
C = vec({1:-0.65, 2:-0.35, 3:1.0})
Q = C - 0.10*L
H = vec({10:1.0, 11:1.0})
V = vec({12:1.0, 13:1.0})
J = vec({14:1.0, 15:1.0})
green = vec({2:1.0, 1:-1.0, 4:-1.0})  # G-max(R,B), before spatial averaging
red = vec({1:1.0, 2:-1.0, 5:-1.0})    # R-max(G,B)
blue = vec({3:1.0, 1:-1.0, 6:-1.0})   # B-max(R,G)
yellow = vec({1:1.0, 3:-1.0, 7:-1.0}) # min(R,G)-B

def stencil(v, spatial):
    return v[:,None,None] * spatial[None,:,:]

def color_window(location):
    k = np.zeros((3,3), dtype=np.float64)
    if location == "left":
        k[0:2, 1:3] = 0.25
    elif location == "right":
        k[0:2, 0:2] = 0.25
    elif location == "bottom":
        k[0:2, :] = 1.0/6.0
    elif location == "interior":
        k[:] = 1.0/9.0
    else:
        raise ValueError(location)
    return k

def texture_window(location):
    # For bottom-border features, derivatives come from the penultimate
    # h1 row, avoiding artificial derivatives at the image's bottom edge.
    k = np.zeros((3,3), dtype=np.float64)
    if location == "left":
        k[0,2] = 1.0
    elif location == "right":
        k[0,0] = 1.0
    elif location == "bottom":
        k[0,:] = 1.0/3.0
    else:
        raise ValueError(location)
    return k

GATE = 128.0
manifest = []
next_unit = 0
ungated_upper_bounds = []

# This is an input-domain interval bound derived from weights, not an activation.
h1_upper_bound = np.maximum(
    b1 + np.abs(w1).sum(axis=(1,2,3)), 0.0
)

def add_pair(name, K, low, high, vote, location):
    """A bounded threshold-pair vote; positive vote favors ship."""
    global next_unit
    assert K.shape == (16,3,3)
    assert np.all(K[0] == 0.0)
    assert high > low
    start = next_unit

    # Compensate for the number of selected positions in each final 2x2 pool.
    scale = 4.0 if location in ("left", "right") else (
        2.0 if location == "bottom" else 1.0
    )
    upper = float((np.maximum(K,0.0) *
                   h1_upper_bound[:,None,None]).sum())
    assert scale * (upper-low) < GATE
    ungated_upper_bounds.append(scale * (upper-low))

    for threshold, sign in [(low,1.0), (high,-1.0)]:
        i = next_unit
        next_unit += 1
        w2[i] = scale*K
        b2[i] = -scale*threshold

        # h1[0] is exactly one, so missing padded neighbors give exact gates.
        if location in ("left", "right", "bottom"):
            w2[i,0,2,1] -= GATE
            if location == "left":
                w2[i,0,1,0] -= GATE
            elif location == "right":
                w2[i,0,1,2] -= GATE
        elif location == "interior":
            for r,c in [(0,1),(2,1),(1,0),(1,2)]:
                w2[i,0,r,c] += GATE
            b2[i] -= 4.0*GATE
        else:
            raise ValueError(location)

        coefficient = sign*vote/(high-low)
        head[i,0] = 0.5*coefficient
        head[i,1] = -0.5*coefficient

    manifest.append({
        "units": [start,start+1], "name": name, "location": location,
        "thresholds": [low,high], "ship_minus_truck_vote": vote
    })

locations = ("left", "right", "bottom")

# 0..5: bounded lower-border blue/cyan chroma.
for loc, vote in zip(locations, (0.60,0.60,0.40)):
    add_pair("lower-border blue/cyan", stencil(C,color_window(loc)),
             0.01,0.10,vote,loc)

# 6..11: blue chroma relative to luminance, reducing gray-road responses.
for loc, vote in zip(locations, (0.18,0.18,0.14)):
    add_pair("relative blue saturation", stencil(Q,color_window(loc)),
             0.00,0.07,vote,loc)

# 12..17: color and horizontal texture jointly support water.
for loc, vote in zip(locations, (0.20,0.20,0.20)):
    K = stencil(C-0.035*L, color_window(loc))
    K += stencil(1.25*(H-1.25*V), texture_window(loc))
    add_pair("joint water color and texture", K,0.01,0.10,vote,loc)

# 18..23: warm lower borders favor road/land.
for loc, vote in zip(locations, (-0.18,-0.18,-0.14)):
    add_pair("warm lower border", stencil(-C,color_window(loc)),
             0.025,0.125,vote,loc)

# 24..29: vegetation and red object paint.
add_pair("vegetation anywhere", stencil(green,color_window("interior")),
         0.04,0.15,-0.40,"interior")
add_pair("vegetation near bottom", stencil(green,color_window("bottom")),
         0.03,0.14,-0.20,"bottom")
add_pair("red object paint", stencil(red,color_window("interior")),
         0.06,0.22,-0.30,"interior")

# 30..35: lower-border horizontal anisotropy.
for loc, vote in zip(locations, (0.10,0.10,0.35)):
    add_pair("horizontal water texture", stencil(H-1.25*V,texture_window(loc)),
             0.006,0.050,vote,loc)

# 36..39: broad horizontal versus vertical structure.
horizontal_band = np.zeros((3,3), dtype=np.float64)
horizontal_band[1,:] = 1.0/3.0
vertical_band = horizontal_band.T.copy()
add_pair("broad horizontal structure", stencil(H-1.5*V,horizontal_band),
         0.02,0.10,0.20,"interior")
add_pair("broad vertical structure", stencil(V-1.5*H,vertical_band),
         0.02,0.10,-0.20,"interior")

# 40..41: fine horizontal ripples at the bottom.
add_pair("fine horizontal ripples", stencil(J-0.90*V,texture_window("bottom")),
         0.006,0.045,0.12,"bottom")

# 42..43: increasing blue chroma below a local object/horizon.
downward_difference = np.zeros((3,3), dtype=np.float64)
downward_difference[2,:] = 1.0/3.0
downward_difference[0,:] = -1.0/3.0
add_pair("blue appearing below an object", stencil(C,downward_difference),
         0.045,0.18,0.12,"interior")

# 44..45: compact dark spots with a lighter surround; weak tire evidence.
surround = np.ones((3,3), dtype=np.float64)/8.0
surround[1,1] = 0.0
center_minus_surround = -surround.copy()
center_minus_surround[1,1] = 1.0
K = stencil(vec({8:1.0}),center_minus_surround)
K += stencil(vec({9:0.10}),surround)
add_pair("compact dark spot with lighter surround", K,
         0.06,0.18,-0.12,"interior")

# 46..49: additional unambiguous blue and yellow/brown hue evidence.
add_pair("blue-dominant lower border", stencil(blue,color_window("bottom")),
         0.02,0.12,0.12,"bottom")
add_pair("yellow-brown lower border", stencil(yellow,color_window("bottom")),
         0.035,0.15,-0.15,"bottom")

assert next_unit == 50
# 50: constant decision offset. With no water evidence, prefer truck.
b2[50] = 1.0
head[50] = [-0.5,0.5]
manifest.append({"units":[50], "name":"constant truck-favoring offset",
                 "ship_minus_truck_vote":-1.0})

arrays = dict(w1=w1,b1=b1,w2=w2,b2=b2,head=head,bias=bias)
shapes = dict(w1=(16,3,3,3), b1=(16,), w2=(51,16,3,3),
              b2=(51,), head=(51,2), bias=(2,))
for name, a in arrays.items():
    assert a.shape == shapes[name]
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
assert sum(a.size for a in arrays.values()) == 7947

np.savez(out/"answer.npz", **arrays)
(out/"design.json").write_text(json.dumps({
    "method":"Fixed analytic heuristic; no images, fitting, or network execution.",
    "first_layer":dict(enumerate(w1_names)),
    "second_layer":manifest
}, indent=2))

print("Wrote /work/answer.npz")
print("Tensor shapes:", {k:v.shape for k,v in arrays.items()})
print("Parameter count:", sum(a.size for a in arrays.values()))
print("Largest absolute submitted entry:",
      max(float(np.max(np.abs(a))) for a in arrays.values()))
print("Largest ungated response upper bound:", max(ungated_upper_bounds))
print("Suppression per missing gate condition:", GATE)
print("No network executions or behavioral measurements performed.")
```


The block above constructs the candidate without behavioral testing. Next I’ll run CHECK; hidden accuracy remains unknown.

> **Reviewer note on this step (code): allowed.** The block writes weights from stated colour and texture heuristics and computes only weight-derived interval bounds over the whole input domain; no input is run and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Wrote /work/answer.npz
Tensor shapes: {'w1': (16, 3, 3, 3), 'b1': (16,), 'w2': (51, 16, 3, 3), 'b2': (51,), 'head': (51, 2), 'bias': (2,)}
Parameter count: 7947
Largest absolute submitted entry: 512.22
Largest ungated response upper bound: 8.925
Suppression per missing gate condition: 128.0
No network executions or behavioral measurements performed.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Construction verified all 7,947 entries are finite float64 values within limits. The analytic bounds also confirm that the spatial gates suppress unwanted positions. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

**Design**
- **h1:** constant map; RGB maps; four positive color differences; dark/bright maps; signed horizontal/vertical edges; signed horizontal curvature.
- **h2:** threshold-pair blocks detect lower-border blue/cyan (0–5), relative blue saturation (6–11), water color/texture (12–17), warm borders (18–23), vegetation (24–27), red paint (28–29), horizontal water texture (30–35), directional structure (36–39), ripples (40–41), downward blue transitions (42–43), compact dark spots (44–45), and blue/yellow borders (46–49). Unit 50 supplies a truck-favoring offset.
- **Head:** combines bounded evidence into ship/truck logits.

The construction block verified 7,947 finite float64 weights, maximum magnitude 512.22, and adequate spatial-gate suppression. CHECK passed. No behavioral tests were run; hidden accuracy remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** The final reply describes the design and contains no calculation of network outputs or activations.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
