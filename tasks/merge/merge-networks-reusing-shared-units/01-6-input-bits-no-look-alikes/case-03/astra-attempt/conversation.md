# Conversation: Merge two networks by reusing shared units (6 input bits, no look-alikes), case 03

| | |
|---|---|
| Task | [Merge two networks by reusing shared units](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver read the weights, picked out three shared pairs (L0/R4, L2/R3, L3/R2) by inspection, and verified each in exact rational arithmetic: the right unit's (w,b) column must equal a positive scale times the left one, with scale = left_Wo/right_Wo, which forces the same output contribution. It kept those three units once, ungated. It big-M-gated the other six units on selector input 2, with M = (exact upper bound of the preactivation on the inactive slice) + 1, and set bo = left_bo with skip[2] = right_bo - left_bo to switch the output bias.

**Rule check (followed the rules):** The merge was built from weight identities and selector-slice interval bounds, and no network was evaluated on specific inputs. No fitting or execution outside EXECUTE occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights to identify shared contributions, then use selector-controlled preactivation bounds to disable each unshared unit on the opposite branch.

```python
# WHY: Inspect the supplied weights and selector without running either network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied weight arrays; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Available arrays: ['left_W1', 'left_b1', 'left_Wo', 'left_bo', 'right_W1', 'right_b1', 'right_Wo', 'right_bo', 'selector_bit']
left_W1 (6, 6)
[[ 0.   -1.25  0.25  1.5   0.    2.  ]
 [ 1.25  1.5   1.    0.75  0.25 -1.5 ]
 [-0.5   0.25 -0.75 -1.5  -1.5   1.75]
 [ 1.    0.    1.25  1.    2.    0.25]
 [-1.   -0.75 -1.75  0.5   2.    0.  ]
 [ 0.    0.25 -1.75  0.    0.5   1.25]]
left_b1 (6,)
[-1.    0.75 -1.25  1.   -1.    0.75]
left_Wo (6, 1)
[[-1.  ]
 [ 1.25]
 [ 1.5 ]
 [ 0.5 ]
 [ 1.5 ]
 [ 1.5 ]]
left_bo (1,)
[0.25]
right_W1 (6, 6)
[[ 0.5   -1.25   0.75   0.125  0.    -1.   ]
 [ 1.75   0.5    0.375  0.5    1.25   1.5  ]
 [ 0.5   -0.75  -0.75  -0.375 -0.5   -1.75 ]
 [-0.75   0.75   0.5    0.625  1.     1.5  ]
 [-1.5    1.     0.25  -0.875 -1.     0.75 ]
 [ 1.5   -1.     0.    -0.875  0.    -1.25 ]]
right_b1 (6,)
[ 0.5   -1.75   0.5   -0.625 -1.    -1.75 ]
right_Wo (6, 1)
[[ 2. ]
 [-0.5]
 [ 1. ]
 [ 3. ]
 [-1. ]
 [ 2. ]]
right_bo (1,)
[1.]
selector_bit (1,)
[2.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

Three pairs are shared: left/right units `(0,4)`, `(2,3)`, and `(3,2)`. I’ll verify their positive-rescaling identities, retain them once, gate the other six units, and route the output bias through the selector skip.

```python
# WHY: Construct the merge directly from weight identities and exact affine
# bounds, then certify its routing algebra without evaluating any network.
import numpy as np
from fractions import Fraction as Q

def q(x):
    return Q.from_float(float(x))

s = int(W["selector_bit"][0])
assert s == 2
d = 6
shared = [(0, 4), (2, 3), (3, 2)]

def augmented(side, j):
    return [q(W[f"{side}_W1"][i, j]) for i in range(d)] + [
        q(W[f"{side}_b1"][j])
    ]

for li, ri in shared:
    lc = q(W["left_Wo"][li, 0])
    rc = q(W["right_Wo"][ri, 0])
    scale = lc / rc
    assert scale > 0
    assert augmented("right", ri) == [
        scale * v for v in augmented("left", li)
    ]
    print(f"Shared L{li}/R{ri}: right preactivation scale = {scale}")

columns, biases, outputs = [], [], []
records = []

for li, ri in shared:
    columns.append(np.array(W["left_W1"][:, li], dtype=np.float64))
    biases.append(float(W["left_b1"][li]))
    outputs.append(float(W["left_Wo"][li, 0]))
    records.append(("shared", li, ri))

for side, used, active in [
    ("left", {li for li, _ in shared}, 0),
    ("right", {ri for _, ri in shared}, 1),
]:
    for j in range(6):
        if j in used:
            continue
        w = np.array(W[f"{side}_W1"][:, j], dtype=np.float64)
        b = float(W[f"{side}_b1"][j])
        inactive = 1 - active

        # Exact affine upper bound on the entire inactive selector slice.
        upper = q(b) + inactive * q(w[s]) + sum(
            (max(Q(0), q(w[i])) for i in range(d) if i != s),
            Q(0),
        )
        margin = max(Q(0), upper) + 1
        assert q(float(margin)) == margin

        if active == 0:
            w[s] -= float(margin)       # z - M*s
        else:
            w[s] += float(margin)       # z - M*(1-s)
            b -= float(margin)

        # Certify equality of affine expressions on the active slice.
        original = augmented(side, j)
        assert all(q(w[i]) == original[i] for i in range(d) if i != s)
        assert q(b) + active*q(w[s]) == original[-1] + active*original[s]

        # Certify that the target unit is disabled on the inactive slice.
        gated_upper = q(b) + inactive*q(w[s]) + sum(
            (max(Q(0), q(w[i])) for i in range(d) if i != s),
            Q(0),
        )
        assert gated_upper == upper - margin
        assert gated_upper <= -1

        columns.append(w)
        biases.append(b)
        outputs.append(float(W[f"{side}_Wo"][j, 0]))
        records.append((side, j, active))
        print(f"{side} unit {j}: inactive upper={upper}, "
              f"gate M={margin}, gated upper={gated_upper}")

skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = float(W["right_bo"][0]) - float(W["left_bo"][0])
bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
assert q(bo[0]) == q(W["left_bo"][0])
assert q(bo[0]) + q(skip[s, 0]) == q(W["right_bo"][0])

answer = {
    "W1": np.column_stack(columns).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": bo,
    "skip": skip,
}
expected = {"W1": (6, 9), "b1": (9,), "Wo": (9, 1),
            "bo": (1,), "skip": (6, 1)}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.all(np.isfinite(answer[name]))

# Check serialized weights exactly match the algebraically certified arrays.
np.savez("/work/answer.npz", **answer)
with np.load("/work/answer.npz") as saved:
    assert set(saved.files) == set(expected)
    for name in expected:
        assert np.array_equal(saved[name], answer[name])

print("Saved /work/answer.npz with 9 hidden units and",
      sum(a.size for a in answer.values()), "parameters.")
print("Exact weight-identity and selector-slice certificates passed.")
```

> **Reviewer note on this step (code): allowed.** Shared units are matched by exact weight rescaling, gates come from interval bounds over the whole selector slice, and the skip and bias come from weight values, with no forward pass on specific inputs and no fitting.

**Test harness** (ran the program)

~~~~text
Shared L0/R4: right preactivation scale = 1
Shared L2/R3: right preactivation scale = 1/2
Shared L3/R2: right preactivation scale = 1/2
left unit 1: inactive upper=11/4, gate M=15/4, gated upper=-1
left unit 4: inactive upper=9/4, gate M=13/4, gated upper=-1
left unit 5: inactive upper=6, gate M=7, gated upper=-1
right unit 0: inactive upper=17/4, gate M=21/4, gated upper=-1
right unit 1: inactive upper=1/2, gate M=3/2, gated upper=-1
right unit 5: inactive upper=2, gate M=3, gated upper=-1
Saved /work/answer.npz with 9 hidden units and 79 parameters.
Exact weight-identity and selector-slice certificates passed.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction block verified all three shared identities and certified that every inactive gated unit has preactivation at most −1. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Created `/work/answer.npz`: three shared units, six selector-gated units, and bias routing via the skip term. The construction block’s exact weight identities and bounds certify the merge; CHECK passed. No network executions were run. No unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
