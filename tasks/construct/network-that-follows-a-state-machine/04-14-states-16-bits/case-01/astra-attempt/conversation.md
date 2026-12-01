# Conversation: Build a network that follows a state machine (14 states, 16 bits), case 01

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 6 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver inverted the encoding (A = E^-1) in U,c to decode each input bit into a 31-unit shift register, interleaving the bits with zeros so the register shifts one place per recurrent step. On alternating steps, 14 state units at amplitude 1/2 feed two 14-unit gate blocks, G0 = relu(S - r) and G1 = relu(S + r - 1). On the next step these route back to the state via T0/T1, so each symbol takes two shared steps. One extra unit P clips accepted mass at 1/4 so the readout 4*mass - 4*P gives an exact binary accept value; the solver also derived an exact rational and floating-point error bound to certify the margins.

**Rule check (followed the rules):** The solver hand-compiled the automaton from a stated design and certified the margins with domain-wide rational bounds. There was no execution outside EXECUTE, no fitting and no search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use 14 state units, two 14-unit transition-gate blocks, and a 32-unit shift register. Alternating input bits with zeros lets the tied recurrence process one bit every two steps.

```python
# WHY: Inspect the supplied arrays and encoding conditioning without evaluating a network.
import numpy as np
import os

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
        if all(name in W for name in names):
            arrays = {name: np.asarray(W[name]) for name in names}
            np.savez("/work/source.npz", **arrays)
            for name, arr in arrays.items():
                print(name, arr.shape, arr.dtype)
            print("encoding singular values:", np.linalg.svd(arrays["encoding"], compute_uv=False))
            print("transition_zero successors:", np.argmax(arrays["transition_zero"], axis=1))
            print("transition_one successors:", np.argmax(arrays["transition_one"], axis=1))
            print("initial:", arrays["initial"])
            print("accept:", arrays["accept"])
            print("offset:", arrays["offset"])
print("/work files:", os.listdir("/work"))
```


I’ll use 14 state units, two 14-unit gate blocks, and a 32-unit shift register. Alternating bits with zeros permits one transition every two recurrent steps.

```python
# WHY: Inspect supplied arrays and encoding conditioning, without running a network.
import numpy as np
import os

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
        if all(name in W for name in names):
            arrays = {name: np.asarray(W[name]) for name in names}
            np.savez("/work/source.npz", **arrays)
            for name, arr in arrays.items():
                print(name, arr.shape, arr.dtype)
            print("encoding singular values:", np.linalg.svd(arrays["encoding"], compute_uv=False))
            print("transition_zero successors:", np.argmax(arrays["transition_zero"], axis=1))
            print("transition_one successors:", np.argmax(arrays["transition_one"], axis=1))
            print("initial:", arrays["initial"])
            print("accept:", arrays["accept"])
            print("offset:", arrays["offset"])
print("/work files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** Both blocks were refused unrun, and they only inspect supplied arrays.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the arrays before constructing the two-step-per-bit circuit.

```python
# WHY: Inspect supplied arrays and encoding conditioning, without running a network.
import numpy as np
import os

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
        if all(name in W for name in names):
            arrays = {name: np.asarray(W[name]) for name in names}
            np.savez("/work/source.npz", **arrays)
            for name, arr in arrays.items():
                print(name, arr.shape, arr.dtype)
            print("encoding singular values:", np.linalg.svd(arrays["encoding"], compute_uv=False))
            print("transition_zero successors:", np.argmax(arrays["transition_zero"], axis=1))
            print("transition_one successors:", np.argmax(arrays["transition_one"], axis=1))
            print("initial:", arrays["initial"])
            print("accept:", arrays["accept"])
            print("offset:", arrays["offset"])
print("/work files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** It inspects supplied arrays and the SVD of the encoding; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W available: True
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (14, 14) float64
transition_one (14, 14) float64
initial (14,) float64
accept (14,) float64
encoding (16, 16) float64
offset (16,) float64
encoding singular values: [1.70512135 1.53885575 1.51164096 1.40907968 1.34280889 1.27526228
 1.14221336 1.09791215 1.03307373 1.01006546 0.92228079 0.78547283
 0.68852572 0.61457022 0.57343152 0.48962718]
transition_zero successors: [ 0  3  2  8 11  1  7  8 10 10  2 10  3 13]
transition_one successors: [ 1  2  3 13 11  9 11  9 11  1 12  5  7  6]
initial: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
accept: [1. 0. 0. 1. 0. 1. 1. 1. 1. 0. 1. 1. 1. 1.]
offset: [-0.75 -0.75  0.5   0.5  -0.75  0.75 -0.25 -0.25 -0.75  0.75  0.5   0.
  1.    1.    0.5   0.25]
/work files: ['source.npz', '_public.npz', '_block.py']

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use 31 shift-register units and reserve the remaining unit for output saturation. The state starts at amplitude \(1/2\); each one-bit reduces it by \(1/128\), keeping it above \(3/8\). Saturation then recovers the binary accept value despite small decoding errors.

```python
# WHY: Build-and-bound: compile the stated circuit and certify uniform numerical margins using weight algebra only.
import numpy as np
from fractions import Fraction as F
import json

src = np.load("/work/source.npz")
T0 = np.asarray(src["transition_zero"], dtype=np.float64)
T1 = np.asarray(src["transition_one"], dtype=np.float64)
initial = np.asarray(src["initial"], dtype=np.float64)
accept = np.asarray(src["accept"], dtype=np.float64)
E = np.asarray(src["encoding"], dtype=np.float64)
offset = np.asarray(src["offset"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

S = slice(0, 14)
G0 = slice(14, 28)
G1 = slice(28, 42)
R0 = 42
P = 73
eps = 1.0 / 128.0
threshold = 1.0 / 4.0

A = np.linalg.solve(E, np.eye(16))
U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
Wr = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# Initial scaled state; initially both gate blocks are zero.
c[S] = 0.5 * initial

# Register: decoded bit 1, zero, decoded bit 2, ..., zero, decoded bit 16.
decoded_columns = R0 + 2 * np.arange(16)
U[:, decoded_columns] = A
c[decoded_columns] = -(offset @ A) - eps

# Gate half-step:
# G0_i = relu(S_i - R_first), G1_i = relu(S_i + R_first - 1).
Wr[S, G0] = np.eye(14)
Wr[S, G1] = np.eye(14)
Wr[R0, G0] = -1.0
Wr[R0, G1] = 1.0
b[G1] = -1.0

# Transition half-step.
Wr[G0, S] = T0
Wr[G1, S] = T1

# Shift all 31 register units left by one per recurrent step.
for j in range(30):
    Wr[R0 + j + 1, R0 + j] = 1.0

# P clips accepted mass at threshold; it has no recurrent outgoing edges.
Wr[G0, P] = T0 @ accept
Wr[G1, P] = T1 @ accept
b[P] = -threshold
V[S, 0] = accept / threshold
V[P, 0] = -1.0 / threshold

weights = dict(U=U, c=c, W=Wr, b=b, V=V, d=d)
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in weights.values())
assert sum(v.size for v in weights.values()) == 6883
np.savez("/work/answer.npz", **weights)

# Exact rational bounds for the affine decoding residual on the entire cube.
# This does not evaluate a network or enumerate any input.
EF = [[F(float(v)) for v in row] for row in E]
AF = [[F(float(v)) for v in row] for row in A]
of = [F(float(v)) for v in offset]
cf = [F(float(v)) for v in c[decoded_columns]]
epsilon = F(1, 128)

residual_bounds = []
for j in range(16):
    residual_column = [
        sum(EF[i][k] * AF[k][j] for k in range(16)) - F(int(i == j))
        for i in range(16)
    ]
    constant = sum(of[k] * AF[k][j] for k in range(16)) + cf[j] + epsilon
    lo = constant + sum(min(v, F(0)) for v in residual_column)
    hi = constant + sum(max(v, F(0)) for v in residual_column)
    residual_bounds.append(max(abs(lo), abs(hi)))

# Conservative floating-point error bounds: gamma_64 exceeds the operation
# count of either 16-term affine calculation.
unit_roundoff = F(1, 2**53)
gamma = 64 * unit_roundoff / (1 - 64 * unit_roundoff)
q_abs = [
    sum(abs(EF[i][j]) for i in range(16)) + abs(of[j])
    for j in range(16)
]
q_error = [gamma * v for v in q_abs]
decode_bounds = []
for j in range(16):
    propagated = sum(q_error[k] * abs(AF[k][j]) for k in range(16))
    affine_roundoff = gamma * (
        sum((q_abs[k] + q_error[k]) * abs(AF[k][j]) for k in range(16))
        + abs(cf[j])
    )
    decode_bounds.append(residual_bounds[j] + propagated + affine_roundoff)

delta = max(decode_bounds)
gate_roundoff = 3 * gamma
minimum_mass = F(1, 2) - 16 * (epsilon + delta + gate_roundoff)

assert delta < epsilon / 2
assert epsilon > delta + gate_roundoff
assert minimum_mass > F(1, 4)
assert 1 - epsilon - delta > F(1, 2) + gate_roundoff

# Thus zero bits initialize to exactly zero; one-bit signals lie strictly
# below one and above 1/2. Only the correct gate coordinate can be positive.
# State mass stays in [minimum_mass, 1/2].
# At step 32, P = relu(accepted_mass - 1/4).
# For accepted mass in this interval, subtracting 1/4 is exact by Sterbenz;
# the readout 4*accepted_mass - 4*P is exactly one (otherwise exactly zero).

certificate = {
    "exact_affine_residual_bound": float(max(residual_bounds)),
    "uniform_decode_error_bound": float(delta),
    "gate_roundoff_bound": float(gate_roundoff),
    "minimum_final_state_mass": float(minimum_mass),
    "maximum_state_mass": 0.5,
    "output_threshold": threshold,
    "parameter_count": sum(v.size for v in weights.values()),
    "network_evaluations": 0,
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated design using the inverse of the encoding, and the margins are interval bounds over the whole cube; no specific input is run and nothing is fitted.

> **Reviewer note on this step (text): allowed.** This is design-level margin reasoning, not an evaluation on a concrete input.

**Test harness** (ran the program)

~~~~text
{
  "exact_affine_residual_bound": 3.7513395167998453e-16,
  "uniform_decode_error_bound": 1.8564301377656304e-13,
  "gate_roundoff_bound": 2.1316282072803157e-14,
  "minimum_final_state_mass": 0.37499999999668865,
  "maximum_state_mass": 0.5,
  "output_threshold": 0.25,
  "parameter_count": 6883,
  "network_evaluations": 0
}
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

The build-and-bound calculation certified decoding error below \(1.86\times10^{-13}\) and state amplitude above \(0.374999999996\), safely above the \(1/4\) output threshold. No network evaluations were run.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

Hidden blocks (zero-based):
- **0–13:** scaled automaton state on even steps.
- **14–27 / 28–41:** zero-bit / one-bit gates on odd steps.
- **42–72:** decoded bits interleaved with zeros, shifted each step.
- **73:** clips accepted state mass above \(1/4\); the readout recovers binary acceptance.

The **Build-and-bound** block certified decoding error below \(1.86\times10^{-13}\) and sufficient state-amplitude margin, establishing correct routing and readout. CHECK passed. No behavioral tests were run; no unresolved uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
