# Conversation: Build a network that follows a state machine (7 states, 12 bits), case 05

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver inverted the encoding matrix (U = E^-1, c = -offset·E^-1) to recover the 12 input bits. It stored them in two alternating 12-unit banks that act as a shift register. Each symbol takes two recurrent steps: first gated units G0 = ReLU(S - bit) and G1 = ReLU(S + bit - 1) form state-AND-bit products, then S' = G0·T0 + G1·T1 combines them (OR/copy), and the readout applies accept to S after 24 steps.

**Rule check (followed the rules):** The solver built the circuit analytically from the supplied program and inverted the encoding using weights only. It certified error with domain-wide interval bounds, ran no forward passes and fitted nothing.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use two 12-unit shift-register banks and 21 automaton units. Two recurrent steps will consume each bit: one selects the transition branch, and the next updates the state.

```python
# WHY: Inspect the supplied program and affine encoding to construct weights analytically.
import numpy as np
from pathlib import Path

print("W type:", type(W).__name__)
print("W keys:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
data = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
for name, a in data.items():
    print(name, "shape:", a.shape)
    print(a)
print("encoding condition number:", np.linalg.cond(data["encoding"]))
np.savez("/work/program_copy.npz", **data)
```

> **Reviewer note on this step (code): allowed.** The block only prints and copies the supplied arrays and computes a condition number, with no network evaluation.

**Test harness** (ran the program)

~~~~text
W type: dict
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape: (7, 7)
[[0. 0. 1. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1.]
 [1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0.]]
transition_one shape: (7, 7)
[[0. 0. 0. 0. 0. 1. 0.]
 [1. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0.]]
initial shape: (7,)
[0. 0. 1. 0. 0. 0. 0.]
accept shape: (7,)
[0. 1. 0. 1. 0. 0. 1.]
encoding shape: (12, 12)
[[ 1.125 -0.25  -0.375  0.125  0.     0.     0.    -0.375 -0.125 -0.375
  -0.125  0.   ]
 [-0.375  1.    -0.375 -0.375 -0.375  0.25   0.375  0.125  0.375 -0.375
  -0.125  0.25 ]
 [-0.25   0.375  1.125 -0.25   0.375 -0.25  -0.125 -0.25   0.25   0.375
  -0.375 -0.25 ]
 [-0.125 -0.125  0.     1.25   0.375 -0.25  -0.125  0.25  -0.125 -0.375
   0.25   0.125]
 [ 0.125  0.25  -0.25   0.25   0.875  0.25   0.25  -0.25   0.    -0.375
   0.375  0.   ]
 [ 0.375 -0.25  -0.25   0.    -0.25   0.875 -0.25  -0.25  -0.25   0.
  -0.375  0.25 ]
 [ 0.25  -0.25  -0.125  0.25  -0.125 -0.375  0.625  0.    -0.375 -0.25
  -0.125  0.25 ]
 [ 0.     0.     0.    -0.125  0.375 -0.25  -0.25   1.    -0.125 -0.25
   0.125 -0.375]
 [ 0.     0.375 -0.125 -0.375  0.375  0.375  0.375  0.25   1.125 -0.25
   0.     0.125]
 [ 0.125  0.     0.     0.125  0.25  -0.25  -0.125 -0.125  0.375  1.125
   0.     0.   ]
 [ 0.25   0.25   0.125  0.375 -0.375  0.125  0.25   0.375  0.125 -0.125
   1.125 -0.125]
 [ 0.    -0.125  0.375  0.     0.375 -0.125 -0.375 -0.25  -0.375 -0.375
   0.375  0.875]]
offset shape: (12,)
[ 0.75  0.    0.    0.25  0.   -0.5   0.    1.   -0.75  0.75  0.   -0.5 ]
encoding condition number: 4.897771428205268

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The two-step invariant needs no clock unit: state and branch blocks alternate between active and zero. I’ll write this circuit and certify its numerical error over the whole Boolean domain using bounds, without evaluating individual inputs.

```python
# WHY: Construct the stated two-step automaton circuit and propagate exact-rational
# uniform error bounds over the entire domain; this does not run the network.
import numpy as np
from fractions import Fraction as F
import json

p = np.load("/work/program_copy.npz")
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
E, offset = p["encoding"], p["offset"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

A = np.arange(0, 12)
B = np.arange(12, 24)
S = np.arange(24, 31)
G0 = np.arange(31, 38)
G1 = np.arange(38, 45)

U = np.zeros((12, 45), dtype=np.float64)
c = np.zeros(45, dtype=np.float64)
R = np.zeros((45, 45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
V = np.zeros((45, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

D = np.linalg.solve(E, np.eye(12))
U[:, A] = D
c[A] = -(offset @ D)
c[S] = initial

# A' = B; B' = left_shift(A), with zero appended.
R[B, A] = 1
R[A[1:], B[:-1]] = 1

# S' = G0 T0 + G1 T1.
R[np.ix_(G0, S)] = T0
R[np.ix_(G1, S)] = T1

# G0' = ReLU(S - A[0]); G1' = ReLU(S + A[0] - 1).
R[S, G0] = 1
R[S, G1] = 1
R[A[0], G0] = -1
R[A[0], G1] = 1
b[G1] = -1
V[S, 0] = accept

# The supplied encoding is dyadic. Its arithmetic on Boolean inputs is exact:
# every partial sum is a multiple of 1/8 with a small integer numerator.
assert np.all(E * 8 == np.rint(E * 8))
assert np.all(offset * 8 == np.rint(offset * 8))
for j in range(12):
    numerator_bound = sum(abs(int(E[i, j] * 8)) for i in range(12))
    numerator_bound += abs(int(offset[j] * 8))
    assert numerator_bound < 2**53

Ef = [[F(float(E[i, j])) for j in range(12)] for i in range(12)]
Df = [[F(float(D[i, j])) for j in range(12)] for i in range(12)]
of = [F(float(v)) for v in offset]
cf = [F(float(c[j])) for j in A]

# Exact interval magnitudes for each encoded coordinate over the whole cube.
q_magnitude = []
for j in range(12):
    lower = of[j] + sum((min(Ef[i][j], F(0)) for i in range(12)), F(0))
    upper = of[j] + sum((max(Ef[i][j], F(0)) for i in range(12)), F(0))
    q_magnitude.append(max(abs(lower), abs(upper)))

# A conservative 128-operation IEEE float64 rounding margin per affine layer.
gamma = F(128, 2**53 - 128)
error_bounds = [F(0) for _ in range(45)]
residual_bounds = []

for j in range(12):
    linear_residual = F(0)
    for i in range(12):
        entry = sum((Ef[i][k] * Df[k][j] for k in range(12)), F(0))
        entry -= int(i == j)
        linear_residual += abs(entry)
    constant_residual = sum((of[k] * Df[k][j] for k in range(12)), F(0)) + cf[j]
    residual = linear_residual + abs(constant_residual)
    magnitude = sum((q_magnitude[k] * abs(Df[k][j]) for k in range(12)), F(0))
    magnitude += abs(cf[j])
    error_bounds[j] = residual + gamma * magnitude
    residual_bounds.append(residual)

initial_bound = max(error_bounds)

# In the ideal circuit every hidden coordinate is in [0,1].
# ReLU is 1-Lipschitz. Propagate only uniform errors and magnitude bounds,
# never activations or outputs for a particular input.
assert np.all(np.isin(R, [-1.0, 0.0, 1.0]))
sources = [np.flatnonzero(R[:, j]).tolist() for j in range(45)]
for _ in range(24):
    next_bounds = []
    for j in range(45):
        propagated = sum((error_bounds[i] for i in sources[j]), F(0))
        magnitude = F(len(sources[j])) + propagated + F(float(abs(b[j])))
        next_bounds.append(propagated + gamma * magnitude)
    error_bounds = next_bounds

output_sources = np.flatnonzero(V[:, 0]).tolist()
assert np.all(np.isin(V, [0.0, 1.0]))
propagated_output = sum((error_bounds[i] for i in output_sources), F(0))
output_bound = propagated_output + gamma * (len(output_sources) + propagated_output)
assert output_bound < F(1, 10**7)

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)
report = {
    "construction": "two-step shift-register and DFA branch circuit",
    "initial_uniform_error_bound": float(initial_bound),
    "final_uniform_output_error_bound": float(output_bound),
    "bound_is_below_1e-7": True,
    "network_evaluations": 0,
}
with open("/work/certificate.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Tensor shapes:", {k: v.shape for k, v in dict(U=U, c=c, W=R, b=b, V=V, d=d).items()})
print("Parameter count:", sum(a.size for a in (U, c, R, b, V, d)))
```

> **Reviewer note on this step (code): allowed.** Weights are written analytically from a stated shift-register/DFA design, and the error certificate uses uniform interval bounds over the whole cube, never activations for a specific input.

**Test harness** (ran the program)

~~~~text
{
  "construction": "two-step shift-register and DFA branch circuit",
  "initial_uniform_error_bound": 1.446828466331805e-13,
  "final_uniform_output_error_bound": 5.269643053563173e-09,
  "bound_is_below_1e-7": true,
  "network_evaluations": 0
}
Tensor shapes: {'U': (12, 45), 'c': (45,), 'W': (45, 45), 'b': (45,), 'V': (45, 1), 'd': (1,)}
Parameter count: 2701

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction block certified a uniform output-error bound of \(5.27\times10^{-9}\), below the \(10^{-7}\) limit. No network evaluations were used. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Hidden blocks (zero-based):
- **0–11:** remaining input bits.
- **12–23:** shifted-bit buffer.
- **24–30:** automaton state, active on even steps.
- **31–37:** zero-bit-gated state.
- **38–44:** one-bit-gated state.

Initialization reverses the encoding. Each two recurrent steps consumes one bit; the readout applies `accept` after all 12 bits.

The construction/bounds block certified error ≤ \(5.27\times10^{-9}\) across the domain. CHECK passed. No behavioral tests were run; no unresolved uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
