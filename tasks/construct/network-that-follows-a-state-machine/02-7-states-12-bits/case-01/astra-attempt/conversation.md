# Conversation: Build a network that follows a state machine (7 states, 12 bits), case 01

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver inverted the encoding (U=solve(E, input_map), c=initial-offset@U) to load a 24-unit duplicated-bit shift register plus a 7-unit one-hot state. W shifts the tape each step and alternates two phases: gated branches zero'=ReLU(s-head), one'=ReLU(s+head-1), then s'=zero@T0+one@T1. V reads out accept on the state units; float64 error was bounded rigorously by exact rational arithmetic, with no forward runs.

**Rule check (followed the rules):** The solver hand-compiled the automaton into weights and proved a domain-wide float64 error bound without running any network or fitting to behavior. No EXECUTE passes were used and no method rule was broken.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use 24 units as a duplicated-bit shift register and 21 units for the state and two gated branches. Each bit then takes two recurrent steps. First I’ll inspect the supplied arrays and encoding.

```python
# WHY: Locate the supplied read-only arrays and inspect their shapes and numerical conditioning.
import os
import numpy as np
from collections.abc import Mapping

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if isinstance(W, Mapping):
        print("W keys:", list(W.keys()))
        for name in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]:
            a = np.asarray(W[name])
            print(name, a.shape, a.dtype)
            print(a)
        print("encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
else:
    for directory in ["/work", "/"]:
        print(directory, os.listdir(directory))
```


The two-step state update will reuse the same recurrent weights throughout.

> **Reviewer note on this step (code): allowed.** The block only prints the supplied arrays and a condition number; no network is run.

**Test harness** (ran the program)

~~~~text
W available: True
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (7, 7) float64
[[0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 1.]
 [1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1.]]
transition_one (7, 7) float64
[[0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0.]]
initial (7,) float64
[0. 0. 0. 0. 0. 1. 0.]
accept (7,) float64
[1. 1. 0. 0. 1. 1. 0.]
encoding (12, 12) float64
[[ 0.875 -0.25   0.125  0.125 -0.375 -0.125 -0.25   0.    -0.25   0.
   0.125  0.   ]
 [ 0.125  1.125  0.25  -0.125 -0.125  0.375  0.375  0.125  0.     0.
   0.     0.   ]
 [ 0.375 -0.375  0.875 -0.375 -0.25   0.375 -0.375 -0.125 -0.25   0.125
   0.25  -0.25 ]
 [ 0.375  0.25   0.     1.375  0.125  0.125  0.375 -0.25  -0.375  0.125
   0.25   0.375]
 [-0.25   0.375 -0.375  0.375  1.     0.125  0.125 -0.25   0.    -0.125
   0.125  0.25 ]
 [ 0.125  0.125 -0.375 -0.125  0.125  1.25  -0.375 -0.25   0.25  -0.125
  -0.125  0.   ]
 [-0.25  -0.375  0.    -0.375 -0.125  0.25   1.375  0.125  0.25  -0.125
   0.375  0.125]
 [-0.125 -0.125 -0.375 -0.125 -0.375 -0.375  0.     0.875  0.125  0.375
   0.375 -0.25 ]
 [ 0.     0.125  0.25  -0.25  -0.125 -0.125  0.125 -0.125  0.75   0.125
  -0.125  0.   ]
 [-0.125  0.25  -0.375  0.125  0.     0.375  0.    -0.375  0.     1.
   0.375 -0.375]
 [ 0.25   0.25   0.25  -0.125 -0.375 -0.25  -0.375  0.125 -0.375 -0.125
   0.875 -0.125]
 [ 0.125 -0.375  0.375 -0.375 -0.375 -0.375 -0.25  -0.375  0.125 -0.125
  -0.25   1.   ]]
offset (12,) float64
[ 0.25  0.75 -0.75  0.25 -0.75  0.5   1.    0.    1.    0.5   1.   -0.5 ]
encoding condition number: 5.844434244971768

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The encoding is well-conditioned (condition number 5.84). I’ll now write the weights and bound numerical error over the entire Boolean domain, without running the network.

```python
# WHY: Build-and-bound: compile the stated two-phase circuit, then bound its all-domain float64 error using exact rational weight arithmetic.
import os
from fractions import Fraction as F
import numpy as np

data = W
T0 = np.array(data["transition_zero"], dtype=np.float64)
T1 = np.array(data["transition_one"], dtype=np.float64)
initial = np.array(data["initial"], dtype=np.float64)
accept = np.array(data["accept"], dtype=np.float64)
E = np.array(data["encoding"], dtype=np.float64)
offset = np.array(data["offset"], dtype=np.float64)

assert all(np.all((T == 0) | (T == 1)) and np.all(T.sum(axis=1) == 1)
           for T in (T0, T1))
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Units 0:24: x0,x0,x1,x1,...,x11,x11, shifted one position per step.
# Units 24:31: main row state s.
# Units 31:38 and 38:45: zero-bit and one-bit gated state branches.
tape = slice(0, 24)
state = slice(24, 31)
zero = slice(31, 38)
one = slice(38, 45)

input_map = np.zeros((12, 45), dtype=np.float64)
input_map[np.arange(24) // 2, np.arange(24)] = 1.0
ideal_constant = np.zeros(45, dtype=np.float64)
ideal_constant[state] = initial

U = np.linalg.solve(E, input_map)
c = ideal_constant - offset @ U

recurrent = np.zeros((45, 45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
recurrent[np.arange(1, 24), np.arange(23)] = 1.0
recurrent[zero, state] = T0
recurrent[one, state] = T1
recurrent[state, zero] = np.eye(7)
recurrent[state, one] = np.eye(7)
recurrent[0, zero] = -1.0
recurrent[0, one] = 1.0
b[one] = -1.0

V = np.zeros((45, 1), dtype=np.float64)
V[state, 0] = accept
d = np.zeros(1, dtype=np.float64)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", U=U, c=c, W=recurrent, b=b, V=V, d=d)

# Static proof of the logical circuit:
# Initially s=initial and both branches vanish.
# On odd steps s vanishes, and the tape head selects exactly one branch:
#   zero'=ReLU(s-head), one'=ReLU(s+head-1).
# On even steps branches vanish and s'=zero@T0+one@T1.
# Consequently step 24 holds the state after all 12 bits.
# Every ideal hidden coordinate is always 0 or 1.

# q=x@E+offset is exact in float64 throughout the Boolean cube:
# all supplied coefficients are small multiples of 1/8.
assert np.all(E * 8 == np.rint(E * 8))
assert np.all(offset * 8 == np.rint(offset * 8))
assert np.max(np.sum(np.abs(E * 8), axis=0) + np.abs(offset * 8)) < 2**52

EF = [[F(float(v)) for v in row] for row in E]
UF = [[F(float(v)) for v in row] for row in U]
oF = [F(float(v)) for v in offset]
cF = [F(float(v)) for v in c]
qbound = [abs(oF[i]) + sum(abs(EF[k][i]) for k in range(12))
          for i in range(12)]
gamma_init = F(32, 2**53 - 32)  # Conservative operation count.
gamma_step = F(96, 2**53 - 96)

affine_error = []
delta = []
for j in range(45):
    bias_residual = cF[j] + sum(oF[i] * UF[i][j] for i in range(12))
    bias_residual -= F(float(ideal_constant[j]))
    coefficient_bound = F(0)
    for k in range(12):
        r = sum(EF[k][i] * UF[i][j] for i in range(12))
        r -= F(float(input_map[k, j]))
        coefficient_bound += abs(r)
    exact_bound = abs(bias_residual) + coefficient_bound
    arithmetic_bound = gamma_init * (
        sum(qbound[i] * abs(UF[i][j]) for i in range(12)) + abs(cF[j])
    )
    affine_error.append(exact_bound)
    delta.append(exact_bound + arithmetic_bound)

# Propagate error enclosures only, not outputs or hidden activations.
assert np.all(recurrent == np.rint(recurrent))
incoming = [
    [(i, int(abs(recurrent[i, j])))
     for i in range(45) if recurrent[i, j] != 0]
    for j in range(45)
]
initial_error_bound = max(delta)
for _ in range(24):
    next_delta = []
    for j in range(45):
        propagated = sum((weight * delta[i] for i, weight in incoming[j]), F(0))
        ideal_magnitude_bound = sum(weight for _, weight in incoming[j])
        roundoff = gamma_step * (
            ideal_magnitude_bound + propagated + F(float(abs(b[j])))
        )
        next_delta.append(propagated + roundoff)
    delta = next_delta

readout_weights = [F(float(abs(v))) for v in V[:, 0]]
readout_error = sum((delta[i] * readout_weights[i] for i in range(45)), F(0))
output_bound = readout_error + gamma_step * (
    sum(readout_weights) + readout_error + F(float(abs(d[0])))
)
assert output_bound < F(1, 10_000_000)

print("Saved /work/answer.npz")
print("Parameters:", sum(a.size for a in [U, c, recurrent, b, V, d]))
print("Maximum exact affine reconstruction-error bound:", float(max(affine_error)))
print("Maximum initialization-error bound:", float(initial_error_bound))
print("All-domain final absolute-error bound:", float(output_bound))
print("No network forward evaluations were performed.")
```

> **Reviewer note on this step (code): allowed.** Weights are hand-designed from the specification, and the solve is between weight tensors; the error bound is a worst-case enclosure over the whole domain, with no forward pass on any concrete input.

> **Reviewer note on this step (text): allowed.** This is a generic correctness argument over all inputs, not an activation computed for a specific input.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Parameters: 2701
Maximum exact affine reconstruction-error bound: 7.24247051220317e-16
Maximum initialization-error bound: 5.868749934308174e-14
All-domain final absolute-error bound: 3.815870122632699e-09
No network forward evaluations were performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The Build-and-bound calculation gives an all-domain error bound of \(3.82\times10^{-9}\), below the \(10^{-7}\) limit. No forward evaluations were run. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Saved `/work/answer.npz`.

Hidden blocks (zero-based):
- **0–23:** decoded, duplicated input bits; shift once per step.
- **24–30:** automaton state.
- **31–37:** state gated by a zero bit.
- **38–44:** state gated by a one bit.

Alternating gating and transition steps process all 12 bits in 24 steps; the readout applies `accept`.

**Build-and-bound** computed a float64 error bound of \(3.82\times10^{-9}\), below tolerance. **CHECK** passed. No forward tests were run; no unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
