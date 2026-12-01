# Conversation: Build a network that follows a state machine (10 states, 14 bits), case 05

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 1 of 50 |
| Thinking time | 6 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** U and c apply the inverse of the encoding (decoder = E^-1, c = -offset·E^-1) to load the 14 decoded bits into even slots of a 28-unit shift register, with the state block initialised to `initial`. W shifts the register every step and alternates two phases per bit. First, gate units compute z = ReLU(s - 2 r0) and o = ReLU(s + 2 r0 - 2), which are state-AND-bit products. Second, they combine as s' = z T0 + o T1, and V reads out the accept value.

**Rule check (followed the rules):** Weights were compiled analytically from the stated design, with a domain-wide error bound and no forward passes outside EXECUTE. The diagnostic EXECUTE run was used only for verification, not fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the supplied arrays, then construct a clocked transition circuit directly from them without fitting examples.

```python
# WHY: Inspect the supplied program and input encoding; this does not run a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
print("work files:", [p.name for p in Path("/work").iterdir()])
```


I’ll inspect the supplied arrays, then construct the circuit directly from them without fitting examples.

```python
# WHY: Inspect the supplied program and encoding without running a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
print("work files:", [p.name for p in Path("/work").iterdir()])
```

> **Reviewer note on this step (code): allowed.** The harness did not run this block because the reply held two blocks, and its content only inspects the supplied arrays.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the supplied arrays without running a network.

```python
# WHY: Inspect the supplied program and encoding to design an exact circuit.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
print("work files:", [p.name for p in Path("/work").iterdir()])
```

> **Reviewer note on this step (code): allowed.** It only reads the supplied arrays and computes a norm-based statistic, with no network evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (10, 10) float64
[[0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]]
transition_one (10, 10) float64
[[1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]]
initial (10,) float64
[0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
accept (10,) float64
[0. 0. 0. 1. 1. 0. 1. 1. 0. 0.]
encoding (14, 14) float64
[[ 1.125  -0.0625 -0.0625 -0.125  -0.0625  0.125   0.125   0.      0.0625
   0.125   0.125   0.     -0.0625 -0.125 ]
 [ 0.      0.9375  0.1875  0.1875  0.0625  0.1875  0.1875  0.      0.0625
   0.125   0.1875  0.0625 -0.1875 -0.125 ]
 [-0.0625  0.125   0.8125  0.125  -0.0625  0.1875  0.1875  0.1875  0.125
  -0.1875 -0.125   0.1875  0.0625  0.1875]
 [ 0.0625  0.1875  0.0625  1.125  -0.125   0.0625 -0.0625  0.125  -0.125
  -0.0625 -0.1875  0.125   0.125  -0.125 ]
 [ 0.0625  0.      0.      0.125   1.125   0.0625  0.      0.1875  0.125
  -0.0625 -0.1875 -0.125  -0.125   0.125 ]
 [ 0.125  -0.1875  0.0625  0.125  -0.0625  1.1875  0.0625  0.125   0.0625
   0.0625 -0.125   0.1875  0.125   0.125 ]
 [ 0.1875 -0.125  -0.1875 -0.125  -0.0625  0.      0.8125 -0.125  -0.1875
   0.0625 -0.1875  0.1875 -0.125   0.    ]
 [ 0.1875  0.125   0.1875  0.      0.125   0.1875 -0.0625  0.875   0.
  -0.125   0.125   0.     -0.125   0.    ]
 [ 0.125  -0.0625  0.1875 -0.0625  0.1875 -0.125   0.1875  0.0625  0.875
  -0.0625  0.     -0.1875  0.1875 -0.125 ]
 [-0.0625  0.0625  0.     -0.1875 -0.0625 -0.0625 -0.1875  0.125   0.125
   1.      0.     -0.0625  0.      0.    ]
 [ 0.125   0.125  -0.125   0.125   0.0625 -0.1875 -0.125  -0.0625 -0.1875
   0.1875  1.125  -0.125   0.1875 -0.1875]
 [ 0.1875  0.125   0.0625  0.1875 -0.1875  0.1875  0.1875 -0.125  -0.125
   0.125   0.125   0.9375  0.0625  0.125 ]
 [-0.1875 -0.125  -0.1875  0.1875 -0.125  -0.1875  0.125   0.      0.
   0.125   0.0625 -0.1875  1.125   0.0625]
 [ 0.1875 -0.1875 -0.125   0.0625  0.0625 -0.1875  0.125   0.0625  0.125
   0.0625 -0.0625 -0.0625  0.1875  1.0625]]
offset (14,) float64
[-0.75  0.5   0.5   0.5   0.5  -1.   -0.5   0.    0.25 -0.75 -0.5  -0.5
 -0.25 -0.25]
encoding condition number: 3.6353663321704386
work files: ['_public.npz', '_block.py']

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use 28 interleaved bit-register units, 10 state units, and two 10-unit transition gates. Each bit takes two recurrent steps: select a gate, then apply its transition matrix. A gate scale of 2 provides numerical margin.

```python
# WHY: Compile the stated two-step circuit directly from the program, then
# certify a uniform floating-point error bound without evaluating any input.
import numpy as np
from fractions import Fraction as F
import json

T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
initial = np.asarray(W["initial"])
accept = np.asarray(W["accept"])
E = np.asarray(W["encoding"])
offset = np.asarray(W["offset"])

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Hidden layout: r[0:28], s[28:38], z[38:48], o[48:58].
U = np.zeros((14, 58), dtype=np.float64)
c = np.zeros(58, dtype=np.float64)
R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
V = np.zeros((58, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

decoder = np.linalg.solve(E, np.eye(14))
bit_slots = np.arange(0, 28, 2)
U[:, bit_slots] = decoder
c[bit_slots] = -offset @ decoder
c[28:38] = initial

# r'_j = r_{j+1}; the last register becomes zero.
for j in range(27):
    R[j + 1, j] = 1.0

# s' = z T0 + o T1.
R[38:48, 28:38] = T0
R[48:58, 28:38] = T1

# z' = ReLU(s - 2 r_0), o' = ReLU(s + 2 r_0 - 2).
R[28:38, 38:48] = np.eye(10)
R[28:38, 48:58] = np.eye(10)
R[0, 38:48] = -2.0
R[0, 48:58] = 2.0
b[48:58] = -2.0
V[28:38, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational analysis of the stored float64 decoder coefficients.
rat = lambda x: F(float(x))
Er = [[rat(E[i, k]) for k in range(14)] for i in range(14)]
offr = [rat(v) for v in offset]
Dr = [[rat(decoder[k, j]) for j in range(14)] for k in range(14)]
qbound = []
for k in range(14):
    lo = offr[k] + sum(min(F(0), Er[i][k]) for i in range(14))
    hi = offr[k] + sum(max(F(0), Er[i][k]) for i in range(14))
    qbound.append(max(abs(lo), abs(hi)))

# The supplied E and offset are dyadic, and q is computed exactly on the cube.
assert np.all(E * 16 == np.rint(E * 16))
assert np.all(offset * 16 == np.rint(offset * 16))
assert max(qbound) < 16

unit_roundoff = F(1, 2**53)
gamma = 120 * unit_roundoff / (1 - 120 * unit_roundoff)
affine_errors = []
register_errors = []
for j in range(14):
    residuals = [
        sum(Er[i][k] * Dr[k][j] for k in range(14)) - int(i == j)
        for i in range(14)
    ]
    constant_residual = (
        sum(offr[k] * Dr[k][j] for k in range(14))
        + rat(c[2*j])
    )
    affine_error = sum(abs(v) for v in residuals) + abs(constant_residual)
    magnitude_bound = (
        sum(qbound[k] * abs(Dr[k][j]) for k in range(14))
        + abs(rat(c[2*j]))
    )
    affine_errors.append(affine_error)
    register_errors.append(affine_error + gamma * magnitude_bound)

eta = max(register_errors)
assert eta < F(1, 10**7)

# For each symbol, the incorrect branch remains strictly inactive.
# The selected gate contributes at most 20*eta + 10*rho in L1 error.
# Row-stochastic transition matrices do not increase exact L1 error.
rho = 6 * gamma
delta = 20 * eta + 10 * rho
state_error = F(0)
for _ in range(14):
    assert state_error + 2*eta < 1
    assert state_error + 2*eta + rho < 1
    state_error = (1 + gamma) * (state_error + delta) + gamma
    assert state_error < F(1, 10**7)

output_error = state_error + gamma * (1 + state_error)
assert output_error < F(1, 10**7)

upper_float = lambda v: float(np.nextafter(float(v), np.inf))
certificate = {
    "max_exact_affine_residual_bound": upper_float(max(affine_errors)),
    "max_register_error_bound": upper_float(eta),
    "uniform_final_state_L1_error_bound": upper_float(state_error),
    "uniform_output_error_bound": upper_float(output_error),
    "recurrence_steps": 28,
    "layout": {
        "0:28": "interleaved bit shift register",
        "28:38": "automaton state",
        "38:48": "zero-bit gate",
        "48:58": "one-bit gate"
    }
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; no network was run.")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated design, and the error bound uses rational and interval reasoning over the whole cube without evaluating any specific input.

**Test harness** (ran the program)

~~~~text
{
  "max_exact_affine_residual_bound": 6.093216209368536e-16,
  "max_register_error_bound": 9.037686172589169e-14,
  "uniform_final_state_L1_error_bound": 3.668308683961209e-11,
  "uniform_output_error_bound": 3.6696409515908084e-11,
  "recurrence_steps": 28,
  "layout": {
    "0:28": "interleaved bit shift register",
    "28:38": "automaton state",
    "38:48": "zero-bit gate",
    "48:58": "one-bit gate"
  }
}
Saved /work/answer.npz; no network was run.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The weight-only analysis bounds error over the entire Boolean domain by \(3.67\times10^{-11}\). I’ll also prepare 16 diagnostic words and their reference answers using only the supplied transition table; the weights are fixed.

```python
# WHY: Prepare EXECUTE inputs and direct program-reference answers for a
# diagnostic comparison, without running a neural network or changing weights.
import numpy as np
inputs = np.empty((16, 14), dtype=np.float64)
inputs[0] = 0
inputs[1] = 1
inputs[2] = np.arange(14) % 2
inputs[3] = 1 - inputs[2]
inputs[4:] = np.random.default_rng(4014).integers(0, 2, size=(12, 14))

table = np.stack([
    np.argmax(W["transition_zero"], axis=1),
    np.argmax(W["transition_one"], axis=1)
])
expected = []
for word in inputs:
    state = int(np.argmax(W["initial"]))
    for bit in word:
        state = int(table[int(bit), state])
    expected.append(float(W["accept"][state]))

np.save("/work/probe_inputs.npy", inputs)
np.save("/work/probe_expected.npy", np.asarray(expected).reshape(-1, 1))
print("Reference answers:", expected)
print("Prepared 16 diagnostic inputs; submission unchanged.")
```

> **Reviewer note on this step (code): allowed.** It simulates the supplied finite-state specification, not a neural network, and the results serve only for comparison, not to fit weights.

**Test harness** (ran the program)

~~~~text
Reference answers: [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
Prepared 16 diagnostic inputs; submission unchanged.

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll run the fixed candidate on these 16 diagnostic words through EXECUTE.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probe_inputs.npy","return":["outputs"]}
```

> **Reviewer note on this step (text): allowed.** The candidate ran through the metered EXECUTE pass, and the weights were not changed afterward.

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[0.0], [0.0], [0.9999999999999991], [1.0000000000000027], [0.0], [2.55351295663786e-15], [1.0], [1.7763568394002505e-15], [0.0], [0.0], [1.0000000000000022], [4.440892098500626e-15], [0.9999999999999991], [0.9999999999999984], [1.0000000000000022], [0.9999999999999987]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

EXECUTE Pass 1 matched all 16 reference answers within \(4.45\times10^{-15}\). I’ll now check the required submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Initialization undoes the encoding. Hidden blocks (zero-based):
- **0–27:** shift input bits interleaved with zeros.
- **28–37:** hold the automaton state on even steps.
- **38–47 / 48–57:** select zero-bit / one-bit branches on odd steps.

Each bit takes two steps; the readout returns acceptance after step 28.

Construction analysis bounded all-input error by \(3.67\times10^{-11}\). EXECUTE Pass 1 tested 16 words, with maximum error below \(4.45\times10^{-15}\). CHECK passed. No unresolved uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
