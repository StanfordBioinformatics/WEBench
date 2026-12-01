# Conversation: Build a network that follows a state machine (10 states, 14 bits), case 04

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

**What Astra did:** Inverted the encoding (A=2·inv(E), bias −offset·A) to load a 28-unit shift queue [2x1,1,...,2x14,1], with separators of 1 that keep the gates inactive on alternate steps. It used 10 state units initialized to `initial`, plus two 10-unit gate blocks: ReLU(s−head) for zero-bits and ReLU(s+head−2) for one-bits. The gates route through T0/T1 back to the state, so one bit is processed every two tied steps, and the readout applies `accept`; an exact rational float64 error bound was also computed.

**Rule check (followed the rules):** The solver built the weights analytically from the specification and certified float64 error with domain-wide bounds. It ran no network outside EXECUTE and did no fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use a 28-unit bit queue, 10 state units, and two 10-unit branch-gate blocks. Alternating gate and transition steps will process one bit every two recurrent steps. First I’ll inspect the supplied arrays and encoding.

```python
# WHY: Inspect the supplied program and encoding to construct weights directly,
# without evaluating a network on any input.
import numpy as np

print("W type:", type(W).__name__)
print("W keys:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
arrays = {name: np.asarray(W[name], dtype=np.float64) for name in names}
for name, a in arrays.items():
    print(name, "shape", a.shape)
for name in ["transition_zero", "transition_one", "initial", "accept"]:
    print(name, arrays[name])
E = arrays["encoding"]
print("encoding condition number:", np.linalg.cond(E))
print("encoding max absolute entry:", np.max(np.abs(E)))
print("offset max absolute entry:", np.max(np.abs(arrays["offset"])))
np.savez("/work/program_arrays.npz", **arrays)
```


I’ll use a 28-unit bit queue, 10 state units, and two 10-unit branch-gate blocks. First I’ll inspect the arrays and encoding.

```python
# WHY: Inspect the supplied program and encoding to construct weights directly,
# without evaluating a network on any input.
import numpy as np

print("W type:", type(W).__name__)
print("W keys:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
arrays = {name: np.asarray(W[name], dtype=np.float64) for name in names}
for name, a in arrays.items():
    print(name, "shape", a.shape)
for name in ["transition_zero", "transition_one", "initial", "accept"]:
    print(name, arrays[name])
E = arrays["encoding"]
print("encoding condition number:", np.linalg.cond(E))
print("encoding max absolute entry:", np.max(np.abs(E)))
print("offset max absolute entry:", np.max(np.abs(arrays["offset"])))
np.savez("/work/program_arrays.npz", **arrays)
```

> **Reviewer note on this step (code): allowed.** The block only inspects the supplied arrays, and the harness did not run it.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the program and encoding, then construct the alternating gate/transition circuit directly.

```python
# WHY: Inspect supplied arrays and encoding conditioning without evaluating
# any network or generating examples.
import numpy as np

print("W type:", type(W).__name__)
print("W keys:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
arrays = {name: np.asarray(W[name], dtype=np.float64) for name in names}
for name, a in arrays.items():
    print(name, "shape", a.shape)
for name in ["transition_zero", "transition_one", "initial", "accept"]:
    print(name, arrays[name])
E = arrays["encoding"]
print("encoding condition number:", np.linalg.cond(E))
print("encoding max absolute entry:", np.max(np.abs(E)))
print("offset max absolute entry:", np.max(np.abs(arrays["offset"])))
np.savez("/work/program_arrays.npz", **arrays)
```

> **Reviewer note on this step (code): allowed.** The block prints and saves the supplied arrays and computes a condition number; it runs no network.

**Test harness** (ran the program)

~~~~text
W type: dict
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape (10, 10)
transition_one shape (10, 10)
initial shape (10,)
accept shape (10,)
encoding shape (14, 14)
offset shape (14,)
transition_zero [[0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]]
transition_one [[0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]]
initial [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
accept [1. 1. 1. 0. 0. 0. 1. 0. 1. 0.]
encoding condition number: 4.228721400904188
encoding max absolute entry: 1.1875
offset max absolute entry: 1.0

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The encoding is well-conditioned (condition number 4.23). I’ll initialize the queue as `[2x₁, 1, …, 2x₁₄, 1]`; the separator values make the branch gates inactive during transition steps. I’ll also bound float64 error over the entire Boolean domain.

```python
# WHY: Construct the tied circuit algebraically from the supplied weights,
# then certify its numerical error using domain-wide bounds, not input runs.
import numpy as np
from fractions import Fraction as F

p = np.load("/work/program_arrays.npz")
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
E, offset = p["encoding"], p["offset"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Layout: queue 0:28; state 28:38; zero gates 38:48; one gates 48:58.
U = np.zeros((14, 58), dtype=np.float64)
c = np.zeros(58, dtype=np.float64)
R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
V = np.zeros((58, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

A = 2.0 * np.linalg.inv(E)
decode_bias = -(offset @ A)
U[:, 0:28:2] = A
c[0:28:2] = decode_bias
c[1:28:2] = 1.0
c[28:38] = initial

# Shift the queue one place per recurrent step.
R[np.arange(1, 28), np.arange(27)] = 1.0

# s' = g_zero T0 + g_one T1.
R[38:48, 28:38] = T0
R[48:58, 28:38] = T1

# g_zero' = ReLU(s - queue_head).
R[np.arange(28, 38), np.arange(38, 48)] = 1.0
R[0, 38:48] = -1.0

# g_one' = ReLU(s + queue_head - 2).
R[np.arange(28, 38), np.arange(48, 58)] = 1.0
R[0, 48:58] = 1.0
b[48:58] = -2.0
V[28:38, 0] = accept

weights = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in weights.values())

# Exact rational analysis of the stored floating-point coefficients.
Ef = [[F(float(v)) for v in row] for row in E]
Af = [[F(float(v)) for v in row] for row in A]
of = [F(float(v)) for v in offset]
cf = [F(float(v)) for v in decode_bias]
u = F(1, 2**53)
def gamma(n):
    return n*u / (1-n*u)

g15, g59 = gamma(15), gamma(59)
q_magnitude = [
    sum(abs(Ef[i][j]) for i in range(14)) + abs(of[j])
    for j in range(14)
]
residual_bounds = []
queue_error_bounds = []
for j in range(14):
    # For every Boolean x:
    # |x(EA-2I) + offset A + decode_bias| <= residual.
    residual = abs(sum(of[k]*Af[k][j] for k in range(14)) + cf[j])
    for i in range(14):
        residual += abs(
            sum(Ef[i][k]*Af[k][j] for k in range(14))
            - (2 if i == j else 0)
        )
    magnitude = sum(q_magnitude[k]*abs(Af[k][j]) for k in range(14))
    # Encoding rounding, followed by initialization rounding.
    delta = (
        residual
        + g15*magnitude
        + g15*((1+g15)*magnitude + abs(cf[j]))
    )
    residual_bounds.append(residual)
    queue_error_bounds.append(delta)

delta = max(queue_error_bounds)

# This loop propagates a uniform error bound, not network activations.
# Separator gates and odd-step states are exactly zero.
# At an active step, the wrong branch has a margin of nearly one.
# The selected gate is 1-Lipschitz; each transition preserves l1 mass.
state_error = F(0)
for _ in range(14):
    assert state_error + delta + 6*g59 < 1
    gate_error = state_error + 10*delta + 60*g59
    state_error = gate_error + g59*(1+gate_error)
output_error = state_error + g59*(1+state_error)
assert output_error < F(1, 10**7)

np.savez("/work/answer.npz", **weights)

print("CONSTRUCTION_CERTIFICATE")
print("Maximum affine coefficient residual bound:",
      float(max(residual_bounds)))
print("Uniform queue-value error bound:", float(delta))
print("Uniform final output absolute-error bound:", float(output_error))
print("Parameters:", sum(a.size for a in weights.values()))
print("Saved /work/answer.npz")
print("No network evaluations or example-based fitting were performed.")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated shift-queue and gated-transition design, and the error analysis is a uniform bound over the whole Boolean domain, with no forward pass on any input and no fitting.

**Test harness** (ran the program)

~~~~text
CONSTRUCTION_CERTIFICATE
Maximum affine coefficient residual bound: 1.27675647831893e-15
Uniform queue-value error bound: 8.866094703236533e-14
Uniform final output absolute-error bound: 1.8013052632253787e-11
Parameters: 4351
Saved /work/answer.npz
No network evaluations or example-based fitting were performed.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The construction certificate bounds worst-case float64 output error by \(1.81\times10^{-11}\), below \(10^{-7}\). Every two recurrent steps process one bit; 28 steps process all 14. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

- **Units 0–27:** shift queue `[2x₁,1,…,2x₁₄,1]`, initialized by undoing the encoding.
- **Units 28–37:** automaton state after each two-step cycle; zero between cycles.
- **Units 38–47:** zero-bit gates, `ReLU(state − queue_head)`.
- **Units 48–57:** one-bit gates, `ReLU(state + queue_head − 2)`.

The transition matrices route gated states; the readout applies `accept`.

`CONSTRUCTION_CERTIFICATE` bounded full-domain float64 error by \(1.81\times10^{-11}\). CHECK passed. No EXECUTE tests were run; correctness is analytical under standard float64 rounding, with no unresolved design issues.

```submit
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** This is a design description, not a calculation of activations for a specific input.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
