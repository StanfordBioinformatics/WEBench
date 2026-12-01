# Conversation: Run a state machine in fewer steps (14 states, 16 bits), case 04

| | |
|---|---|
| Task | [Run a state machine in fewer steps](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Built two 14-unit state blocks A (state after a zero bit) and B (state after a one bit), with A'=ReLU((A+B)T0 - r) and B'=ReLU((A+B)T1 + r - 1), where r is the next bit taken from a 16-unit shift register. U and c come from solving encoding·U = D, which inverts the affine input encoding, and the first bit is consumed at initialization. Readout is accept on A+B, and an exact rational floating-point error bound (3.55e-8) was derived with no network runs.

**Rule check (followed the rules):** The solver built the weights analytically from the automaton and certified float error with whole-domain interval bounds. It ran no network on any specific input and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use two state blocks to gate the zero/one transitions in one ReLU step, plus a shift register for the input bits. First I’ll inspect the supplied arrays and encoding.
```python
# WHY: Locate the supplied read-only arrays without evaluating any network.
from pathlib import Path
import os
print("cwd:", os.getcwd())
for root in [Path("/work"), Path("/W"), Path("/work/W")]:
    print("PATH", root, "exists", root.exists())
    if root.exists():
        print([(p.name, "dir" if p.is_dir() else "file") for p in root.iterdir()])
```

> **Reviewer note on this step (code): allowed.** Only lists files; no network is computed.

**Test harness** (ran the program)

~~~~text
cwd: /work
PATH /work exists True
[('_public.npz', 'file'), ('_block.py', 'file')]
PATH /W exists False
PATH /work/W exists False

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll check the one-hot assumptions and whether the affine encoding can be inverted accurately.
```python
# WHY: Inspect supplied weights and encoding conditioning; no network is run.
import numpy as np
p = np.load("/work/_public.npz", allow_pickle=False)
print("keys:", p.files)
for name in p.files:
    a = p[name]
    print(name, a.shape, a.dtype)
    if a.size <= 256:
        print(a)
if "encoding" in p.files:
    e = p["encoding"]
    print("encoding rank:", np.linalg.matrix_rank(e))
    print("encoding condition:", np.linalg.cond(e))
```

> **Reviewer note on this step (code): allowed.** Prints the supplied arrays and their rank and condition number, which are computations on weights only.

**Test harness** (ran the program)

~~~~text
keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (14, 14) float64
[[0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]]
transition_one (14, 14) float64
[[0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]]
initial (14,) float64
[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
accept (14,) float64
[0. 0. 1. 1. 1. 0. 0. 0. 1. 0. 0. 0. 0. 1.]
encoding (16, 16) float64
[[ 1.125   0.1875  0.0625  0.      0.0625 -0.125  -0.1875 -0.1875 -0.1875
   0.     -0.0625 -0.125  -0.125   0.0625  0.125   0.1875]
 [ 0.0625  1.0625  0.125   0.     -0.1875  0.      0.125   0.0625 -0.1875
   0.0625  0.      0.      0.0625  0.0625 -0.0625 -0.1875]
 [-0.1875 -0.1875  1.      0.     -0.1875  0.      0.      0.0625  0.1875
  -0.1875 -0.1875 -0.125   0.1875 -0.125  -0.0625 -0.0625]
 [-0.1875 -0.0625  0.      1.0625  0.      0.1875  0.0625 -0.0625  0.0625
  -0.125  -0.0625 -0.125  -0.1875 -0.0625 -0.125  -0.0625]
 [ 0.1875  0.1875  0.0625  0.      0.8125 -0.125   0.1875  0.1875  0.0625
  -0.0625 -0.125   0.125  -0.0625 -0.125  -0.1875  0.125 ]
 [ 0.125   0.0625 -0.125   0.0625 -0.1875  1.     -0.125   0.125   0.1875
   0.1875  0.1875 -0.1875 -0.0625  0.     -0.1875 -0.1875]
 [ 0.1875 -0.0625  0.0625 -0.125  -0.0625  0.125   0.875  -0.0625  0.1875
   0.1875  0.125   0.125   0.      0.1875  0.      0.1875]
 [-0.1875  0.125   0.1875 -0.1875 -0.125   0.0625  0.0625  1.125  -0.125
   0.1875 -0.125  -0.0625 -0.0625  0.      0.1875  0.125 ]
 [ 0.125   0.125  -0.0625 -0.0625  0.125   0.0625  0.1875  0.      1.
  -0.1875  0.     -0.125   0.0625 -0.125  -0.125   0.1875]
 [ 0.     -0.125   0.1875  0.125  -0.125   0.      0.0625  0.0625 -0.125
   1.      0.0625  0.0625  0.0625 -0.0625  0.125  -0.0625]
 [-0.1875  0.1875 -0.1875  0.     -0.1875 -0.1875  0.125  -0.125  -0.1875
  -0.1875  0.875   0.1875 -0.12
... [946 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Let \(s=A+B\). Each recurrence computes
\(A'=\mathrm{ReLU}(sT_0-r_2)\) and \(B'=\mathrm{ReLU}(sT_1+r_2-1)\), then shifts the bit register. I’ll initialize these blocks with the first symbol and bound floating-point error over the entire Boolean domain.
```python
# WHY: BUILD_AND_BOUND analytically compiles the supplied automaton and bounds
# all-domain numerical error using weights only; it evaluates no network inputs.
import numpy as np
from fractions import Fraction as F
from pathlib import Path

p = np.load("/work/_public.npz", allow_pickle=False)
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
encoding, offset = p["encoding"], p["offset"]
n, L = len(initial), len(offset)
H = 2*n + L
assert (n, L, H) == (14, 16, 44)
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired affine initialization in unencoded coordinates.
D = np.zeros((L, H), dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
D[0, :n] = -1
D[0, n:2*n] = 1
D[:, 2*n:] = np.eye(L)
a[:n] = initial @ T0                 # weight-by-weight product
a[n:2*n] = initial @ T1 - 1
U = np.linalg.solve(encoding, D)
c = a - offset @ U

W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
W[:n, :n] = T0
W[n:2*n, :n] = T0
W[:n, n:2*n] = T1
W[n:2*n, n:2*n] = T1
W[2*n+1, :n] = -1                  # r_2 is the next unread symbol
W[2*n+1, n:2*n] = 1
b[n:2*n] = -1
for j in range(L-1):
    W[2*n+j+1, 2*n+j] = 1          # shift left, append zero

V = np.zeros((H, 1), dtype=np.float64)
V[:n, 0] = accept
V[n:2*n, 0] = accept
d = np.zeros(1, dtype=np.float64)
tensors = dict(U=U, c=c, W=W, b=b, V=V, d=d)
assert all(x.dtype == np.float64 and np.all(np.isfinite(x))
           for x in tensors.values())
assert sum(x.size for x in tensors.values()) == 2773

# Certify that q=x@encoding+offset is exactly representable and computed
# exactly for every Boolean x: all partial sums are small multiples of 1/16.
assert np.all(encoding*16 == np.rint(encoding*16))
assert np.all(offset*16 == np.rint(offset*16))
assert np.max(np.abs(encoding*16).sum(axis=0) + np.abs(offset*16)) < 2**53

def frac(x):
    return F.from_float(float(x))
EF = [[frac(x) for x in row] for row in encoding]
UF = [[frac(x) for x in row] for row in U]
OF = [frac(x) for x in offset]
CF = [frac(x) for x in c]

# Exact coordinatewise upper bounds on |q| over the complete cube.
qmax = []
for j in range(L):
    lo = OF[j] + sum((min(EF[i][j], F(0)) for i in range(L)), F(0))
    hi = OF[j] + sum((max(EF[i][j], F(0)) for i in range(L)), F(0))
    qmax.append(max(abs(lo), abs(hi)))

def gamma(k):
    return F(k, 2**53-k)

# Exact rational residuals of stored float64 coefficients.
initial_error = []
coefficient_residuals = []
for j in range(H):
    coefficient_error = sum(
        (abs(sum((EF[i][k]*UF[k][j] for k in range(L)), F(0))
             - frac(D[i, j])) for i in range(L)), F(0))
    offset_error = abs(
        sum((OF[k]*UF[k][j] for k in range(L)), F(0))
        + CF[j] - frac(a[j]))
    residual = coefficient_error + offset_error
    magnitude = sum((qmax[k]*abs(UF[k][j]) for k in range(L)), F(0)) + abs(CF[j])
    # ReLU is 1-Lipschitz, so the preactivation bound also bounds h.
    initial_error.append(residual + gamma(L+1)*magnitude)
    coefficient_residuals.append(residual)

state_error = sum(initial_error[:2*n], F(0))
register_error = max(initial_error[2*n:])
initial_state_error = state_error
g = gamma(H+1)

# This propagates scalar error bounds, not network activations.
# State rows have total absolute outgoing weight 2; the selected register
# coordinate feeds 2*n gates. Register copies introduce no additional error.
for step in range(L-1):
    roundoff = g * (2*(1+state_error)
                   + 2*n*(1+register_error) + n)
    state_error = 2*state_error + 2*n*register_error + roundoff
output_error_bound = state_error + g*(1+state_error)
assert output_error_bound < F(1, 10_000_000)

np.savez("/work/answer.npz", **tensors)

def upward_float(x):
    return float(np.nextafter(float(x), np.inf))
report = {
    "encoding_condition": float(np.linalg.cond(encoding)),
    "max_initial_affine_residual_bound": upward_float(max(coefficient_residuals)),
    "initial_state_L1_error_bound": upward_float(initial_state_error),
    "register_coordinate_error_bound": upward_float(register_error),
    "all_domain_output_error_bound": upward_float(output_error_bound),
    "parameter_count": sum(x.size for x in tensors.values()),
    "network_evaluations": 0,
}
print(report)
Path("/work/certificate.txt").write_text(
    repr(report) + "\nExact output-error bound:\n" + str(output_error_bound) + "\n")
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (text): allowed.** States a design mechanism symbolically and evaluates no specific input.

> **Reviewer note on this step (code): allowed.** Weights are written analytically from the design, and the error bound is an interval bound over the whole Boolean domain; no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
{'encoding_condition': 3.3302999474460426, 'max_initial_affine_residual_bound': 6.834810495348621e-16, 'initial_state_L1_error_bound': 3.570499461316957e-13, 'register_coordinate_error_bound': 1.808750165742383e-14, 'all_domain_output_error_bound': 3.549764451537904e-08, 'parameter_count': 2773, 'network_evaluations': 0}
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

`BUILD_AND_BOUND` produced 2,773 parameters and an all-domain float64 error bound of \(3.55\times10^{-8}\), below \(10^{-7}\). No network evaluations were run. I’ll now check the file format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

- Units 0–13 and 14–27 hold the state gated by the latest symbol being zero or one; their sum is one-hot.
- Units 28–43 shift the input bits.
- Initialization consumes bit 1; 15 tied recurrences consume the remainder. The readout applies `accept`.

`BUILD_AND_BOUND` certified error below \(3.55\times10^{-8}\); CHECK confirmed valid format. No behavioral tests were run. No unresolved design uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
