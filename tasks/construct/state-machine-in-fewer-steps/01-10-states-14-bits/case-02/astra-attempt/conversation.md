# Conversation: Run a state machine in fewer steps (10 states, 14 bits), case 02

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

**What Astra did:** The solver inverted the affine encoding analytically (U = solve(encoding, A), c = a - offset@U) so the first layer produces two 10-unit blocks, initial AND not-x0 and initial AND x0, plus a 14-unit copy of the input bits. Each tied recurrent step computes the next one-hot state p = z@T0 + o@T1 and, with bias -1 on the one-block, splits it again by the next bit from the register (a ReLU AND gate). The same step shifts the register left by one. The readout V = [T0@accept; T1@accept] applies the last pending transition and the acceptance vector linearly.

**Rule check (followed the rules):** The solver built the weights analytically from the supplied transitions and encoding, and certified a domain-wide float64 error bound without running the network on any input. There was no fitting, no execution outside EXECUTE and no search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the arrays and encoding, then build two symbol-gated state blocks and a shift register. Each recurrence will apply the pending transition and gate the next bit.

```python
# WHY: Locate the supplied arrays without evaluating any network.
import os
print("cwd:", os.getcwd())
for root in ["/work", "/mnt/data"]:
    if os.path.isdir(root):
        for path, dirs, files in os.walk(root):
            if path.count(os.sep) - root.count(os.sep) > 2:
                dirs[:] = []
                continue
            print(path, sorted(files))
print("W available:", "W" in globals())
if "W" in globals():
    obj = globals()["W"]
    print("W type:", type(obj))
    if hasattr(obj, "keys"):
        print("W keys:", list(obj.keys()))
```

> **Reviewer note on this step (code): allowed.** Lists files and array names only; no network is run and nothing is fitted.

**Test harness** (ran the program)

~~~~text
cwd: /work
/work ['_block.py', '_public.npz']
W available: True
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']

[passes left 50 of 50; replies left 89 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 2: Astra

The two state blocks will store the state before the current symbol, gated by whether that symbol is 0 or 1. The final linear readout will apply the last transition and acceptance vector.

```python
# WHY: Inspect the program and encoding to verify the analytic compiler's assumptions.
import numpy as np
for name in ["transition_zero", "transition_one", "initial", "accept"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
E = np.asarray(W["encoding"])
o = np.asarray(W["offset"])
print("encoding shape:", E.shape, "offset shape:", o.shape)
print("encoding rank:", np.linalg.matrix_rank(E))
print("encoding condition number:", np.linalg.cond(E))
print("max absolute encoding and offset:", np.max(np.abs(E)), np.max(np.abs(o)))
print("all supplied values finite:", all(np.isfinite(a).all() for a in W.values()))
```

> **Reviewer note on this step (code): allowed.** Prints the supplied arrays and computes rank and condition number of the encoding, which are computations on weights only.

**Test harness** (ran the program)

~~~~text
transition_zero (10, 10) float64
[[0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]]
transition_one (10, 10) float64
[[0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]]
initial (10,) float64
[0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
accept (10,) float64
[0. 1. 0. 0. 0. 0. 0. 1. 0. 1.]
encoding shape: (14, 14) offset shape: (14,)
encoding rank: 14
encoding condition number: 2.861753245552209
max absolute encoding and offset: 1.1875 1.0
all supplied values finite: True

[passes left 50 of 50; replies left 88 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 3: Astra

The encoding is invertible and well-conditioned. I’ll now compile the weights and compute an all-input roundoff bound from the coefficients, without evaluating any network inputs.

```python
# WHY: Compile the automaton analytically and certify a uniform float64 error bound
# using coefficient identities and error inequalities, not network evaluations.
import numpy as np
from fractions import Fraction as F
import json

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
s0 = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

n, L = len(s0), E.shape[0]
H = 2*n + L
assert (n, L, H) == (10, 14, 34)
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired initialization before ReLU, expressed directly in the original bits:
# zero block: s0 - x[0]; one block: s0 + x[0] - 1; register: x.
A = np.zeros((L, H), dtype=np.float64)
A[0, :n] = -1.0
A[0, n:2*n] = 1.0
A[:, 2*n:] = np.eye(L, dtype=np.float64)
a = np.concatenate((s0, s0 - 1.0, np.zeros(L)))

# Undo the supplied affine encoding algebraically.
U = np.linalg.solve(E, A)
c = a - offset @ U

# For split blocks z,o, p=z@T0+o@T1 is the updated one-hot state.
# Gate p using register[1], then shift the register left.
R = np.zeros((H, H), dtype=np.float64)
R[:n, :n] = T0
R[n:2*n, :n] = T1
R[:n, n:2*n] = T0
R[n:2*n, n:2*n] = T1
R[2*n+1, :n] = -1.0
R[2*n+1, n:2*n] = 1.0
for j in range(L-1):
    R[2*n+j+1, 2*n+j] = 1.0
b = np.zeros(H, dtype=np.float64)
b[n:2*n] = -1.0

# The last pending transition is absorbed into the linear readout.
V = np.zeros((H, 1), dtype=np.float64)
V[:n, 0] = T0 @ accept
V[n:2*n, 0] = T1 @ accept
d = np.zeros(1, dtype=np.float64)

params = {"U": U, "c": c, "W": R, "b": b, "V": V, "d": d}
assert all(p.dtype == np.float64 and np.isfinite(p).all() for p in params.values())
np.savez("/work/answer.npz", **params)

# Exact rational arithmetic below certifies the saved float64 coefficients.
# All quantities are domain-wide error radii or coefficient expressions.
def fv(v):
    return [F(float(x)) for x in v]
def fm(M):
    return [fv(row) for row in M]

EF, UF, AF = fm(E), fm(U), fm(A)
of, cf, af = fv(offset), fv(c), fv(a)
unit_roundoff = F(1, 2**53)
def gamma(k):
    return k * unit_roundoff / (1 - k * unit_roundoff)
g_init = gamma(L + 2)
g_rec = gamma(H + 2)

# Exact mismatch of the composed affine initializer, bounded over [0,1]^L.
residual = []
for j in range(H):
    linear = sum(
        abs(sum(EF[i][k] * UF[k][j] for k in range(L)) - AF[i][j])
        for i in range(L)
    )
    constant = abs(sum(of[k] * UF[k][j] for k in range(L)) + cf[j] - af[j])
    residual.append(linear + constant)

# Bounds for encoding and initialization arithmetic, uniform on the cube.
qmag = [sum(abs(EF[i][k]) for i in range(L)) + abs(of[k]) for k in range(L)]
qerr = [g_init * x for x in qmag]
radii = []
for j in range(H):
    inherited = sum(qerr[k] * abs(UF[k][j]) for k in range(L))
    arithmetic = g_init * (
        sum((qmag[k] + qerr[k]) * abs(UF[k][j]) for k in range(L)) + abs(cf[j])
    )
    radii.append(residual[j] + inherited + arithmetic)
initial_max_radius = max(radii)

# In exact arithmetic every hidden coordinate lies in [0,1].
# ReLU is 1-Lipschitz. Propagate only error bounds through 13 tied steps.
columns = [
    [(i, F(float(abs(R[i, j])))) for i in range(H) if R[i, j] != 0]
    for j in range(H)
]
bf = fv(b)
for _ in range(L-1):
    new_radii = []
    for j, entries in enumerate(columns):
        propagated = sum((radii[i] * w for i, w in entries), F(0))
        magnitude = sum(((1 + radii[i]) * w for i, w in entries), F(0)) + abs(bf[j])
        new_radii.append(propagated + g_rec * magnitude)
    radii = new_radii

vf = fv(V[:, 0])
output_radius = sum(radii[i] * abs(vf[i]) for i in range(H))
output_radius += g_rec * (
    sum((1 + radii[i]) * abs(vf[i]) for i in range(H)) + abs(F(float(d[0])))
)
assert output_radius < F(1, 10**7)

report = {
    "max_exact_affine_residual_bound": float(max(residual)),
    "max_initial_coordinate_error_bound": float(initial_max_radius),
    "uniform_output_error_bound": float(output_radius),
    "parameter_count": sum(p.size for p in params.values()),
    "network_evaluations": 0,
    "arithmetic_assumption": "standard float64 dot-product rounding bounds",
}
with open("/work/compiler_certificate.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz:", {k: v.shape for k, v in params.items()})
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated automaton design; the linear solve is between weight tensors, and the roundoff certificate propagates error radii uniformly over the whole domain without evaluating any specific input.

**Test harness** (ran the program)

~~~~text
{
  "max_exact_affine_residual_bound": 5.580388581782891e-16,
  "max_initial_coordinate_error_bound": 3.720326455467574e-14,
  "uniform_output_error_bound": 2.774125721088515e-09,
  "parameter_count": 1735,
  "network_evaluations": 0,
  "arithmetic_assumption": "standard float64 dot-product rounding bounds"
}
Saved /work/answer.npz: {'U': (14, 34), 'c': (34,), 'W': (34, 34), 'b': (34,), 'V': (34, 1), 'd': (1,)}

[passes left 50 of 50; replies left 87 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 4: Astra

The weight-only certificate gives a uniform error bound of \(2.78\times10^{-9}\), below \(10^{-7}\), under standard float64 rounding assumptions. No network evaluations were run.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 5: Astra

Saved `/work/answer.npz`.

- Units 1–10: pre-symbol state gated by the current bit being 0.
- Units 11–20: pre-symbol state gated by the current bit being 1.
- Units 21–34: input-bit shift register.

Each recurrence applies the pending transition and gates the next symbol. The readout applies the final transition and acceptance vector.

The compiler certificate bounds error by \(2.78\times10^{-9}\), assuming standard float64 arithmetic. CHECK passed; no network evaluations were run. No unresolved design uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
