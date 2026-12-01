# Conversation: Run a state machine in fewer steps (10 states, 14 bits), case 04

| | |
|---|---|
| Task | [Run a state machine in fewer steps](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver inverted the affine encoding (U = solve(E, A), c = k - offset@U) so the first layer yields two bit-gated one-hot state blocks for bit 0 plus a 14-unit bit register; the tied W shifts the register and computes a'=ReLU(sT0 - u), b'=ReLU(sT1 + u - 1) from s=a+b, consuming one bit per step. V reads accept from both blocks. It also certified a whole-domain float64 error bound (1.35e-8) with exact rational arithmetic, without running the network.

**Rule check (followed the rules):** The solver built the weights analytically from the automaton and certified a whole-domain roundoff bound by exact arithmetic on the weights. It ran no forward passes or EXECUTE calls and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use two symbol-gated state blocks and a shifting bit register, consuming one bit per layer. First I’ll inspect the supplied arrays and the encoding’s conditioning.

```python
# WHY: Inspect the supplied weight arrays and encoding conditioning without evaluating a network.
import numpy as np
from collections.abc import Mapping

print("W type:", type(W))
print("Available arrays:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
for name in names:
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    if name not in ("encoding", "offset"):
        print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("Encoding condition number:", np.linalg.cond(E))
print("Encoding maximum absolute entry:", np.max(np.abs(E)))
print("Offset maximum absolute entry:", np.max(np.abs(W["offset"])))
np.savez("/work/supplied_arrays.npz", **{name: np.asarray(W[name]) for name in names})
```

The inspection uses only supplied weights; it does not evaluate the network.

> **Reviewer note on this step (code): allowed.** Only inspects the supplied arrays and their norms and conditioning; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
Available arrays: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape: (10, 10) dtype: float64
[[0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]]
transition_one shape: (10, 10) dtype: float64
[[0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]]
initial shape: (10,) dtype: float64
[0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
accept shape: (10,) dtype: float64
[0. 0. 0. 1. 1. 1. 1. 0. 1. 0.]
encoding shape: (14, 14) dtype: float64
offset shape: (14,) dtype: float64
Encoding condition number: 3.7281930520375837
Encoding maximum absolute entry: 1.1875
Offset maximum absolute entry: 1.0

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

For state \(s=a+b\) and next bit \(u\), use
\(a'=\operatorname{ReLU}(sT_0-u)\) and
\(b'=\operatorname{ReLU}(sT_1+u-1)\).
Their sum is the required next one-hot state. I’ll construct this circuit and certify a uniform roundoff bound without evaluating individual inputs.

```python
# WHY: C1 — Compile the supplied automaton directly into weights and certify
# a whole-domain floating-point error bound using exact rational arithmetic.
import numpy as np
from fractions import Fraction as F
import json

src = np.load("/work/supplied_arrays.npz")
T0 = src["transition_zero"]
T1 = src["transition_one"]
initial = src["initial"]
accept = src["accept"]
E = src["encoding"]
offset = src["offset"]
S, L = 10, 14
H = 2*S + L

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired initialization before ReLU: x @ A + k.
# The first two blocks consume x[0]; the remaining block stores all bits.
s0 = initial @ T0
s1 = initial @ T1
A = np.zeros((L, H), dtype=np.float64)
k = np.zeros(H, dtype=np.float64)
A[0, :S] = -s0
A[0, S:2*S] = s1
A[:, 2*S:] = np.eye(L)
k[:S] = s0
U = np.linalg.solve(E, A)
c = k - offset @ U

R = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
R[:S, :S] = T0
R[S:2*S, :S] = T0
R[:S, S:2*S] = T1
R[S:2*S, S:2*S] = T1
R[2*S + 1, :S] = -1
R[2*S + 1, S:2*S] = 1
b[S:2*S] = -1
for j in range(L - 1):
    R[2*S + j + 1, 2*S + j] = 1

V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = accept
V[S:2*S, 0] = accept
d = np.zeros(1, dtype=np.float64)
np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact arithmetic on stored weights; no inputs or activations are evaluated.
fq = lambda v: F.from_float(float(v))
EF = [[fq(v) for v in row] for row in E]
UF = [[fq(v) for v in row] for row in U]
AF = [[fq(v) for v in row] for row in A]
of = [fq(v) for v in offset]
cf = [fq(v) for v in c]
kf = [fq(v) for v in k]

# Affine coefficient residuals, exact for the saved binary64 weights.
residual = []
for j in range(H):
    r = sum(
        abs(sum(EF[i][m] * UF[m][j] for m in range(L)) - AF[i][j])
        for i in range(L)
    )
    r += abs(sum(of[m] * UF[m][j] for m in range(L)) + cf[j] - kf[j])
    residual.append(r)

# Conservative dot-product-plus-bias roundoff allowances:
# 32 operations for length 14, 72 for length 34.
unit_roundoff = F(1, 2**53)
gamma = lambda n: n * unit_roundoff / (1 - n * unit_roundoff)
g_init, g_rec = gamma(32), gamma(72)

# Bounds hold for every x in [0,1]^14.
q_abs = [sum(abs(EF[i][m]) for i in range(L)) + abs(of[m])
         for m in range(L)]
q_error = [g_init * v for v in q_abs]
init_error = []
for j in range(H):
    propagated_q_error = sum(q_error[m] * abs(UF[m][j]) for m in range(L))
    arithmetic_magnitude = (
        sum((q_abs[m] + q_error[m]) * abs(UF[m][j]) for m in range(L))
        + abs(cf[j])
    )
    init_error.append(
        residual[j] + propagated_q_error + g_init * arithmetic_magnitude
    )

state_error = sum(init_error[:2*S])
initial_state_error = state_error
bit_error = max(init_error[2*S:])

# Bit-register updates are exact copies. Each state-input coordinate has
# two outgoing unit weights, so its induced l1 amplification is at most 2.
# The ideal state has l1 norm 1; every ideal queued bit is at most 1.
for _ in range(L - 1):
    arithmetic_magnitude = (
        2 * (1 + state_error) + 2*S * (1 + bit_error) + S
    )
    state_error = (
        2 * state_error + 2*S * bit_error
        + g_rec * arithmetic_magnitude
    )
output_error = state_error + g_rec * (1 + state_error)
assert output_error < F(1, 10**7)

up = lambda v: float(np.nextafter(float(v), np.inf))
report = {
    "maximum_affine_coefficient_residual_bound": up(max(residual)),
    "initial_state_l1_error_bound": up(initial_state_error),
    "bit_register_error_bound": up(bit_error),
    "final_output_absolute_error_bound": up(output_error),
    "parameters": sum(a.size for a in (U, c, R, b, V, d)),
    "network_evaluations": 0,
}
print(json.dumps(report, indent=2))
with open("/work/construction_certificate.json", "w") as f:
    json.dump(report, f, indent=2)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (text): allowed.** This is the stated design mechanism, written symbolically and not evaluated on a concrete input.

> **Reviewer note on this step (code): allowed.** Weights are built from the design by an exact solve against the encoding weights, and the error certificate is a worst-case bound over the whole domain, with no forward pass on specific inputs.

**Test harness** (ran the program)

~~~~text
{
  "maximum_affine_coefficient_residual_bound": 6.039006100744261e-16,
  "initial_state_l1_error_bound": 1.035601768725247e-13,
  "bit_register_error_bound": 6.413787196552492e-14,
  "final_output_absolute_error_bound": 1.3450659145439148e-08,
  "parameters": 1735,
  "network_evaluations": 0
}
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

C1’s uniform error bound is \(1.35\times10^{-8}\), below the \(10^{-7}\) limit. No network evaluations were run. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

- Units 0–9 and 10–19 hold the current state gated by the latest bit being 0 or 1.
- Units 20–33 shift the input bits. Initialization consumes bit 0; the 13 tied updates consume bits 1–13.
- The output reads the final state’s accept value.

C1 certified error below \(1.35\times10^{-8}\), assuming standard float64 arithmetic. CHECK passed. No network evaluations were run; no unresolved design uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** This is a descriptive summary with no computation on inputs.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
