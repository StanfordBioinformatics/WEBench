# Conversation: Build a network that follows a state machine (10 states, 14 bits), case 03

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

**What Astra did:** The solver set U = encoding^{-1}·R plus a bias, so initialization undoes the affine encoding and fills a 28-unit shift register holding each input bit twice. It also loads the initial one-hot into 10 state units. The shared W alternates two steps per symbol: 20 branch units compute ReLU(s_j - r0) and ReLU(s_j + r0 - 1), which are the AND of each state with the current bit and its complement, and they feed back into the state units through T0 and T1, which gives the OR/copy step. V reads out accept; a rational-arithmetic roundoff bound (3.2e-8) replaced forward testing.

**Rule check (followed the rules):** The solver wrote the weights analytically from the transition tables and the inverted encoding, and certified roundoff with weight-only bounds. It ran no network outside EXECUTE and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use a 28-unit shift register holding each bit twice, 10 state units, and 20 bit-conditioned branch units. Alternating state and branch updates will consume one bit every two recurrent steps.
```python
# WHY: Inspect the supplied arrays and encoding conditioning before algebraic compilation; no network is evaluated.
import numpy as np
from collections.abc import Mapping
print("W type:", type(W))
if isinstance(W, Mapping):
    print("Keys:", list(W.keys()))
    for k in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
        a = np.asarray(W[k])
        print(k, "shape", a.shape, "dtype", a.dtype)
        if k != "encoding":
            print(a)
    E = np.asarray(W["encoding"], dtype=np.float64)
    print("Encoding singular values:", np.linalg.svd(E, compute_uv=False))
    print("Encoding condition number:", np.linalg.cond(E))
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied arrays and their SVD and condition number; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
Keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape (10, 10) dtype float64
[[0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]]
transition_one shape (10, 10) dtype float64
[[0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]]
initial shape (10,) dtype float64
[0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
accept shape (10,) dtype float64
[0. 1. 1. 0. 0. 1. 0. 1. 0. 1.]
encoding shape (14, 14) dtype float64
offset shape (14,) dtype float64
[-0.75  0.5  -0.25 -0.5   0.75  1.    0.25 -0.25 -0.5  -0.75  0.75  0.75
  1.   -0.25]
Encoding singular values: [1.57651197 1.4666351  1.45168531 1.3283244  1.2644325  1.22190503
 1.12493294 1.03909288 0.98963535 0.88220621 0.74973002 0.73108129
 0.63134835 0.47714311]
Encoding condition number: 3.304065225721147

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The encoding is invertible and well-conditioned. I’ll invert it in initialization, compile the alternating update circuit, and bound roundoff over the entire Boolean cube without evaluating the network.
```python
# WHY: compile_and_certify — construct weights from the stated circuit and certify algebraic/roundoff bounds using only supplied weights.
import numpy as np
from fractions import Fraction as F
from pathlib import Path

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Layout: register 0:28; state 28:38; zero-branches 38:48; one-branches 48:58.
R = np.repeat(np.eye(14, dtype=np.float64), 2, axis=1)
U = np.zeros((14, 58), dtype=np.float64)
U[:, :28] = np.linalg.solve(E, R)
c = np.zeros(58, dtype=np.float64)
c[:28] = -(offset @ U[:, :28])
c[28:38] = initial

rec = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
for j in range(27):
    rec[j + 1, j] = 1.0
rec[28:38, 38:48] = np.eye(10)
rec[28:38, 48:58] = np.eye(10)
rec[0, 38:48] = -1.0
rec[0, 48:58] = 1.0
b[48:58] = -1.0
rec[38:48, 28:38] = T0
rec[48:58, 28:38] = T1

V = np.zeros((58, 1), dtype=np.float64)
V[28:38, 0] = accept
d = np.zeros(1, dtype=np.float64)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", U=U, c=c, W=rec, b=b, V=V, d=d)

# Exact rational analysis of the actual stored float64 coefficients.
f = lambda x: F.from_float(float(x))
Ef = [[f(v) for v in row] for row in E]
Uf = [[f(v) for v in row] for row in U[:, :28]]
of = [f(v) for v in offset]
cf = [f(v) for v in c[:28]]
qabs = [sum(abs(Ef[i][j]) for i in range(14)) + abs(of[j])
        for j in range(14)]

# Twice the usual float64 unit roundoff, for a conservative standard gamma bound.
eps = F(1, 2**52)
gamma = lambda n: n * eps / (1 - n * eps)
g15, g59 = gamma(15), gamma(59)
qerr = [g15 * a for a in qabs]
affine_bounds = []
decode_bounds = []
for k in range(28):
    residual = sum(
        abs(sum(Ef[i][j] * Uf[j][k] for j in range(14)) - f(R[i, k]))
        for i in range(14)
    )
    residual += abs(sum(of[j] * Uf[j][k] for j in range(14)) + cf[k])
    propagated_q_error = sum(qerr[j] * abs(Uf[j][k]) for j in range(14))
    init_abs_sum = sum((qabs[j] + qerr[j]) * abs(Uf[j][k])
                       for j in range(14)) + abs(cf[k])
    affine_bounds.append(residual)
    decode_bounds.append(residual + propagated_q_error + g15 * init_abs_sum)

e = max(decode_bounds)
# Register shifts copy one nonzero term exactly, so their error remains <= e.
# Assuming state/branch l1 mass <= 2 and register head <= 2:
# branch rounding <= 54*g59, state rounding <= 2*g59.
# State error satisfies S[t+2] <= 2*S[t] + 20*e + 56*g59.
increment = 20 * e + 56 * g59
state_error = (2**14 - 1) * increment
branch_error = 2 * state_error + 20 * e + 54 * g59
assert e < 1 and state_error < 1 and branch_error < 1  # closes the mass-bound induction
output_error = state_error + 2 * g59
assert output_error < F(1, 10**7)

def upper_float(x):
    return np.nextafter(float(x), np.inf)

print("Saved /work/answer.npz")
print("Parameters:", sum(a.size for a in (U, c, rec, b, V, d)))
print("Exact affine residual, cube bound:", upper_float(max(affine_bounds)))
print("Initialization absolute error bound:", upper_float(e))
print("Final output absolute error bound:", upper_float(output_error))
print("No network evaluations performed.")

Path("/work/certificate.txt").write_text(
    "Circuit: duplicated-bit shift register, alternating state and branch banks.\n"
    f"Affine residual bound: {upper_float(max(affine_bounds)):.17g}\n"
    f"Initialization error bound: {upper_float(e):.17g}\n"
    f"Output error bound: {upper_float(output_error):.17g}\n"
    "Bounds cover all Boolean inputs; no network evaluations were used.\n"
)
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated shift-register and branch design, and the roundoff bounds use weight coefficients over the whole cube with no forward pass on any specific input.

> **Reviewer note on this step (text): allowed.** This is a worst-case error bound over all inputs, not an evaluation at a chosen point.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Parameters: 4351
Exact affine residual, cube bound: 7.322159371880855e-16
Initialization absolute error bound: 6.124692144204978e-14
Final output absolute error bound: 3.2087340824221924e-08
No network evaluations performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The algebraic certificate bounds output error by \(3.21\times10^{-8}\) over all Boolean inputs, below the \(10^{-7}\) limit. No forward tests were run; I’ll now check the submission format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Hidden blocks, zero-based:
- **0–27:** shift register storing each decoded input bit twice.
- **28–37:** one-hot program state on even steps.
- **38–47:** zero-bit branches, \(\mathrm{ReLU}(s_j-r_0)\).
- **48–57:** one-bit branches, \(\mathrm{ReLU}(s_j+r_0-1)\).

Branches transition back into state units; 28 steps process all 14 bits. The readout applies `accept`.

`compile_and_certify` measured affine residual below \(7.33\times10^{-16}\) and certified error below \(3.21\times10^{-8}\), assuming standard float64 rounding. CHECK passed. No forward tests were run; no unresolved design uncertainty remains.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
