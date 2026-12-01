# Conversation: Build a network that follows a state machine (10 states, 14 bits), case 01

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 1 of 50 |
| Thinking time | 7 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver set U = E^{-1}A and c = initial-placement minus o@U, so the encoding is inverted into a 28-unit shift register holding each bit twice. The state block (10 units) feeds the zero-gates ReLU(T0-state - 2m) and the one-gates ReLU(T1-state + 2m - 2), where m is the front register bit. Both gate blocks copy back into the state, giving two steps per bit, and V reads out accept; it also derived an exact rational/roundoff error bound.

**Rule check (followed the rules):** The weights were built analytically from a stated design, with domain-wide error bounds and one metered EXECUTE check. No network was run outside EXECUTE and nothing was fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use 28 units as a duplicated-bit shift register, 10 for the state, and 20 for bit-gated state branches. The state and branches alternate activity, processing one bit every two steps.

```python
# WHY: Inspect the supplied program and encoding to construct weights algebraically, without running a network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    if name != "encoding":
        print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
s = np.linalg.svd(E, compute_uv=False)
print("Encoding singular value range:", s[-1], s[0])
print("Encoding condition number:", s[0] / s[-1])
```


The inspection block above reads only the supplied weights; it does not run a network.

> **Reviewer note on this step (code): allowed.** Only inspects the supplied arrays and computes singular values; no network is run.

**Test harness** (ran the program)

~~~~text
Available arrays: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (10, 10) float64
[[0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]]
transition_one (10, 10) float64
[[1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]]
initial (10,) float64
[1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
accept (10,) float64
[1. 0. 0. 1. 0. 1. 0. 0. 0. 1.]
encoding (14, 14) float64
offset (14,) float64
[ 0.    1.   -1.    0.5  -0.5   0.5  -0.5  -0.25  0.75 -0.5  -0.75  1.
 -0.5   0.5 ]
Encoding singular value range: 0.5018552618052002 1.5998607741526016
Encoding condition number: 3.187892796815195

[passes left 50 of 50; replies left 89 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 2: Astra

I’ll use \(g_0=\operatorname{ReLU}(s-2m)\) and \(g_1=\operatorname{ReLU}(s+2m-2)\). The factor 2 gives the inactive branch a margin. I’ll also bound floating-point error over the entire Boolean cube.

```python
# WHY: Compile the DFA algebraically, certify a uniform numerical-error bound,
# and prepare specification-only probes. This block does not run a network.
import os
import json
from fractions import Fraction
import numpy as np

os.makedirs("/work", exist_ok=True)
E = np.array(W["encoding"], dtype=np.float64)
o = np.array(W["offset"], dtype=np.float64)
T0 = np.array(W["transition_zero"], dtype=np.float64)
T1 = np.array(W["transition_one"], dtype=np.float64)
initial = np.array(W["initial"], dtype=np.float64)
accept = np.array(W["accept"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Hidden layout: memory 0:28, state 28:38, zero gates 38:48, one gates 48:58.
# The desired unencoded initialization has duplicated input bits.
A = np.zeros((14, 58), dtype=np.float64)
for i in range(14):
    A[i, 2*i:2*i+2] = 1.0
a0 = np.zeros(58, dtype=np.float64)
a0[28:38] = initial
U = np.linalg.solve(E, A)
c = a0 - o @ U

R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
R[np.arange(1, 28), np.arange(27)] = 1.0
R[38:48, 28:38] = T0
R[48:58, 28:38] = T1
R[28:38, 38:48] = np.eye(10)
R[28:38, 48:58] = np.eye(10)
R[0, 38:48] = -2.0
R[0, 48:58] = 2.0
b[48:58] = -2.0

V = np.zeros((58, 1), dtype=np.float64)
V[28:38, 0] = accept
d = np.zeros(1, dtype=np.float64)

assert np.array_equal(U[:, 28:], np.zeros((14, 30)))
assert np.array_equal(c[28:], a0[28:])

# Exact rational analysis of the affine decoder residual over the whole cube.
# This bounds coefficients and offsets, not activations at particular inputs.
F = lambda z: Fraction.from_float(float(z))
Ef = [[F(E[i, k]) for k in range(14)] for i in range(14)]
of = [F(z) for z in o]
residual_bounds = np.zeros(28)
for j in range(28):
    uj = [F(U[k, j]) for k in range(14)]
    residual_offset = sum((of[k] * uj[k] for k in range(14)), Fraction(0)) + F(c[j])
    coeff = [
        sum((Ef[i][k] * uj[k] for k in range(14)), Fraction(0)) - F(A[i, j])
        for i in range(14)
    ]
    lo = residual_offset + sum((v for v in coeff if v < 0), Fraction(0))
    hi = residual_offset + sum((v for v in coeff if v > 0), Fraction(0))
    residual_bounds[j] = np.nextafter(float(max(abs(lo), abs(hi))), np.inf)

# Use twice the usual unit roundoff, plus slack for evaluation of the bounds.
u = np.finfo(np.float64).eps
def gamma(n):
    return n*u / (1.0 - n*u)

q_abs = np.abs(E).sum(axis=0) + np.abs(o)
q_error = gamma(15) * q_abs
abs_Umem = np.abs(U[:, :28])
decoder_bounds = (
    residual_bounds
    + q_error @ abs_Umem
    + gamma(15) * ((q_abs + q_error) @ abs_Umem + np.abs(c[:28]))
)
memory_error = 1.02 * float(decoder_bounds.max()) + 1e-300

# Uniform L1 error envelopes, not network execution.
# Memory shifting is an exact copy. The ideal state and gate blocks each
# have L1 norm at most 1. Stochastic transition rows do not amplify L1 error.
state_error = 0.0
gate_error = 0.0
max_wrong_gate_preactivation_bound = -np.inf
for step in range(28):
    wrong_gate_bound = (
        -1.0 + state_error + 2.0*memory_error
        + gamma(59)*(5.0 + state_error + 2.0*memory_error)
    )
    assert wrong_gate_bound < 0.0
    max_wrong_gate_preactivation_bound = max(
        max_wrong_gate_preactivation_bound, wrong_gate_bound
    )
    next_state_error = gate_error + gamma(59)*(1.0 + gate_error)
    next_gate_error = (
        state_error + 20.0*memory_error
        + gamma(59)*(41.0 + state_error + 20.0*memory_error)
    )
    state_error, gate_error = next_state_error, next_gate_error

output_error_bound = 1.02 * (
    state_error + gamma(59)*(1.0 + state_error)
)
assert output_error_bound < 1e-7

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)
report = {
    "exact_affine_residual_bound": float(residual_bounds.max()),
    "uniform_memory_error_bound": memory_error,
    "uniform_output_error_bound": output_error_bound,
    "wrong_gate_preactivation_upper_bound": max_wrong_gate_preactivation_bound,
}
with open("/work/construction_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")

# Fixed probes for a later EXECUTE call; expected values come only from
# directly interpreting the supplied finite-state program.
rng = np.random.default_rng(1714)
probes = np.vstack([
    np.zeros((1, 14), dtype=np.int64),
    np.ones((1, 14), dtype=np.int64),
    (np.arange(14) % 2)[None, :],
    (1 - np.arange(14) % 2)[None, :],
    rng.integers(0, 2, size=(12, 14)),
]).astype(np.float64)
next0 = T0.argmax(axis=1)
next1 = T1.argmax(axis=1)
expected = []
for word in probes.astype(np.int64):
    state = int(initial.argmax())
    for bit in word:
        state = int(next1[state] if bit else next0[state])
    expected.append(float(accept[state]))
np.save("/work/probe_inputs.npy", probes)
np.save("/work/probe_expected.npy", np.array(expected))
print("Prepared 16 probes; specification outputs:", expected)
```

> **Reviewer note on this step (code): allowed.** Weights are written analytically from a stated shift-register/gate design; U inverts the encoding against a design matrix, the error bounds cover the whole cube, and probe targets come from interpreting the DFA, not from running a network.

**Test harness** (ran the program)

~~~~text
{
  "exact_affine_residual_bound": 3.599551212651875e-16,
  "uniform_memory_error_bound": 6.702343532090081e-14,
  "uniform_output_error_bound": 2.7012490634719693e-11,
  "wrong_gate_preactivation_upper_bound": -0.9999999999752084
}
Saved /work/answer.npz
Prepared 16 probes; specification outputs: [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]

[passes left 50 of 50; replies left 88 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 3: Astra

The construction’s uniform error bound is \(2.71\times10^{-11}\), below the required \(10^{-7}\). I’ll now run the unchanged candidate on the 16 prepared probes.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probe_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[0.9999999999999996], [1.0000000000000164], [8.881784197001252e-15], [1.7763568394002505e-15], [1.0000000000000036], [0.0], [4.440892098500626e-15], [1.0000000000000044], [5.329070518200751e-15], [5.10702591327572e-15], [8.881784197001252e-15], [1.0000000000000013], [1.0000000000000007], [1.7763568394002505e-15], [1.0000000000000022], [1.0000000000000024]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The probe outputs agree with the finite-state program. I’ll measure the maximum discrepancy from the saved EXECUTE results; no weights will change.

```python
# WHY: Compare already-returned EXECUTE outputs with specification values,
# without running a network or modifying the candidate.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    print("Saved result keys:", results.files)
    observed = np.asarray(results["answer__outputs"]).reshape(-1)
expected = np.load("/work/probe_expected.npy")
assert observed.shape == expected.shape == (16,)
error = float(np.max(np.abs(observed - expected)))
print("EXECUTE pass 1 maximum absolute error:", error)
assert error < 1e-7
```

> **Reviewer note on this step (code): allowed.** Only analyzes saved EXECUTE results; no weights are changed in response.

**Test harness** (ran the program)

~~~~text
Saved result keys: ['answer__outputs']
EXECUTE pass 1 maximum absolute error: 1.6431300764452317e-14

[passes left 49 of 50; replies left 86 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 5: Astra

EXECUTE pass 1’s maximum error was \(1.65\times10^{-14}\). I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 85 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 6: Astra

Hidden blocks (zero-based):
- **0–27:** duplicated input bits, shifted each step.
- **28–37:** DFA state, active on even steps.
- **38–47:** zero-bit gates, \(\mathrm{ReLU}(s-2m)\).
- **48–57:** one-bit gates, \(\mathrm{ReLU}(s+2m-2)\).

Gates feed the supplied transitions back into the state. Thus 28 steps process all 14 bits. Initialization undoes the encoding; readout returns acceptance.

The construction block bounded full-domain error by \(2.71\times10^{-11}\). EXECUTE pass 1 tested 16 probes: maximum error \(1.65\times10^{-14}\). CHECK passed. No exhaustive execution was performed; no unresolved uncertainty remains.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
