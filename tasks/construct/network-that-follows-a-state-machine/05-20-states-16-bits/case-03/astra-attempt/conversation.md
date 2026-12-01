# Conversation: Build a network that follows a state machine (20 states, 16 bits), case 03

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 6 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rounded inv(encoding) to a dyadic matrix and used it in U,c to decode q into rails A=ReLU(2x-1) and B=ReLU(1-2x), and proved the decoding error is at most 1.3e-5 on the whole cube with integer bounds. In the tied W, A'=B and B'=shift(A), so each rail moves one bit every two steps. Gate banks G0=ReLU(S-4·A[0]) and G1=ReLU(S-4·B[0]) form the state-AND-bit products, the next step sets S'=G0·T0+G1·T1, and V reads accept from S after 32 steps.

**Rule check (followed the rules):** The solver hand-built the automaton circuit from the specification and certified its decoding with weight-only integer bounds. It ran no forward pass outside EXECUTE and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the encoding and transition arrays, then build a two-step-per-bit circuit with tied recurrent weights.

```python
# WHY: Inspect the supplied weight arrays and encoding conditioning without running a network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding rank:", np.linalg.matrix_rank(E))
print("encoding condition number:", np.linalg.cond(E))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied_arrays.npz", **{
    name: np.asarray(W[name])
    for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")
})
```


The inspection block above only reads the supplied arrays; it does not evaluate a network.

> **Reviewer note on this step (code): allowed.** Only reads the supplied arrays and computes rank and condition number; no network is run.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape (20, 20) dtype float64
[[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]]
transition_one shape (20, 20) dtype float64
[[0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]]
initial shape (20,) dtype float64
[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
accept shape (20,) dtype float64
[1. 0. 1. 1. 1. 0. 1. 0. 0. 0. 1. 1. 0. 0. 1. 0. 0. 0. 0. 0.]
encoding shape (16, 16) dtype float64
[[ 0.875   0.1875  0.125  -0.125   0.     -0.125
... [2350 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll use three 20-unit state banks and two 16-unit complementary-bit banks. The bit banks swap each step, with one shifted, so both advance every two steps. I’ll also certify a decoding margin over the entire Boolean cube.

```python
# WHY: Build the stated two-phase automaton circuit and certify its input decoding
# uniformly over the Boolean cube, using only weight arithmetic—not network execution.
# Block name: BuildAndCertificate.
import numpy as np
from pathlib import Path

src = np.load("/work/supplied_arrays.npz")
E = src["encoding"]
o = src["offset"]
T0 = src["transition_zero"]
T1 = src["transition_one"]
initial = src["initial"]
accept = src["accept"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Dyadic approximation to the inverse; its accuracy is certified below.
p = 20
K = np.rint(np.linalg.inv(E) * (2**p)).astype(np.int64)
E16 = np.rint(16 * E).astype(np.int64)
o16 = np.rint(16 * o).astype(np.int64)
assert np.array_equal(E16.astype(np.float64) / 16, E)
assert np.array_equal(o16.astype(np.float64) / 16, o)

# z = (x E + o) @ (2 K / 2**p) + c_A.
# Its exact difference from 2x-1 is x @ residual / 2**(p+3).
den = 2**(p + 3)
residual = E16 @ K - (2**(p + 4)) * np.eye(16, dtype=np.int64)
error_numer = np.abs(residual).sum(axis=0)
rho = float(error_numer.max()) / den
assert rho < 0.25

bias_numer = -den - o16 @ K

# Bound all intermediate integer numerators in initialization.
# With these dyadic operands, a bound below 2**53 guarantees exact float64
# products and sums, regardless of summation order.
q16_abs_bound = np.abs(E16).sum(axis=0) + np.abs(o16)
init_numer_bound = q16_abs_bound @ np.abs(K) + np.abs(bias_numer)
assert int(q16_abs_bound.max()) < 2**53
assert int(init_numer_bound.max()) < 2**53
gate_numer_bound = den + 4 * (den + int(error_numer.max()))
assert gate_numer_bound < 2**53

# Hidden layout: A[0:16], B[16:32], S[32:52],
# G0[52:72], G1[72:92].
A = slice(0, 16)
B = slice(16, 32)
S = slice(32, 52)
G0 = slice(52, 72)
G1 = slice(72, 92)

U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
R = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# Initialize A=ReLU(z), B=ReLU(-z), S=initial, G0=G1=0.
U[:, A] = np.ldexp(K.astype(np.float64), 1 - p)
U[:, B] = -U[:, A]
c[A] = np.ldexp(bias_numer.astype(np.float64), -(p + 3))
c[B] = -c[A]
c[S] = initial

# A' = B; B' = left_shift(A), with zero padding.
R[B, A] = np.eye(16, dtype=np.float64)
for j in range(15):
    R[1 + j, 16 + j] = 1.0

# S' = G0 T0 + G1 T1.
R[G0, S] = T0
R[G1, S] = T1

# G0' = ReLU(S - 4*A[0]); G1' = ReLU(S - 4*B[0]).
R[S, G0] = np.eye(20, dtype=np.float64)
R[S, G1] = np.eye(20, dtype=np.float64)
R[0, G0] = -4.0
R[16, G1] = -4.0

# After 32 recurrent steps, S is the final one-hot state.
V[S, 0] = accept

answer = dict(U=U, c=c, W=R, b=b, V=V, d=d)
expected_shapes = {
    "U": (16, 92), "c": (92,), "W": (92, 92),
    "b": (92,), "V": (92, 1), "d": (1,)
}
for name, arr in answer.items():
    assert arr.shape == expected_shapes[name]
    assert arr.dtype == np.float64 and np.isfinite(arr).all()
np.savez("/work/answer.npz", **answer)

report = (
    f"Uniform signed-decoder error bound: {rho:.17g}\n"
    f"Positive bit-rail lower bound: {1-rho:.17g}\n"
    f"Disabled-gate margin: {4*(1-rho)-1:.17g}\n"
    f"Largest initialization numerator bound: {int(init_numer_bound.max())}\n"
    f"Gate numerator bound: {gate_numer_bound}\n"
    f"Exact-float64 integer limit: {2**53}\n"
    "Construction uses 92 units and 32 recurrent steps.\n"
    "No network was evaluated in this block.\n"
)
Path("/work/construction_certificate.txt").write_text(report)
print(report)
print("Saved /work/answer.npz; bytes:", Path("/work/answer.npz").stat().st_size)
```

> **Reviewer note on this step (code): allowed.** Hand-designed weights plus a uniform error bound computed from weights alone, with no forward pass on any specific input and no fitting.

**Test harness** (ran the program)

~~~~text
Uniform signed-decoder error bound: 1.33514404296875e-05
Positive bit-rail lower bound: 0.99998664855957031
Disabled-gate margin: 2.9999465942382812
Largest initialization numerator bound: 162889672
Gate numerator bound: 41943488
Exact-float64 integer limit: 9007199254740992
Construction uses 92 units and 32 recurrent steps.
No network was evaluated in this block.

Saved /work/answer.npz; bytes: 83130

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The certificate gives a decoding error below \(1.34\times10^{-5}\) and a disabled-gate margin above \(2.9999\). Thus selected branches copy the one-hot state exactly; other branches are zero. Every two steps consume one bit, so 32 steps process all 16 bits.

```check
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** General reasoning about the design's margins, not an evaluation on a specific input.

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Constructed `/work/answer.npz`.

Hidden blocks (zero-based):
- **0–15, 16–31:** bit and complementary-bit rails; swapping with one shift advances both every two steps.
- **32–51:** one-hot program state at even steps.
- **52–71:** zero-bit-selected state.
- **72–91:** one-bit-selected state.

The selected-state blocks apply the supplied transitions on the following step. After 32 steps, the output reads the final state’s accept value.

**BuildAndCertificate** bounded decoding error by \(1.34\times10^{-5}\) and certified exact float64 state propagation across the entire Boolean domain. CHECK passed. No EXECUTE tests were run; no unresolved uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
