# Conversation: Build a network that follows a state machine (7 states, 12 bits), case 02

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 8 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver inverted the integer-scaled encoding (E=M/8) exactly via the adjugate K=|det M| M^{-1}, so U,c decode q into a scaled bit queue; W implements two alternating 12-unit shift registers, a 7-unit state bank, and two 7-unit gate banks Z_i=ReLU(S_i-A_0), O_i=ReLU(S_i+A_0-D) that are summed back through T0/T1 (two steps per bit). It certified exact float64 arithmetic with integer bounds, then rescaled hidden units by 2^-38 (readout inversely) to pass the coefficient-magnitude format check.

**Rule check (followed the rules):** The solver compiled the automaton analytically and rescaled the weights, using only weight algebra and domain-wide interval bounds. No network was run outside EXECUTE and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the supplied automaton and encoding, then design a tied recurrence algebraically without fitting to examples.

```python
# WHY: Inspect the supplied program and affine encoding to design an exact compiler.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("Encoding condition number:", np.linalg.cond(np.asarray(W["encoding"])))
print("Work files:", [str(p) for p in Path("/work").iterdir()])
```

> **Reviewer note on this step (code): allowed.** The block only reads and prints the supplied arrays and a condition number; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (7, 7) float64
[[0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 1. 0. 0.]]
transition_one (7, 7) float64
[[1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0.]
 [1. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0.]]
initial (7,) float64
[1. 0. 0. 0. 0. 0. 0.]
accept (7,) float64
[0. 1. 1. 0. 0. 1. 0.]
encoding (12, 12) float64
[[ 0.75   0.25   0.25   0.     0.25  -0.125 -0.375  0.125  0.125  0.375
  -0.125 -0.25 ]
 [-0.125  1.    -0.125 -0.25   0.375  0.    -0.125  0.375 -0.375  0.
   0.    -0.25 ]
 [-0.375  0.     1.     0.125 -0.25   0.    -0.125 -0.25   0.375  0.
   0.125 -0.25 ]
 [ 0.375 -0.375 -0.25   1.25   0.125  0.25  -0.25  -0.375  0.125  0.125
   0.125  0.375]
 [ 0.25  -0.25   0.25   0.     0.875 -0.25   0.125  0.125 -0.375 -0.125
   0.375 -0.125]
 [ 0.    -0.125  0.125  0.    -0.125  1.25   0.25  -0.25  -0.25  -0.125
   0.375 -0.375]
 [-0.125  0.375 -0.125  0.25  -0.375  0.25   1.125 -0.25   0.375  0.25
  -0.25  -0.125]
 [-0.25   0.125 -0.375  0.375  0.    -0.375  0.375  1.25   0.25   0.
   0.25  -0.25 ]
 [-0.375  0.     0.    -0.375 -0.125  0.375 -0.375 -0.125  1.375 -0.25
  -0.25   0.125]
 [-0.375  0.125  0.    -0.125  0.375  0.25  -0.375  0.375 -0.25   0.75
  -0.125 -0.125]
 [ 0.125  0.25  -0.125 -0.125 -0.25   0.125  0.25   0.     0.125  0.125
   0.75  -0.25 ]
 [-0.25   0.125  0.     0.    -0.125  0.125 -0.375  0.     0.     0.
  -0.125  1.   ]]
offset (12,) float64
[-0.25  0.5  -0.5   0.5   0.    0.5   0.5   0.25  1.    0.25  1.   -0.5 ]
Encoding condition number: 4.262763839345088
Work files: ['/work/_public.npz', '/work/_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 2: Astra

I’ll use two alternating 12-unit bit queues, a 7-unit state bank, and two 7-unit transition-gate banks. An integer-scaled decoder will undo the encoding; the code below checks that internal arithmetic stays exactly representable in float64.

```python
# WHY: Compile the automaton algebraically and certify arithmetic bounds over the whole Boolean domain; no network is run.
import numpy as np
import sympy as sp
from fractions import Fraction
from pathlib import Path

E = np.asarray(W["encoding"])
offset = np.asarray(W["offset"])
T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
initial = np.asarray(W["initial"])
accept = np.asarray(W["accept"])

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
assert np.all(8 * E == np.rint(8 * E))
assert np.all(8 * offset == np.rint(8 * offset))

# E = M/8. With K = |det(M)| M^{-1}, E(8K) = D I.
M = sp.Matrix([[int(8 * E[i, j]) for j in range(12)] for i in range(12)])
offset8 = [int(8 * z) for z in offset]
determinant = int(M.det())
assert determinant != 0
D = abs(determinant)
K = D * M.inv()
assert all(z.q == 1 for z in K)
assert M * K == D * sp.eye(12)
decoder = 8 * K
decoder_bias = -sp.Matrix([offset8]) * K

# Bound every decoder product and partial sum using exact integer intervals.
lower8 = [
    offset8[j] + sum(min(int(M[i, j]), 0) for i in range(12))
    for j in range(12)
]
upper8 = [
    offset8[j] + sum(max(int(M[i, j]), 0) for i in range(12))
    for j in range(12)
]
q_abs8 = [max(abs(lo), abs(hi)) for lo, hi in zip(lower8, upper8)]
decoder_bounds = [
    sum(q_abs8[i] * abs(int(K[i, j])) for i in range(12))
    + abs(int(decoder_bias[0, j]))
    for j in range(12)
]
coefficient_bound = max(
    D,
    max(abs(int(z)) for z in decoder),
    max(abs(int(z)) for z in decoder_bias),
)
assert coefficient_bound < 2**53
assert max(decoder_bounds) < 2**53

# Layout: A[0:12], B[12:24], S[24:31], Z[31:38], O[38:45].
A = np.arange(0, 12)
B = np.arange(12, 24)
S = np.arange(24, 31)
Z = np.arange(31, 38)
O = np.arange(38, 45)

U = np.zeros((12, 45), dtype=np.float64)
c = np.zeros(45, dtype=np.float64)
R = np.zeros((45, 45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
V = np.zeros((45, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, A] = np.array(decoder.tolist(), dtype=np.float64)
c[A] = np.array(decoder_bias.tolist(), dtype=np.float64).reshape(12)
c[S] = D * initial

# B' = A; A' = left_shift(B), padded with zero.
R[A, B] = 1.0
R[B[1:], A[:-1]] = 1.0

# S' = Z T0 + O T1.
R[np.ix_(Z, S)] = T0
R[np.ix_(O, S)] = T1

# Z_i' = ReLU(S_i - A_0).
# O_i' = ReLU(S_i + A_0 - D).
R[S, Z] = 1.0
R[A[0], Z] = -1.0
R[S, O] = 1.0
R[A[0], O] = 1.0
b[O] = -float(D)

recurrence_bound = max(
    D * sum(abs(int(R[i, j])) for i in range(45)) + abs(int(b[j]))
    for j in range(45)
)
assert recurrence_bound < 2**53

inverse_scale = float(1.0 / float(D))
V[S, 0] = accept * inverse_scale

# The invariant gives exactly one nonzero state coordinate, equal to D.
# Thus only the reciprocal coefficient and one output multiplication round.
normalization_error = abs(D * Fraction.from_float(inverse_scale) - 1)
unit_roundoff = Fraction(1, 2**53)
output_error_bound = normalization_error + unit_roundoff * (1 + normalization_error)
assert output_error_bound < Fraction(1, 10**7)

params = dict(U=U, c=c, W=R, b=b, V=V, d=d)
expected_shapes = {
    "U": (12, 45), "c": (45,), "W": (45, 45),
    "b": (45,), "V": (45, 1), "d": (1,)
}
for name, value in params.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
np.savez("/work/answer.npz", **params)

report = (
    f"Scale D: {D}\n"
    f"Largest integer coefficient: {coefficient_bound}\n"
    f"Decoder absolute-sum bound: {max(decoder_bounds)}\n"
    f"Recurrence absolute-sum bound: {recurrence_bound}\n"
    f"Exact-integer limit: {2**53}\n"
    f"Readout normalization error: {float(normalization_error):.17g}\n"
    f"Certified output error bound: {float(output_error_bound):.17g}\n"
    "No networks or input-specific activations were evaluated.\n"
)
Path("/work/arithmetic_certificate.txt").write_text(report)
print(report)
print("Wrote /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The weights are built from the stated automaton design using the exact encoding inverse, with interval bounds over the whole Boolean domain; there is no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
Scale D: 240544061027
Largest integer coefficient: 305157650120
Decoder absolute-sum bound: 2436353305297
Recurrence absolute-sum bound: 962176244108
Exact-integer limit: 9007199254740992
Readout normalization error: 6.6426911576807857e-17
Certified output error bound: 1.7744921403932351e-16
No networks or input-specific activations were evaluated.

Wrote /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 3: Astra

The compiler block certified exact internal arithmetic and an output-error bound of \(1.78\times10^{-16}\). Two recurrent steps consume each bit, so 24 steps process all 12 bits. I’ll check the file format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: format errors: ValueError: invalid finite bounded array U, expected (12, 45)
[passes left 50 of 50; replies left 87 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 4: Astra

The checker rejected the large decoder coefficients. I’ll rescale every hidden unit by \(2^{-38}\) and rescale the readout inversely. This preserves the function and exact dyadic arithmetic while making all coefficients small.

```python
# WHY: Apply a function-preserving power-of-two rescaling to satisfy the format checker’s coefficient bound.
import numpy as np
from fractions import Fraction
from pathlib import Path

with np.load("/work/answer.npz") as f:
    old = {name: f[name].copy() for name in f.files}

D = int(-old["b"][38])
exponent = D.bit_length()
assert exponent == 38

params = {name: value.copy() for name, value in old.items()}
for name in ("U", "c", "b"):
    params[name] = np.ldexp(old[name], -exponent)
    assert np.array_equal(np.ldexp(params[name], exponent), old[name])

params["V"] = np.ldexp(old["V"], exponent)
assert np.array_equal(np.ldexp(params["V"], -exponent), old["V"])

hidden_scale = float(np.ldexp(float(D), -exponent))
readout_coefficient = float(params["V"][25, 0])
normalization_error = abs(
    Fraction.from_float(hidden_scale)
    * Fraction.from_float(readout_coefficient) - 1
)
u = Fraction(1, 2**53)
output_error_bound = normalization_error + u * (1 + normalization_error)
assert output_error_bound < Fraction(1, 10**7)

for name, value in params.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value)) < 2.0
    print(name, value.shape, "maximum magnitude:", float(np.max(np.abs(value))))

np.savez("/work/answer.npz", **params)
report = (
    f"Common hidden-unit rescaling: 2^-{exponent}\n"
    f"Scaled one-hot magnitude: {hidden_scale:.17g}\n"
    "The previous integer bounds now bound numerators on this dyadic lattice.\n"
    "All internal computations remain exactly representable in float64.\n"
    f"Certified output error bound: {float(output_error_bound):.17g}\n"
    "No network evaluations were performed.\n"
)
with Path("/work/arithmetic_certificate.txt").open("a") as f:
    f.write("\n" + report)
print(report)
```

> **Reviewer note on this step (code): allowed.** This is a function-preserving power-of-two rescaling of weights, computed from the weights alone.

**Test harness** (ran the program)

~~~~text
U (12, 45) maximum magnitude: 0.9537033363012597
c (45,) maximum magnitude: 1.110157063958468
W (45, 45) maximum magnitude: 1.0
b (45,) maximum magnitude: 0.8750941961880017
V (45, 1) maximum magnitude: 1.1427341243446711
d (1,) maximum magnitude: 0.0
Common hidden-unit rescaling: 2^-38
Scaled one-hot magnitude: 0.87509419618800166
The previous integer bounds now bound numerators on this dyadic lattice.
All internal computations remain exactly representable in float64.
Certified output error bound: 1.7744921403932351e-16
No network evaluations were performed.


[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

All coefficient magnitudes are now below 1.143, and the certified error bound is unchanged. I’ll recheck the format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

Hidden blocks, zero-based:
- **0–11:** scaled remaining-bit queue.
- **12–23:** delayed queue copy.
- **24–30:** one-hot automaton state on even steps.
- **31–37:** zero-bit gated state.
- **38–44:** one-bit gated state.

Two updates consume each bit; the readout returns acceptance. The compiler and rescaling blocks certified exact internal arithmetic and error below \(1.78\times10^{-16}\).

Format CHECK passed. No network evaluations were run; no remaining design uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
