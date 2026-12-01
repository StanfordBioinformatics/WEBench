# Conversation: Build a network that follows a state machine (20 states, 16 bits), case 01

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

**What Astra did:** Solver inverted the encoding exactly (sympy rational inverse) into U/c so a 16-unit register holds the bits, and set c so the state block starts at 0.5*initial. The recurrent W uses two gate banks, ReLU(S - bit) and ReLU(S + bit - 1), as state-AND-bit products, which feed back into S via T0/T1 (OR/copy). Two alternating 16-unit registers shift so that one bit is consumed every two steps, and V reads out 2*accept on S; it then proved a floating-point error bound analytically.

**Rule check (followed the rules):** The solver hand-compiled the automaton from a stated design and certified it with weight-only rounding and affine bounds. No network was evaluated outside EXECUTE and nothing was fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the supplied arrays, then build a two-phase circuit that consumes one bit every two recurrent steps.
```python
# WHY: Inspect the supplied program and encoding, without evaluating a network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Available arrays:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", np.min(a), "max", np.max(a))
T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
s0 = np.asarray(W["initial"], dtype=np.float64)
acc = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
off = np.asarray(W["offset"], dtype=np.float64)
print("Zero transitions:", np.argmax(T0, axis=1).tolist())
print("One transitions:", np.argmax(T1, axis=1).tolist())
print("Initial state:", np.flatnonzero(s0).tolist())
print("Accepting states:", np.flatnonzero(acc).tolist())
print("Transition/initial one-hot:",
      np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1),
      np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1),
      np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1)
print("Encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("Encoding condition number:", np.linalg.cond(E))
np.savez("/work/program_arrays.npz", transition_zero=T0, transition_one=T1,
         initial=s0, accept=acc, encoding=E, offset=off)
```


The inspection also checks whether the encoding can be inverted accurately.

> **Reviewer note on this step (code): allowed.** The block only inspects the supplied arrays and computes the SVD of the encoding; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
Available arrays: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape (20, 20) dtype float64 min 0.0 max 1.0
transition_one shape (20, 20) dtype float64 min 0.0 max 1.0
initial shape (20,) dtype float64 min 0.0 max 1.0
accept shape (20,) dtype float64 min 0.0 max 1.0
encoding shape (16, 16) dtype float64 min -0.1875 max 1.1875
offset shape (16,) dtype float64 min -1.0 max 1.0
Zero transitions: [8, 5, 12, 0, 1, 11, 14, 8, 7, 6, 16, 16, 11, 11, 16, 4, 19, 18, 10, 3]
One transitions: [5, 2, 3, 0, 12, 0, 14, 18, 8, 9, 10, 19, 19, 6, 7, 14, 12, 7, 12, 9]
Initial state: [1]
Accepting states: [1, 2, 5, 7, 9, 10, 11, 12, 13, 14, 15, 18, 19]
Transition/initial one-hot: True True True
Encoding singular values: [1.76669539 1.57217125 1.53657894 1.42938374 1.37279416 1.23507267
 1.1885249  1.11533187 1.01216807 0.95303311 0.87215618 0.84748501
 0.75898872 0.69742185 0.54206194 0.50816855]
Encoding condition number: 3.476593292290199

[passes left 50 of 50; replies left 89 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 2: Astra

I’ll use 20 half-amplitude state units, two 20-unit transition gates, and two 16-unit bit registers. Alternating registers consume one bit every two steps; the half-amplitude state gives inactive gates a numerical margin.
```python
# WHY: Compile the stated two-phase circuit and bound its error uniformly
# over the Boolean cube using weight-derived affine and rounding bounds.
import json
import numpy as np
import sympy as sp

p = np.load("/work/program_arrays.npz")
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
E, offset = p["encoding"], p["offset"]

def rational_matrix(a):
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

Er = rational_matrix(E)
orr = rational_matrix(offset[None, :])
inverse_exact = Er.inv()
A = np.array(inverse_exact.tolist(), dtype=np.float64)
Ar = rational_matrix(A)
bias_exact = -orr * Ar
decode_bias = np.array(bias_exact.tolist(), dtype=np.float64).reshape(16)

# Layout: S[0:20], G0[20:40], G1[40:60], A[60:76], B[76:92].
S, G0, G1, RA, RB = 0, 20, 40, 60, 76
U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
Wr = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, RA:RA+16] = A
c[RA:RA+16] = decode_bias
c[S:S+20] = 0.5 * initial

# S' = G0 @ T0 + G1 @ T1.
Wr[G0:G0+20, S:S+20] = T0
Wr[G1:G1+20, S:S+20] = T1

# G0' = ReLU(S - A[0]); G1' = ReLU(S + A[0] - 1).
Wr[S:S+20, G0:G0+20] = np.eye(20)
Wr[S:S+20, G1:G1+20] = np.eye(20)
Wr[RA, G0:G0+20] = -1.0
Wr[RA, G1:G1+20] = 1.0
b[G1:G1+20] = -1.0

# A' = B; B'[i] = A[i+1], with zero padding.
Wr[RB:RB+16, RA:RA+16] = np.eye(16)
for i in range(15):
    Wr[RA+i+1, RB+i] = 1.0

V[S:S+20, 0] = 2.0 * accept
np.savez("/work/answer.npz", U=U, c=c, W=Wr, b=b, V=V, d=d)

# Exact rational residual of the stored float64 affine decoder.
R = Er * Ar - sp.eye(16)
r = orr * Ar + rational_matrix(decode_bias[None, :])
affine_bounds = []
for j in range(16):
    lo = r[0, j] + sum(min(sp.S.Zero, R[i, j]) for i in range(16))
    hi = r[0, j] + sum(max(sp.S.Zero, R[i, j]) for i in range(16))
    affine_bounds.append(np.nextafter(float(max(abs(lo), abs(hi))), np.inf))
affine_bounds = np.array(affine_bounds)

# Standard floating-point gamma bounds, with generous operation counts.
unit_roundoff = np.finfo(np.float64).eps / 2
def gamma(n):
    return n * unit_roundoff / (1 - n * unit_roundoff)

g_init = gamma(64)
q_abs_bound = np.sum(np.abs(E), axis=0) + np.abs(offset)
q_round_bound = g_init * q_abs_bound
decoded_error = (
    affine_bounds
    + q_round_bound @ np.abs(A)
    + g_init * ((q_abs_bound + q_round_bound) @ np.abs(A)
                + np.abs(decode_bias))
)
# Factor two covers rounding in evaluating these nonnegative bounds.
delta = 2.0 * float(np.max(decoded_error))

# ReLU does not increase the decoder error. Shift copies are exact.
# Assuming ||S||_1 <= .6 and delta < .01, the wrong gate bank stays
# strictly negative. The selected bank changes each coordinate by at
# most delta plus its rounding error. Transition matrices contract l1.
g_rec = gamma(256)
gate_round_bound = 2.7 * g_rec
transition_round_l1 = 20 * 0.7 * g_rec
per_bit_error = 20 * delta + 20 * gate_round_bound + transition_round_l1
state_error_bound = 16 * per_bit_error
output_error_bound = 2 * state_error_bound + 1.2 * g_rec

assert delta < 0.01
assert 20 * delta + 20 * gate_round_bound < 0.1
assert state_error_bound < 0.1  # Closes the ||S||_1 <= .6 induction.
assert output_error_bound < 1e-7
assert all(a.dtype == np.float64 for a in (U, c, Wr, b, V, d))
assert sum(a.size for a in (U, c, Wr, b, V, d)) == 10213

certificate = {
    "exact_affine_decoder_error_bound": float(np.max(affine_bounds)),
    "floating_point_decoder_error_bound": delta,
    "state_l1_error_bound_after_16_bits": state_error_bound,
    "uniform_output_error_bound": output_error_bound,
}
with open("/work/analytic_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Wrote /work/answer.npz; no network evaluations were performed.")
```

> **Reviewer note on this step (code): allowed.** Weights come from a stated analytic design (exact inverse of the encoding plus a gated automaton), and the error bounds are computed from weights only, uniformly over the domain, with no forward pass on a specific input and no fitting.

> **Reviewer note on this step (text): allowed.** This describes the design and does not compute outputs for specific inputs.

**Test harness** (ran the program)

~~~~text
{
  "exact_affine_decoder_error_bound": 2.376571162088226e-16,
  "floating_point_decoder_error_bound": 3.372492256675014e-13,
  "state_l1_error_bound_after_16_bits": 1.388425720738809e-10,
  "uniform_output_error_bound": 2.777192501990783e-10
}
Wrote /work/answer.npz; no network evaluations were performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 3: Astra

The weight-derived bound is \(2.78\times10^{-10}\), below the \(10^{-7}\) tolerance. After 32 steps, the state block has processed all 16 bits. I’ll now check the file format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

Hidden blocks (zero-based):
- **0–19:** half-amplitude automaton state.
- **20–39:** zero-bit gates, \(\mathrm{ReLU}(S_i-A_0)\).
- **40–59:** one-bit gates, \(\mathrm{ReLU}(S_i+A_0-1)\).
- **60–75, 76–91:** alternating bit registers, advancing one coordinate every two steps.

The readout doubles accepting-state mass after all 16 bits.

The compiler/bound block established a uniform error bound of \(2.78\times10^{-10}\), meeting tolerance. CHECK passed. No network evaluations were run; no unresolved issues remain.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
