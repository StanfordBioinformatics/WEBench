# Conversation: Build a network that follows a state machine (14 states, 16 bits), case 04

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

**What Astra did:** The solver took the exact rational inverse of the 16x16 encoding and put it in U, with bias -offset·E^{-1}, so the first layer recovers the bits; c also loads the initial state into a 14-unit state block S. Two 16-unit banks A and B pass the bits back and forth, so each bit takes two recurrent steps. On the odd step, gate units compute G0_j=ReLU(S_j - bit) and G1_j=ReLU(S_j + bit - 1); on the even step they feed back into S through T0 and T1, and the output is V = accept on S, with a float rounding error bound of 5e-8 derived from the weights.

**Rule check (followed the rules):** The solver inverted the encoding, hand-built the DFA circuit, and certified the error with domain-wide bounds. No execution outside EXECUTE, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use two alternating bit-register banks and two transition-gate blocks, so each input bit takes exactly two recurrent steps. First I’ll inspect the supplied arrays and encoding.
```python
# WHY: Inspect only supplied weights and the affine encoding; no network is evaluated.
import os
import numpy as np
print("W type:", type(W))
if hasattr(W, "keys"):
    print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    if name in ("transition_zero", "transition_one"):
        print("row sums:", a.sum(axis=1))
        print("successors:", np.argmax(a, axis=1))
        print("binary:", bool(np.all((a == 0) | (a == 1))))
    elif name == "encoding":
        print("singular values:", np.linalg.svd(a, compute_uv=False))
        print("condition:", np.linalg.cond(a))
        print("range:", (a.min(), a.max()))
    else:
        print(a)
os.makedirs("/work", exist_ok=True)
np.savez("/work/supplied.npz", **{n: np.asarray(W[n]) for n in
    ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")})
```

> **Reviewer note on this step (code): allowed.** This block only inspects the supplied arrays and computes SVD and condition number; no network is run.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape (14, 14) dtype float64
row sums: [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
successors: [ 2  0  0  5  0  7  0  8 12 10  9 10  9  1]
binary: True
transition_one shape (14, 14) dtype float64
row sums: [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
successors: [ 7 11 10  3  0  2  8  6  1  4  6  0 11  0]
binary: True
initial shape (14,) dtype float64
[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
accept shape (14,) dtype float64
[0. 1. 1. 1. 0. 0. 1. 1. 0. 0. 1. 1. 0. 1.]
encoding shape (16, 16) dtype float64
singular values: [1.75974292 1.58652984 1.49084198 1.44256834 1.36178118 1.29712592
 1.18568981 1.09624664 1.0627831  0.99041432 0.86600038 0.82669177
 0.79455778 0.76129489 0.64237688 0.50887216]
condition: 3.458123819066091
range: (np.float64(-0.1875), np.float64(1.1875))
offset shape (16,) dtype float64
[ 0.25 -0.75  0.5   0.75  0.75 -0.5  -1.   -0.75  1.   -0.25  0.   -1.
  1.    0.75 -0.25 -0.5 ]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The encoding is well-conditioned. I’ll now build the 74-unit circuit and calculate a uniform floating-point error bound from its weights, without evaluating any input words.
```python
# WHY: Compile the DFA analytically and bound numerical error over the entire
# Boolean domain using exact affine residuals and operation-roundoff bounds.
# This does not compute network outputs or activations for particular inputs.
import numpy as np
import sympy as sp

z = np.load("/work/supplied.npz")
E, o = z["encoding"], z["offset"]
T0, T1 = z["transition_zero"], z["transition_one"]
initial, accept = z["initial"], z["accept"]

assert np.all(E * 16 == np.rint(E * 16))
assert np.all(o * 16 == np.rint(o * 16))
assert np.max(np.sum(np.abs(E * 16), axis=0) + np.abs(o * 16)) < 2**40

Er = sp.Matrix([[sp.Rational(float(v)) for v in row] for row in E])
orr = sp.Matrix(1, 16, [sp.Rational(float(v)) for v in o])
inv_exact = Er.inv()
inv = np.array(inv_exact.tolist(), dtype=np.float64)
invr = sp.Matrix([[sp.Rational(float(v)) for v in row] for row in inv])
bias_exact = -orr * invr
bias = np.array([float(v) for v in bias_exact], dtype=np.float64)
biasr = sp.Matrix(1, 16, [sp.Rational(float(v)) for v in bias])

# Layout: A[0:16], B[16:32], S[32:46], G0[46:60], G1[60:74].
U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
R = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, :16] = inv
c[:16] = bias
c[32:46] = initial

# At even times A holds the unread suffix; at odd times B holds it.
R[0:16, 16:32] = np.eye(16)
for j in range(15):
    R[16 + j + 1, j] = 1.0

# At even times S is active; at odd times the selected gate block is active.
for j in range(14):
    R[32 + j, 46 + j] = 1.0
    R[0, 46 + j] = -1.0
    R[32 + j, 60 + j] = 1.0
    R[0, 60 + j] = 1.0
    b[60 + j] = -1.0
R[46:60, 32:46] = T0
R[60:74, 32:46] = T1
V[32:46, 0] = accept
np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact residual of the stored decoder, bounded over x in [0,1]^16.
F = Er * invr - sp.eye(16)
r = orr * invr + biasr
affine_bounds = []
for j in range(16):
    lo = r[j] + sum(min(F[i, j], 0) for i in range(16))
    hi = r[j] + sum(max(F[i, j], 0) for i in range(16))
    affine_bounds.append(max(abs(lo), abs(hi)))
affine_bound = max(affine_bounds)

# q is exactly representable: all contributing terms are small multiples of 1/16.
qlo = o + np.minimum(E, 0).sum(axis=0)
qhi = o + np.maximum(E, 0).sum(axis=0)
qabs = np.maximum(np.abs(qlo), np.abs(qhi))
qabsr = [sp.Rational(float(v)) for v in qabs]
u = sp.Rational(1, 2**53)
def gamma(n):
    return n*u/(1-n*u)

decoder_bounds = []
for j in range(16):
    dot_abs = sum(qabsr[i] * abs(invr[i, j]) for i in range(16))
    roundoff = gamma(16)*dot_abs + u*((1+gamma(16))*dot_abs + abs(biasr[j]))
    decoder_bounds.append(affine_bounds[j] + roundoff)
eps = max(decoder_bounds)

# Generic L1 error certificate, using 74-term dot-product bounds even for
# sparse recurrent columns. Inactive banks stay exactly zero.
err = sp.Rational(0)
for _ in range(16):
    gate_round = gamma(75) * (2*(1+err) + 28*(1+eps) + 14)
    gate_err = 2*err + 28*eps + gate_round
    err = gate_err + gamma(74)*(1+gate_err)
output_bound = err + gamma(74)*(1+err)

print("Exact-affine decoder residual bound:", float(affine_bound))
print("Decoder error including rounding:", float(eps))
print("Uniform output error certificate:", float(output_bound))
print("Certificate below 1e-7:", bool(output_bound < sp.Rational(1, 10**7)))
print("Written: /work/answer.npz")
np.savez("/work/error_certificate.npz",
         affine_bound=np.array(float(affine_bound)),
         decoder_bound=np.array(float(eps)),
         output_bound=np.array(float(output_bound)))
```

> **Reviewer note on this step (code): allowed.** Weights are written analytically from the DFA and the exact encoding inverse, and the error is bounded over the whole [0,1]^16 domain, with no forward pass on a specific input and no fitting.

**Test harness** (ran the program)

~~~~text
Exact-affine decoder residual bound: 1.4311468676808659e-16
Decoder error including rounding: 1.4074387049990233e-14
Uniform output error certificate: 5.037493336566074e-08
Certificate below 1e-7: True
Written: /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The construction block gives a uniform error bound of \(5.04\times10^{-8}\), below tolerance. Each pair of recurrent steps consumes one bit; after 32 steps, the state block holds the final DFA state. I’ll check the file format now.
```check
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** The text restates the weight-derived certificate and contains no per-input calculation.

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Hidden blocks:
- **A, B (16 each):** alternating registers that shift through the input bits.
- **S (14):** DFA state, active on even steps.
- **G₀, G₁ (14 each):** ReLU gates selecting the zero/one transition; the next step applies the supplied transition matrices.

Initialization reverses the affine encoding. After 32 steps, the output reads `S @ accept`.

The weights-only construction block certified error below \(5.04\times10^{-8}\). CHECK passed. No behavioral executions were run; no unresolved design uncertainties remain.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
