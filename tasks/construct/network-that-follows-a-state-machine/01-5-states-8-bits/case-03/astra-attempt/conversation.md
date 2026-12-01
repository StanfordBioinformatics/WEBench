# Conversation: Build a network that follows a state machine (5 states, 8 bits), case 03

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Inverted the encoding exactly (sympy rational inverse) into U with offset-cancelling bias c, so the input lands in a 16-unit interleaved shift register [x0,0,x1,0,...]. It also initialises the 5 state units to initial. Each two-step cycle forms z_i=ReLU(s_i-head) and o_i=ReLU(s_i+head-1), then s_next=z@T0+o@T1, with V=accept; a floating-point roundoff bound (6.2e-11) was computed analytically instead of running anything.

**Rule check (followed the rules):** The solver built the recurrent circuit directly from the transition matrices and the inverted encoding, then certified a uniform error bound from weight magnitudes. No forward pass was computed outside EXECUTE and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use two recurrent steps per bit: one selects the zero/one branch, and the next applies its transition. A 16-unit shift register will supply the eight bits, separated by zeros.
```python
# WHY: Inspect the supplied program and affine encoding to construct weights directly from them.
import numpy as np
from pathlib import Path

print("W type:", type(W))
if hasattr(W, "keys"):
    print("W keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding rank:", np.linalg.matrix_rank(E))
print("encoding condition number:", np.linalg.cond(E))
```


The inspection block checks the program arrays and whether the affine encoding can be inverted.

> **Reviewer note on this step (code): allowed.** The block only prints the supplied arrays and computes the rank and condition number of the encoding; no network is run.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape (5, 5) dtype float64
[[0. 0. 0. 1. 0.]
 [1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1.]
 [1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1.]]
transition_one shape (5, 5) dtype float64
[[0. 0. 1. 0. 0.]
 [0. 0. 1. 0. 0.]
 [0. 0. 1. 0. 0.]
 [1. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0.]]
initial shape (5,) dtype float64
[0. 1. 0. 0. 0.]
accept shape (5,) dtype float64
[0. 0. 0. 0. 1.]
encoding shape (8, 8) dtype float64
[[ 1.25   0.375 -0.25   0.375  0.     0.375  0.375 -0.375]
 [ 0.25   1.25  -0.25   0.375  0.     0.125  0.125  0.   ]
 [ 0.125 -0.125  1.375  0.375 -0.125 -0.25  -0.125  0.25 ]
 [-0.125  0.     0.25   1.375 -0.25   0.375  0.25  -0.25 ]
 [-0.125  0.     0.375  0.25   1.125 -0.125 -0.25   0.375]
 [ 0.375  0.25  -0.25   0.375 -0.125  1.     0.375  0.125]
 [ 0.375  0.25   0.     0.125  0.125 -0.25   0.75   0.   ]
 [ 0.25  -0.25   0.125  0.375 -0.125  0.     0.25   0.625]]
offset shape (8,) dtype float64
[-0.75  0.25 -0.75  0.75  0.5  -0.25 -0.25  0.25]
encoding rank: 8
encoding condition number: 5.159440012394867

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Units 0–15 will shift the interleaved bits. Units 16–20 hold the state, and units 21–30 select its zero/one branches. I’ll write this circuit and bound roundoff over the entire Boolean domain.
```python
# WHY: Compile the supplied transitions directly into a two-phase ReLU circuit,
# and certify a uniform numerical-error bound using weights and domain invariants.
import numpy as np
import sympy as sp
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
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

def exact_matrix(a):
    a = np.asarray(a)
    return sp.Matrix(a.shape[0], a.shape[1],
                     lambda i, j: sp.Rational(float(a[i, j])))

Er = exact_matrix(E)
offset_r = exact_matrix(offset.reshape(1, -1))

U = np.zeros((8, 31), dtype=np.float64)
c = np.zeros(31, dtype=np.float64)
Wr = np.zeros((31, 31), dtype=np.float64)
b = np.zeros(31, dtype=np.float64)
V = np.zeros((31, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# Initialization: [x0,0,x1,0,...,x7,0], initial state, zero branches.
U[:, 0:16:2] = np.array(Er.inv().tolist(), dtype=np.float64)
Ur = exact_matrix(U)
bias_exact = -offset_r * Ur
for j in range(0, 16, 2):
    c[j] = float(bias_exact[0, j])
c[16:21] = initial

# Shift one register position per recurrence.
for j in range(15):
    Wr[j + 1, j] = 1.0

# Branches: z_i = ReLU(s_i - head), o_i = ReLU(s_i + head - 1).
for i in range(5):
    Wr[16 + i, 21 + i] = 1.0
    Wr[0, 21 + i] = -1.0
    Wr[16 + i, 26 + i] = 1.0
    Wr[0, 26 + i] = 1.0
b[26:31] = -1.0

# State: s_next = z @ T0 + o @ T1.
Wr[21:26, 16:21] = T0
Wr[26:31, 16:21] = T1
V[16:21, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=Wr, b=b, V=V, d=d)

# Exact coefficient residual relative to ideal initialization.
P = np.zeros((8, 31), dtype=np.float64)
for i in range(8):
    P[i, 2*i] = 1.0
k = np.zeros(31, dtype=np.float64)
k[16:21] = initial
R = Er * Ur - exact_matrix(P)
r = offset_r * Ur + exact_matrix((c-k).reshape(1, -1))
algebraic_error = np.array([
    float(sum(abs(R[i, j]) for i in range(8)) + abs(r[0, j]))
    for j in range(31)
])

# Global error bounds, not activations for any particular input.
# The exact circuit invariant is that all hidden coordinates are Boolean:
# even times have a one-hot state and zero branches; odd times the reverse.
u = np.finfo(np.float64).eps / 2
def gamma(n):
    return n*u / (1-n*u)

absU = np.abs(U)
q_magnitude = np.abs(E).sum(axis=0) + np.abs(offset)
q_error = 2*gamma(9)*q_magnitude
init_roundoff = 2*gamma(9)*(
    (q_magnitude + q_error) @ absU + np.abs(c)
)
error = 2*(algebraic_error + q_error @ absU + init_roundoff)
initial_error_bound = float(error.max())

absW = np.abs(Wr)
for _ in range(16):
    affine_roundoff = 2*gamma(32)*(
        (np.ones(31) + error) @ absW + np.abs(b)
    )
    error = (error @ absW + affine_roundoff) * (1 + 1e-12)

output_roundoff = 2*gamma(32)*(
    (np.ones(31) + error) @ np.abs(V) + np.abs(d)
)
output_error_bound = float(
    ((error @ np.abs(V) + output_roundoff) * (1 + 1e-12))[0]
)
assert output_error_bound < 1e-7

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in (U, c, Wr, b, V, d)))
print("Maximum exact affine coefficient-error bound:",
      float(algebraic_error.max()))
print("Uniform initialization error bound:", initial_error_bound)
print("Uniform final output error bound:", output_error_bound)
print("No network executions or behavioral fitting performed.")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated design using the exact inverse of the encoding, and the roundoff bound uses only absolute weight magnitudes over the whole domain, with no forward pass on any specific input and no fitting.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Parameter count: 1303
Maximum exact affine coefficient-error bound: 2.949029909160572e-16
Uniform initialization error bound: 1.0097618289310064e-13
Uniform final output error bound: 6.166156515282789e-11
No network executions or behavioral fitting performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The construction/certificate block gives a uniform output-error bound of \(6.17\times10^{-11}\), below \(10^{-7}\). Each two-step cycle consumes one bit, so 16 steps process all eight. I’ll check the submission format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

- **Units 0–15:** shift `[x₀,0,…,x₇,0]`.
- **Units 16–20:** hold the one-hot program state on even steps.
- **Units 21–25 / 26–30:** select zero/one branches on odd steps; the next step applies their transition matrices.
- **Readout:** applies `accept` after all eight bits.

The construction/certificate block bounded output error by \(6.17\times10^{-11}\). CHECK confirmed valid format. No network executions were performed; no unresolved design uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
