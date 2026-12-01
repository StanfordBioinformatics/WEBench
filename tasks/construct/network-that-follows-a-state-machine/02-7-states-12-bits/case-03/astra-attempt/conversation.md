# Conversation: Build a network that follows a state machine (7 states, 12 bits), case 03

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver inverted the encoding (U = E^-1, c = -offset·E^-1) to load the 12 bits into alternating slots of a 24-unit left-shift register and set the 7 state units to initial. Odd steps compute gate units G0=ReLU(S-R0) and G1=ReLU(S+R0-1), which are the state-AND-bit products. Even steps assemble S'=G0·T0+G1·T1, and V reads accept from S after 24 steps; a rational float-error bound was certified.

**Rule check (followed the rules):** The solver wrote the weights from a stated clocked shift-register/gate design and certified an error bound symbolically from the weights. It ran no forward pass on any specific input and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the supplied matrices, then design a clocked finite-state simulation without fitting to examples.

```python
# WHY: Locate and inspect the supplied program and encoding arrays; no network is evaluated.
import os
import numpy as np
print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
            if name in W:
                a = np.asarray(W[name])
                print(name, a.shape, a.dtype, "\n", a)
print("/work files:", os.listdir("/work"))
```


I’ll inspect the supplied arrays before designing the recurrent circuit.

```python
# WHY: Inspect the supplied program and encoding arrays without evaluating a network.
import os
import numpy as np
print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
            if name in W:
                a = np.asarray(W[name])
                print(name, a.shape, a.dtype, "\n", a)
print("/work files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** The harness did not run these blocks (two blocks in one reply), and they only print the supplied arrays.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the supplied arrays before designing the recurrent circuit.

```python
# WHY: Inspect the supplied program and encoding arrays without evaluating a network.
import os
import numpy as np
print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
            if name in W:
                a = np.asarray(W[name])
                print(name, a.shape, a.dtype, "\n", a)
print("/work files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** It only inspects the supplied arrays; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W available: True
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (7, 7) float64 
 [[0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 1. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0.]
 [1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0.]]
transition_one (7, 7) float64 
 [[0. 0. 0. 0. 0. 0. 1.]
 [1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 1.]
 [0. 1. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0.]]
initial (7,) float64 
 [0. 0. 0. 0. 1. 0. 0.]
accept (7,) float64 
 [0. 1. 1. 1. 0. 1. 0.]
encoding (12, 12) float64 
 [[ 0.75   0.375  0.375  0.375  0.375  0.125  0.     0.375  0.     0.
  -0.25   0.375]
 [-0.125  0.875  0.375 -0.375  0.375  0.25   0.375  0.375 -0.375 -0.25
  -0.125 -0.125]
 [-0.25  -0.125  1.125  0.375 -0.25   0.25   0.375 -0.25   0.375 -0.375
   0.375 -0.375]
 [ 0.    -0.375 -0.125  1.125 -0.375  0.125 -0.125  0.125 -0.125 -0.25
   0.375 -0.375]
 [ 0.125 -0.25  -0.125  0.     0.625  0.125  0.25   0.     0.25  -0.125
  -0.125  0.125]
 [ 0.375 -0.125  0.25   0.125  0.125  0.875  0.125  0.125 -0.125 -0.375
  -0.375 -0.125]
 [ 0.375 -0.375 -0.375  0.    -0.125  0.25   0.875 -0.25  -0.125  0.375
  -0.375  0.25 ]
 [ 0.375 -0.25  -0.125 -0.125 -0.375  0.     0.375  1.    -0.375  0.25
   0.     0.125]
 [-0.125  0.25   0.125  0.    -0.375  0.125 -0.375 -0.25   0.75   0.375
   0.375 -0.25 ]
 [-0.125 -0.375  0.375  0.125  0.25  -0.25  -0.125 -0.375 -0.25   0.875
   0.375  0.375]
 [ 0.    -0.375  0.25  -0.375 -0.375 -0.25   0.125  0.375 -0.375 -0.125
   1.125 -0.125]
 [-0.25   0.375 -0.125  0.125  0.    -0.25  -0.375 -0.25   0.125 -0.25
   0.     1.   ]]
offset (12,) float64 
 [ 1.   -0.25 -0.75 -0.25  0.25 -0.25 -0.75  0.75  0.5   0.75  0.25  0.75]
/work files: ['_public.npz', '_block.py']

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use 24 alternating bit/dummy shift-register units, seven state units, and two seven-unit transition gates. Odd steps select a transition; even steps assemble the new state. Thus 24 steps consume all 12 bits.

```python
# WHY: Build the stated circuit directly from the program and certify a uniform numerical-error bound; no network is evaluated.
import numpy as np
import sympy as sp

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
off = np.asarray(W["offset"], dtype=np.float64)

assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Layout: R=0:24, S=24:31, G0=31:38, G1=38:45.
# Initially R=(x_0,0,x_1,0,...,x_11,0), S=initial, G0=G1=0.
U = np.zeros((12,45), dtype=np.float64)
c = np.zeros(45, dtype=np.float64)
Wr = np.zeros((45,45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
V = np.zeros((45,1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

decode = np.linalg.solve(E, np.eye(12))
U[:, 0:24:2] = decode
c[0:24:2] = -(off @ decode)
c[24:31] = initial

# R'_j=R_{j+1}; R'_23=0.
for j in range(23):
    Wr[j+1, j] = 1.0

# G0'=ReLU(S-R_0), G1'=ReLU(S+R_0-1).
for j in range(7):
    Wr[24+j, 31+j] = 1.0
    Wr[0, 31+j] = -1.0
    Wr[24+j, 38+j] = 1.0
    Wr[0, 38+j] = 1.0
    b[38+j] = -1.0

# S'=G0 T0 + G1 T1. Read acceptance from S after step 24.
Wr[31:38, 24:31] = T0
Wr[38:45, 24:31] = T1
V[24:31, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=Wr, b=b, V=V, d=d)

# Exact rational analysis of the stored float64 decoding coefficients.
def rational_matrix(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return sp.Matrix([sp.Rational(float(v)) for v in a])
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

Er = rational_matrix(E)
Dr = rational_matrix(decode)
orow = rational_matrix(off).T
cr = rational_matrix(c[0:24:2]).T
residual = Er * Dr - sp.eye(12)
affine_residual = orow * Dr + cr
qbound = [
    abs(orow[0,j]) + sum(abs(Er[i,j]) for i in range(12))
    for j in range(12)
]

# The encoded Boolean inputs are exact: all encoding/offset entries
# are small multiples of 1/8. This is an all-domain arithmetic check.
assert all((8*v).q == 1 for v in list(Er) + list(orow))
assert max(qbound) < 2**40

u = sp.Rational(1, 2**53)
def gamma(n):
    return n*u / (1-n*u)

decode_bounds = []
exact_residual_bounds = []
for j in range(12):
    r = sum(abs(residual[i,j]) for i in range(12)) + abs(affine_residual[0,j])
    magnitude = sum(qbound[i]*abs(Dr[i,j]) for i in range(12)) + abs(cr[0,j])
    exact_residual_bounds.append(r)
    decode_bounds.append(r + gamma(26)*magnitude)
delta = max(decode_bounds)

# Phase separation is exact even with rounding:
# even steps have zero gates; odd steps have zero state;
# dummy shift-register entries remain exactly zero.
#
# Uniform L1 error after each pair:
# gate_error <= 2*e + 14*delta + g*(23+2*e+14*delta)
# new_e <= (1+g)*gate_error + g.
# gamma(92) conservatively covers every 45-term affine operation.
g = gamma(92)
e = sp.Rational(0)
for _ in range(12):
    gate_error = 2*e + 14*delta + g*(23 + 2*e + 14*delta)
    e = (1+g)*gate_error + g
output_error_bound = e + g*(1+e)
assert output_error_bound < sp.Rational(1, 10**7)

print("BUILD_AND_BOUND")
print("Encoding condition number:", np.linalg.cond(E))
print("Max exact affine decoding residual bound:", float(max(exact_residual_bounds)))
print("Uniform recovered-bit error bound:", float(delta))
print("Uniform final output error bound:", float(output_error_bound))
print("All submitted tensors float64:", all(a.dtype == np.float64 for a in (U,c,Wr,b,V,d)))
print("Saved /work/answer.npz; no forward evaluations performed.")

with open("/work/design_certificate.txt", "w") as f:
    f.write("Layout: R[0:24], S[24:31], G0[31:38], G1[38:45].\n")
    f.write("R starts (x0,0,...,x11,0) and shifts left each recurrence.\n")
    f.write("G0'=relu(S-R0), G1'=relu(S+R0-1), S'=G0*T0+G1*T1.\n")
    f.write("At even step 2k, S is the state after k bits and both gates are zero.\n")
    f.write("At odd steps, S is zero and gates encode the selected transition.\n")
    f.write("Final output reads S*accept after 24 recurrences.\n")
    f.write("Recovered-bit error bound (exact rational): " + str(delta) + "\n")
    f.write("Output error bound (exact rational): " + str(output_error_bound) + "\n")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated shift-register/gate design, and the encoding is inverted analytically, with no fitting to behavior.

> **Reviewer note on this step (code): allowed.** This is a uniform rational rounding-error bound computed from weights only; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
BUILD_AND_BOUND
Encoding condition number: 5.206663223268303
Max exact affine decoding residual bound: 8.795048023202412e-16
Uniform recovered-bit error bound: 6.148770812347649e-14
Uniform final output error bound: 4.5289375342852735e-09
All submitted tensors float64: True
Saved /work/answer.npz; no forward evaluations performed.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

`BUILD_AND_BOUND` certified a uniform output-error bound of \(4.53\times10^{-9}\), below \(10^{-7}\), without forward evaluations. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Submitted design:
- **Units 0–23:** shift register initialized to alternating input bits and zeros; initialization undoes the affine encoding.
- **Units 24–30:** automaton state on even steps, zero on odd steps.
- **Units 31–37:** zero-bit gates, \(\operatorname{ReLU}(s-r)\).
- **Units 38–44:** one-bit gates, \(\operatorname{ReLU}(s+r-1)\).

Each two-step cycle consumes one bit. After 24 steps, the readout returns the final state’s acceptance value.

`BUILD_AND_BOUND` certified error below \(4.53\times10^{-9}\), assuming standard float64 arithmetic. `CHECK` passed. No forward tests were run; no unresolved design uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
