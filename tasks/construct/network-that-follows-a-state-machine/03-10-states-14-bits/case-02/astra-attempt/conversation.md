# Conversation: Build a network that follows a state machine (10 states, 14 bits), case 02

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

**What Astra did:** The solver inverted the affine encoding (A = 2·E^-1) so the first layer produces 14 dual-rail bit pairs, ReLU(2x_i-1) and ReLU(1-2x_i), in a 28-unit delay chain that shifts one cell per recurrent step. On one step, each one-hot state unit is copied into a zero-branch and a one-branch gate block, and the leading rail of the wrong branch inhibits that block with weight -2, giving a state-AND-bit product. On the next step, the selected gate block is merged back into the state register through T0 or T1 (OR/copy); after 28 steps V reads the accept value, and an exact rational bound certified the float64 decoding error (~1.4e-13).

**Rule check (followed the rules):** The solver built the weights analytically from the automaton and inverted the encoding, then certified roundoff with whole-domain bounds on the weights. No execution outside EXECUTE, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use a two-step transition circuit: one step selects the zero/one branch, and the next applies its transition matrix. A 28-cell shift register will present each input bit at the correct step.

```python
# WHY: Inspect the supplied program and encoding to design the weights algebraically; no network is evaluated.
import numpy as np
from pathlib import Path

print("Available arrays:", sorted(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    if name != "encoding":
        print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
sv = np.linalg.svd(E, compute_uv=False)
print("Encoding singular values:", sv)
print("Encoding condition number:", sv[0] / sv[-1])
print("Work directory:", [p.name for p in Path("/work").iterdir()])
np.savez("/work/program_arrays.npz", **{
    name: np.asarray(W[name], dtype=np.float64)
    for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")
})
```


The inspection will also check whether the affine encoding can be inverted reliably.

> **Reviewer note on this step (code): allowed.** The block only prints the supplied arrays and computes the singular values of the encoding; no network is run on any input.

**Test harness** (ran the program)

~~~~text
Available arrays: ['accept', 'encoding', 'initial', 'offset', 'transition_one', 'transition_zero']
transition_zero shape (10, 10) dtype float64
[[0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]]
transition_one shape (10, 10) dtype float64
[[1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]]
initial shape (10,) dtype float64
[0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
accept shape (10,) dtype float64
[0. 1. 1. 0. 0. 0. 1. 1. 1. 0.]
encoding shape (14, 14) dtype float64
offset shape (14,) dtype float64
[ 0.5   0.   -1.    0.75  0.5   0.25  0.   -0.5   0.    0.25  0.25 -0.75
  1.    0.25]
Encoding singular values: [1.49528462 1.43636216 1.30648719 1.22573194 1.18878658 1.097783
 1.01249803 0.93294182 0.8537676  0.8352502  0.66186913 0.62091751
 0.52435371 0.44142462]
Encoding condition number: 3.3874064930974814
Work directory: ['_public.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Dual-rail bits make branch selection robust to decoding roundoff. The 28 delay units store pairs of rails; the remaining units hold 10 states and two 10-unit transition branches.

```python
# WHY: Compile the automaton algebraically and certify decoding margins over the entire Boolean cube without evaluating a network.
import numpy as np
from fractions import Fraction as F

p = np.load("/work/program_arrays.npz")
E, o = p["encoding"], p["offset"]
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

U = np.zeros((14, 58), dtype=np.float64)
c = np.zeros(58, dtype=np.float64)
R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
V = np.zeros((58, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

state = np.arange(28, 38)
gate0 = np.arange(38, 48)
gate1 = np.arange(48, 58)

# Initial delay chain: ReLU(2*x_i-1), ReLU(1-2*x_i), in coordinate order.
A = 2.0 * np.linalg.solve(E, np.eye(14, dtype=np.float64))
rail_bias = -1.0 - o @ A
U[:, 0:28:2] = A
U[:, 1:28:2] = -A
c[0:28:2] = rail_bias
c[1:28:2] = -rail_bias
c[state] = initial

# Shift one rail per recurrent step; the last delay cell receives zero.
R[np.arange(1, 28), np.arange(27)] = 1.0

# Gate each state using the two leading rails.
R[np.ix_(state, gate0)] = np.eye(10)
R[np.ix_(state, gate1)] = np.eye(10)
R[0, gate0] = -2.0
R[1, gate1] = -2.0

# Merge the selected transition branch into the state register.
R[np.ix_(gate0, state)] = T0
R[np.ix_(gate1, state)] = T1
V[state, 0] = accept

# Exact rational residual analysis of the stored float64 decoder.
EF = [[F.from_float(float(v)) for v in row] for row in E]
AF = [[F.from_float(float(v)) for v in row] for row in A]
of = [F.from_float(float(v)) for v in o]
cf = [F.from_float(float(v)) for v in rail_bias]
q_bound = [
    sum((abs(EF[i][j]) for i in range(14)), F(0)) + abs(of[j])
    for j in range(14)
]

# Conservative roundoff allowance for each length-14 affine evaluation.
u = F(1, 2**53)
gamma = 32*u / (1 - 32*u)
tiny = F(1, 2**1074)
q_error = [gamma*z + 64*tiny for z in q_bound]
residual_bounds, total_bounds = [], []

for k in range(14):
    residual = abs(sum((of[j]*AF[j][k] for j in range(14)), F(0))
                   + cf[k] + 1)
    for i in range(14):
        entry = sum((EF[i][j]*AF[j][k] for j in range(14)), F(0))
        residual += abs(entry - (2 if i == k else 0))
    propagated = sum((q_error[j]*abs(AF[j][k]) for j in range(14)), F(0))
    decoder_roundoff = gamma * (
        sum(((q_bound[j] + q_error[j])*abs(AF[j][k])
             for j in range(14)), F(0)) + abs(cf[k])
    ) + 64*tiny
    residual_bounds.append(residual)
    total_bounds.append(residual + propagated + decoder_roundoff)

error_bound = max(total_bounds)
assert error_bound < F(1, 4)
assert np.array_equal(U[:, 1:28:2], -U[:, 0:28:2])
assert np.array_equal(c[1:28:2], -c[0:28:2])

weights = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in weights.values())
assert sum(a.size for a in weights.values()) == 4351
np.savez("/work/answer.npz", **weights)

proof = """All-domain invariant:
Each bit has one rail exactly zero and the other greater than 3/4.
At even time 2k, the state register is the one-hot automaton state after k bits,
and both gate blocks are zero. The leading rails describe bit k+1.
At the next step, exactly the selected gate block copies that state; the other
gate block and the state block are zero. At the following step, transition
rows merge the selected gate into the next one-hot state. Both gates become
zero because the previous state was zero and both rail blockers are nonnegative.
The delay chain advances two cells during these two steps.
Thus time 28 holds the state after all 14 bits, and V reads its accept value.
Rail copies and surviving 0/1 state arithmetic are exact in binary64.
"""
with open("/work/construction_certificate.txt", "w") as f:
    f.write(proof)
    f.write("\nExact decoder residual bound: " + str(float(max(residual_bounds))))
    f.write("\nConservative binary64 decoder error bound: " + str(float(error_bound)))

print("Saved /work/answer.npz; parameters:", sum(a.size for a in weights.values()))
print("Exact decoder residual bound:", float(max(residual_bounds)))
print("Conservative binary64 decoder error bound:", float(error_bound))
print("Certified active-rail lower bound:", float(1 - error_bound))
print("Certified wrong-branch rejection margin:", float(1 - 2*error_bound))
print("No network forward evaluations were performed.")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated dual-rail shift-register design, and the error analysis bounds E@A against 2I over the whole Boolean cube without evaluating any concrete input or fitting to behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz; parameters: 4351
Exact decoder residual bound: 1.4406878467987383e-15
Conservative binary64 decoder error bound: 1.4356217250568358e-13
Certified active-rail lower bound: 0.9999999999998564
Certified wrong-branch rejection margin: 0.9999999999997129
No network forward evaluations were performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The algebraic certificate bounds decoding error by \(1.44\times10^{-13}\), safely within the rail margins. The alternating state/branch invariant implements all 14 transitions. No forward tests were run.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

- **Units 0–27:** interleaved dual-rail input bits, shifted one cell per step.
- **Units 28–37:** one-hot automaton state.
- **Units 38–47:** zero-bit branch.
- **Units 48–57:** one-bit branch.

Each transition takes two steps; after 28 steps, the readout returns acceptance.

The construction block certified decoding error below \(1.44\times10^{-13}\), ensuring exact branch selection. CHECK passed. No forward tests were run; no unresolved design uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
