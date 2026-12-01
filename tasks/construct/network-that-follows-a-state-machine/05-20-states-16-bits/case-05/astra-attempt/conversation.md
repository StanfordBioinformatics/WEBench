# Conversation: Build a network that follows a state machine (20 states, 16 bits), case 05

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 6 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver inverted the encoding matrix (rational inverse rounded to float64), so U,c decode the input bits into a 16-unit tape buffer and c places the one-hot initial state. W alternates a gate step and a transition step: 40 gate units compute state AND current bit (or NOT bit) as ReLU(state ± 2·bit − bias − guard), then the next step maps the gates through T0/T1 back to the state units, while a two-buffer tape shifts by one bit every two steps. V reads accept, and exact-rational IEEE float64 error bounds show the output error is at most 3e-12.

**Rule check (followed the rules):** The solver inspected the weights, compiled the automaton analytically using the exact inverse of the encoding, and bounded rounding error without evaluating the network on any input. No execution outside EXECUTE, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use 20 state units, 40 transition-gate units, and two 16-unit tape buffers. Alternating these blocks gives one program transition per two recurrent steps.
```python
# WHY: Inspect the supplied program and encoding to choose a numerically safe analytic compilation.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding condition number:", np.linalg.cond(E))
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
for name in ("transition_zero", "transition_one"):
    T = np.asarray(W[name])
    print(name, "binary:", bool(np.all((T == 0) | (T == 1))),
          "one-hot rows:", bool(np.all(T.sum(axis=1) == 1)))
print("initial one-hot:", bool(np.all((W["initial"] == 0) | (W["initial"] == 1)) and np.sum(W["initial"]) == 1))
print("accept binary:", bool(np.all((W["accept"] == 0) | (W["accept"] == 1))))
```


I’ll use 20 state units, 40 transition-gate units, and two 16-unit tape buffers: one program transition per two recurrent steps.

```python
# WHY: Inspect the supplied program and encoding before analytically compiling their weights.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding condition number:", np.linalg.cond(E))
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
for name in ("transition_zero", "transition_one"):
    T = np.asarray(W[name])
    print(name, "binary:", bool(np.all((T == 0) | (T == 1))),
          "one-hot rows:", bool(np.all(T.sum(axis=1) == 1)))
print("initial one-hot:", bool(np.all((W["initial"] == 0) | (W["initial"] == 1)) and np.sum(W["initial"]) == 1))
print("accept binary:", bool(np.all((W["accept"] == 0) | (W["accept"] == 1))))
```

> **Reviewer note on this step (code): allowed.** First block (not run) only inspects the supplied arrays and computes the encoding's SVD and condition number.

> **Reviewer note on this step (code): allowed.** Second block (not run) is the same inspection of the supplied arrays, with no network evaluation.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll use 20 state units, 40 transition-gate units, and two 16-unit tape buffers, giving one program transition per two recurrent steps.

```python
# WHY: Inspect the supplied program and encoding before analytically compiling their weights.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding condition number:", np.linalg.cond(E))
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
for name in ("transition_zero", "transition_one"):
    T = np.asarray(W[name])
    print(name, "binary:", bool(np.all((T == 0) | (T == 1))),
          "one-hot rows:", bool(np.all(T.sum(axis=1) == 1)))
print("initial one-hot:", bool(np.all((W["initial"] == 0) | (W["initial"] == 1)) and np.sum(W["initial"]) == 1))
print("accept binary:", bool(np.all((W["accept"] == 0) | (W["accept"] == 1))))
```

> **Reviewer note on this step (code): allowed.** Only checks shapes, binarity and conditioning of the supplied arrays.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (20, 20) float64 min/max 0.0 1.0
transition_one (20, 20) float64 min/max 0.0 1.0
initial (20,) float64 min/max 0.0 1.0
accept (20,) float64 min/max 0.0 1.0
encoding (16, 16) float64 min/max -0.1875 1.1875
offset (16,) float64 min/max -1.0 0.75
encoding condition number: 4.183876069404818
encoding singular values: [1.73799895 1.54849218 1.46107884 1.42289447 1.24065716 1.21626955
 1.164328   1.08395737 1.03534057 0.98954408 0.8566022  0.73034224
 0.70418215 0.62386678 0.52008322 0.41540402]
transition_zero binary: True one-hot rows: True
transition_one binary: True one-hot rows: True
initial one-hot: True
accept binary: True

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

The encoding is well-conditioned. I’ll invert it analytically and use guarded transition gates to prevent roundoff leakage into inactive states. A small initial-state surplus compensates for the guards.

```python
# WHY: Compile the supplied program directly into weights and bound numerical error over the entire Boolean cube, without evaluating any network inputs.
import json
from pathlib import Path
import numpy as np
import sympy as sp

E = np.array(W["encoding"], dtype=np.float64, copy=True)
offset = np.array(W["offset"], dtype=np.float64, copy=True)
T0 = np.array(W["transition_zero"], dtype=np.float64, copy=True)
T1 = np.array(W["transition_one"], dtype=np.float64, copy=True)
initial = np.array(W["initial"], dtype=np.float64, copy=True)
accept = np.array(W["accept"], dtype=np.float64, copy=True)

def rational_matrix(a):
    a = np.asarray(a)
    return sp.Matrix(a.shape[0], a.shape[1],
                     lambda i, j: sp.Rational(float(a[i, j])))

Er = rational_matrix(E)
Or = rational_matrix(offset.reshape(1, 16))
Dexact = Er.inv()
D = np.array(Dexact.tolist(), dtype=np.float64)
Dr = rational_matrix(D)
ca_exact = -(Or * Dr)
ca = np.array([float(ca_exact[0, j]) for j in range(16)], dtype=np.float64)
car = rational_matrix(ca.reshape(1, 16))

# All residual calculations use exact rationals representing the stored floats.
residual = Er * Dr - sp.eye(16)
constant_residual = Or * Dr + car
qabs = [sum(abs(Er[i, j]) for i in range(16)) + abs(Or[0, j])
        for j in range(16)]
gamma17 = sp.Rational(17, 2**53 - 17)
qerror = [gamma17 * v for v in qabs]
decode_bounds = []
algebraic_bounds = []
for j in range(16):
    algebraic = sum(abs(residual[i, j]) for i in range(16)) + abs(constant_residual[0, j])
    propagated = sum(qerror[k] * abs(Dr[k, j]) for k in range(16))
    initialization_roundoff = gamma17 * (
        sum((qabs[k] + qerror[k]) * abs(Dr[k, j]) for k in range(16))
        + abs(car[0, j])
    )
    algebraic_bounds.append(algebraic)
    decode_bounds.append(algebraic + propagated + initialization_roundoff)
delta = max(decode_bounds)

# Layout: state [0:20], zero gates [20:40], one gates [40:60],
# current tape [60:76], delayed tape [76:92].
guard = sp.Rational(1, 2**30)
eps = float(guard)
U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
R = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, 60:76] = D
c[60:76] = ca
c[:20] = float(1 + 16 * guard) * initial

R[0:20, 20:40] = np.eye(20)
R[0:20, 40:60] = np.eye(20)
R[60, 20:40] = -2.0
R[60, 40:60] = 2.0
b[20:40] = -eps
b[40:60] = -2.0 - eps

R[20:40, 0:20] = T0
R[40:60, 0:20] = T1

R[60:76, 76:92] = np.eye(16)
for j in range(15):
    R[76 + j + 1, 60 + j] = 1.0

V[:20, 0] = accept

# With only one active transition gate, deterministic state transfers,
# tape copies, and the output readout are exact floating-point copies.
# The following bounds cover the gate dot products plus bias.
gamma93 = sp.Rational(93, 2**53 - 93)
gate_roundoff = 8 * gamma93
final_error_bound = 16 * (2 * delta + gate_roundoff)
state_upper = 1 + 16 * guard + final_error_bound

assert guard > 2 * delta + gate_roundoff              # inactive gates stay zero
assert state_upper + 2 * delta - 2 - guard + gate_roundoff < 0  # wrong branch stays zero
assert 1 - final_error_bound - guard - 2 * delta - gate_roundoff > 0  # selected gate stays positive
assert state_upper + 2 * (1 + delta) + 2 + guard < 8   # gate roundoff bound is self-consistent
assert final_error_bound < sp.Rational(1, 10**7)

arrays = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values())
assert sum(a.size for a in arrays.values()) == 10213
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **arrays)

report = {
    "encoding_condition_number": float(np.linalg.cond(E)),
    "max_exact_algebraic_decode_residual_bound": float(max(algebraic_bounds)),
    "uniform_decoded_bit_error_bound": float(delta),
    "guard": eps,
    "per_gate_roundoff_bound": float(gate_roundoff),
    "uniform_final_output_error_bound": float(final_error_bound),
    "method": "Exact rational coefficient residuals and uniform IEEE float64 rounding bounds; no forward evaluations."
}
Path("/work/compilation_bounds.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz with exactly", list(arrays), "and 10213 float64 parameters.")
```

> **Reviewer note on this step (code): allowed.** Weights are built analytically from the program and the inverted encoding, with worst-case rounding bounds and no forward pass on any input and no fitting.

**Test harness** (ran the program)

~~~~text
{
  "encoding_condition_number": 4.183876069404818,
  "max_exact_algebraic_decode_residual_bound": 3.080760473117561e-16,
  "uniform_decoded_bit_error_bound": 5.305028113403497e-14,
  "guard": 9.313225746154785e-10,
  "per_gate_roundoff_bound": 8.26005930321125e-14,
  "uniform_final_output_error_bound": 3.019218484802919e-12,
  "method": "Exact rational coefficient residuals and uniform IEEE float64 rounding bounds; no forward evaluations."
}
Saved /work/answer.npz with exactly ['U', 'c', 'W', 'b', 'V', 'd'] and 10213 float64 parameters.

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The compilation block bounded output error over the entire Boolean domain by \(3.02\times10^{-12}\), below \(10^{-7}\). No network evaluations were run. I’ll now check the file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

Design in `/work/answer.npz`:
- **0–19:** scaled one-hot program state on even steps.
- **20–39 / 40–59:** guarded zero/one transition gates.
- **60–75:** remaining input tape.
- **76–91:** delayed tape, enabling one-bit advancement every two steps.

Initialization reverses the encoding. Alternating selection and transition processes all 16 bits in 32 steps; output weights read `accept`.

The compilation/bounds block measured encoding condition number **4.18** and derived uniform output error **≤3.02×10⁻¹²**, below tolerance. CHECK passed. No forward tests were run; no unresolved design uncertainties under the stated float64 arithmetic.

```submit
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** Describes the design and the bound already derived, with no execution or fitting.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
