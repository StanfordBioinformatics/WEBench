# Conversation: Build a network that follows a state machine (14 states, 16 bits), case 02

| | |
|---|---|
| Task | [Build a network that follows a state machine](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 7 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built the weights directly by code, with no network runs. It scaled a dyadic approximate inverse of the encoding (certified error 5.5e-6 < 1/8) into U,c so the input becomes 16 bits, each stored as a pair of ReLU rails ReLU(2x-1/2) and ReLU(2x-3/2) whose difference is the bit. W shifts the rails by one position per step; 14 state units feed 28 gates G0=ReLU(S-r+2p-2) and G1=ReLU(S+r+2p-3), where r is the rail-pair difference and p is the total state mass, and the gates write back T0/T1 on the next step, so each bit takes two steps and the readout is accept·S.

**Rule check (followed the rules):** The solver built the weights analytically from a stated design, using an inverse of the supplied encoding and domain-wide bounds. No network was run outside EXECUTE and nothing was fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the supplied arrays, then build a two-step-per-bit circuit using 32 bit-storage units, 14 state units, and 28 transition gates.
```python
# WHY: Inspect the supplied program and encoding to design weights algebraically, without running a network.
import os
import numpy as np

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
print("work files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** Lists the available files; no network is run.

**Test harness** (ran the program)

~~~~text
W available: True
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
work files: ['_public.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The two-step schedule fits all 74 units exactly. I’ll check the encoding’s invertibility and the program’s one-hot structure before constructing it.
```python
# WHY: Inspect only supplied weights and verify the assumptions needed by the exact circuit construction.
import numpy as np

for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "range", (float(a.min()), float(a.max())))
T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
initial = np.asarray(W["initial"])
accept = np.asarray(W["accept"])
E = np.asarray(W["encoding"])
o = np.asarray(W["offset"])
assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
print("zero destinations:", T0.argmax(axis=1))
print("one destinations:", T1.argmax(axis=1))
print("initial:", initial)
print("accept:", accept)
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("encoding:", E)
print("offset:", o)
np.savez("/work/program.npz", **{k: np.asarray(v) for k, v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Inspects supplied arrays and computes the encoding's SVD, using weights only.

**Test harness** (ran the program)

~~~~text
transition_zero shape (14, 14) dtype float64 range (0.0, 1.0)
transition_one shape (14, 14) dtype float64 range (0.0, 1.0)
initial shape (14,) dtype float64 range (0.0, 1.0)
accept shape (14,) dtype float64 range (0.0, 1.0)
encoding shape (16, 16) dtype float64 range (-0.1875, 1.1875)
offset shape (16,) dtype float64 range (-1.0, 0.75)
zero destinations: [ 6 11  6  1  4  1  0  6  4  1  7 13 11  4]
one destinations: [13  9  0  1  7 11 11  8  3  4 11 11  2  8]
initial: [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
accept: [0. 1. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 1. 0.]
encoding singular values: [1.73935777 1.69956007 1.51390688 1.48330022 1.3779265  1.30196252
 1.19874554 1.18265915 1.06066831 0.96080898 0.91520706 0.78271319
 0.72884699 0.67301109 0.63407794 0.52539238]
encoding: [[ 0.9375 -0.0625  0.1875 -0.0625 -0.1875  0.1875 -0.1875  0.125   0.1875
   0.0625 -0.1875  0.      0.0625 -0.1875 -0.0625  0.125 ]
 [ 0.      1.1875 -0.1875  0.      0.     -0.1875  0.125   0.125  -0.1875
  -0.1875 -0.125   0.125   0.     -0.0625  0.1875  0.1875]
 [ 0.0625  0.125   1.1875  0.1875 -0.125  -0.1875  0.0625  0.1875 -0.0625
   0.     -0.125  -0.1875 -0.1875  0.     -0.1875 -0.0625]
 [ 0.125  -0.125  -0.1875  1.      0.1875  0.1875 -0.0625 -0.0625  0.
  -0.1875 -0.125  -0.0625 -0.1875 -0.1875  0.1875  0.0625]
 [ 0.1875  0.125   0.1875  0.0625  1.125  -0.1875  0.0625 -0.0625 -0.125
   0.1875  0.1875 -0.0625 -0.0625  0.     -0.1875  0.1875]
 [-0.1875 -0.125   0.125  -0.1875 -0.1875  1.0625  0.     -0.125   0.
   0.1875  0.1875 -0.125  -0.0625  0.      0.0625 -0.0625]
 [ 0.     -0.125   0.      0.     -0.1875 -0.1875  0.9375  0.1875 -0.1875
  -0.125  -0.1875  0.     -0.1875 -0.0625 -0.1875  0.0625]
 [-0.0625 -0.0625 -0.0625 -0.125   0.125  -0.1875 -0.125   0.9375 -0.1875
  -0.1875  0.1875  0.1875 -0.1875 -0.125  -0.1875 -0.0625]
 [ 0.      0.125   0.0625 -0.1875  0.125   0.125   0.     -0.0625  0.875
  -0.0625 -0.125  -0.0625  0.1875 -0.125   0.125  -0.125 ]
 [-0.1875  0.125  -0.1875 -0.125   0.1875 -0.125   0.125   0.0625 -0.0625
   1.125   0.      0.      0.     -0.125   0.125   0.    ]
 [-0.0625 -0.125  -0.125   0.125   0.125   0.0625  0.125   0.125   0.125
   0.      0.9375 -0.125  -0.0625  0.125  -0.125  -0.125 ]
 [ 0.1875 -0.125  -0.1875 -0.1875 -0.1875 -0.125   0.0625  0.     -0.0625
  -0.0625  0.125   0.8125 -0.1875  0.0625  0.125   0.    ]
 [-0.1875  0.125   0.1875  0.125   0.      0.125  -0.125  -0.1875  0.0625
  -0.125  -0.125   0.125   1.1875 -0.1875 -0.125   0.0625]
 [ 0.1875 -0.0625 -0.1875  0.      0.1875 -0.0625 -0.1875  0.1875  0.125
  -0.0625  0.1875 -0.1875 -0.1875  1.1875  0.     -0.125 ]
 [ 0.0625 -0.1875 -0.1875  0.1875 -0.1875  0.125   0.     -0.1875 -0.1875
   0.0625  0.      0.      0.      0.1875  1.125  -0.0625]
 [ 0.1875  0.1875 -0.125  -0.0625  0.1875  0.     -0.0625  0.0625  0.0625
  -0.0625  0.125  -0.0625  0.0625  0.     -0.1875  1.125 ]]
offset: [-0.5   0.75 -1.   -0.75  0.25  0.25 -0.5   0.   -0.5   0.25  0.   -0.25
 -0.25 -0.25  0.75
... [84 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll store each bit as two ReLU rails whose difference is exactly the bit. The state’s total mass supplies the alternating phase, so no clock unit is needed. I’ll also bound arithmetic over the entire Boolean cube.
```python
# WHY: Construct the stated rail/phase circuit from the supplied weights and certify uniform bounds; no network is evaluated.
import json
import numpy as np

P = np.load("/work/program.npz")
E, o = P["encoding"], P["offset"]
T0, T1 = P["transition_zero"], P["transition_one"]
initial, accept = P["initial"], P["accept"]

# Use a dyadic approximate inverse. Its accuracy is certified using integer arithmetic.
Eint = np.rint(16 * E).astype(np.int64)
oint = np.rint(4 * o).astype(np.int64)
assert np.array_equal(E, Eint / 16)
assert np.array_equal(o, oint / 4)
Rint = np.rint(np.linalg.inv(E) * (1 << 20)).astype(np.int64)
residual_num = Eint @ Rint - (1 << 24) * np.eye(16, dtype=np.int64)
rho_num = int(np.max(np.sum(np.abs(residual_num), axis=0)))
rho = rho_num / (1 << 24)
assert rho_num * 8 < (1 << 24)

# Layout: rails 0:32; state 32:46; zero gates 46:60; one gates 60:74.
S = np.arange(32, 46)
G0 = np.arange(46, 60)
G1 = np.arange(60, 74)
U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
Wr = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# z = 2(q-o)R. Rails are ReLU(z-1/2), ReLU(z-3/2).
U[:, 0:32:2] = Rint / (1 << 19)
U[:, 1:32:2] = Rint / (1 << 19)
offset_num = oint @ Rint
c0_num = -offset_num - (1 << 20)
c1_num = -offset_num - 3 * (1 << 20)
c[0:32:2] = c0_num / (1 << 21)
c[1:32:2] = c1_num / (1 << 21)
c[S] = initial

# Shift the rails one position each recurrence; zero-fill the last position.
Wr[np.arange(1, 32), np.arange(31)] = 1

# Let p=sum(S), r=rail[0]-rail[1].
# G0' = ReLU(S-r+2p-2), G1' = ReLU(S+r+2p-3).
phase_and_state = 2 * np.ones((14, 14)) + np.eye(14)
Wr[np.ix_(S, G0)] = phase_and_state
Wr[np.ix_(S, G1)] = phase_and_state
Wr[0, G0], Wr[1, G0] = -1, 1
Wr[0, G1], Wr[1, G1] = 1, -1
b[G0], b[G1] = -2, -3

# The other half-cycle applies the selected transition.
Wr[np.ix_(G0, S)] = T0
Wr[np.ix_(G1, S)] = T1
V[S, 0] = accept

# Uniform certificate:
# |(x E R)_j-x_j| <= rho < 1/8 for every Boolean x.
# Thus zero-bit rails are both zero; one-bit rails differ by exactly 1,
# with first rail in (1.25,1.75), second in (0.25,0.75).
# On inactive half-cycles r lies in [-1.75,0.75], so both gates vanish.
# On active half-cycles p=1 and r is the next bit, giving exact one-hot gates.

# Certify float64 exactness: all initialization values lie on a 2^-23 grid,
# and absolute bounds for every dot-product accumulator are below 2^53 grid units.
grid = 1 << 23
assert np.array_equal(U * grid, np.rint(U * grid))
assert np.array_equal(c * grid, np.rint(c * grid))
assert np.array_equal(Wr, np.rint(Wr))
assert np.array_equal(b, np.rint(b))

qlo_num = 4 * oint + np.minimum(Eint, 0).sum(axis=0)
qhi_num = 4 * oint + np.maximum(Eint, 0).sum(axis=0)
qabs_num = np.maximum(np.abs(qlo_num), np.abs(qhi_num))
dot_abs_num = qabs_num @ np.abs(Rint)
init_acc_bound = max(
    int(np.max(dot_abs_num + 4 * np.abs(c0_num))),
    int(np.max(dot_abs_num + 4 * np.abs(c1_num))),
    grid,
)
encoding_acc_bound = int(np.max(np.abs(Eint).sum(axis=0) + 4 * np.abs(oint)))

# This is an invariant-domain bound, not an activation for an input.
hidden_upper_grid = np.full(74, grid, dtype=np.int64)
hidden_upper_grid[:32] = 7 * grid // 4
rec_acc_bound = int(np.max(
    hidden_upper_grid @ np.abs(Wr).astype(np.int64)
    + grid * np.abs(b).astype(np.int64)
))
out_acc_bound = int(np.max(
    hidden_upper_grid @ np.abs(V).astype(np.int64)
    + grid * np.abs(d).astype(np.int64)
))
assert max(encoding_acc_bound, init_acc_bound, rec_acc_bound, out_acc_bound) < (1 << 53)

weights = {"U": U, "c": c, "W": Wr, "b": b, "V": V, "d": d}
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in weights.values())
assert sum(a.size for a in weights.values()) == 6883
np.savez("/work/answer.npz", **weights)

certificate = {
    "inverse_residual_column_l1_numerator": rho_num,
    "inverse_residual_denominator": 1 << 24,
    "uniform_decoding_error_bound": rho,
    "required_bound": 0.125,
    "initialization_grid_denominator": grid,
    "encoding_absolute_accumulator_bound_in_sixteenths": encoding_acc_bound,
    "initialization_absolute_accumulator_bound_in_grid_units": init_acc_bound,
    "recurrence_absolute_accumulator_bound_in_grid_units": rec_acc_bound,
    "output_absolute_accumulator_bound_in_grid_units": out_acc_bound,
    "exact_integer_limit": 1 << 53,
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; 6883 float64 parameters.")
```

> **Reviewer note on this step (code): allowed.** Writes weights from a stated rail/phase design and certifies uniform bounds over the whole cube; no forward pass on any specific input and no fitting.

> **Reviewer note on this step (text): allowed.** Bounding reasoning over the entire domain, not evaluation at chosen points.

**Test harness** (ran the program)

~~~~text
{
  "inverse_residual_column_l1_numerator": 92,
  "inverse_residual_denominator": 16777216,
  "uniform_decoding_error_bound": 5.4836273193359375e-06,
  "required_bound": 0.125,
  "initialization_grid_denominator": 8388608,
  "encoding_absolute_accumulator_bound_in_sixteenths": 70,
  "initialization_absolute_accumulator_bound_in_grid_units": 123654995,
  "recurrence_absolute_accumulator_bound_in_grid_units": 297795584,
  "output_absolute_accumulator_bound_in_grid_units": 25165824,
  "exact_integer_limit": 9007199254740992
}
Saved /work/answer.npz; 6883 float64 parameters.

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

The construction/certificate block bounded decoding error by \(5.49\times10^{-6}<1/8\) over the whole cube and verified exact dyadic arithmetic. Each two-step cycle therefore processes one bit. I’ll check the file format now; no network executions were run.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 5: Astra

Design:
- **Units 0–31:** shifting ReLU rail pairs; each aligned pair’s difference equals the next bit.
- **32–45:** automaton state.
- **46–59 / 60–73:** zero/one transition gates, alternating with state updates using total state mass as the phase signal.

After 32 steps, the readout returns the final state’s accept value.

The construction/certificate block established a uniform decoding bound of \(5.49\times10^{-6}\) and exact dyadic arithmetic. CHECK passed. No network executions were run; no unresolved construction issues remain.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
