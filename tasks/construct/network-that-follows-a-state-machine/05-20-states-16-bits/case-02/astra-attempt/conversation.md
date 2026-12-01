# Conversation: Build a network that follows a state machine (20 states, 16 bits), case 02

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

**What Astra did:** Solver inverted the encoding exactly with sympy (decoder D, bias -offset·D) into an interleaved 32-cell shift register holding (x1,0,x2,0,...), and used state units S (20) plus gate units G0=ReLU(S·T0-2R0), G1=ReLU(S·T1+2R0-2) feeding back into S, so each bit takes two tied steps. Readout is V=accept on S. It wrote the weights directly and certified the float64 error (≤2.4e-11) analytically, with no EXECUTE passes.

**Rule check (followed the rules):** The solver hand-compiled the automaton into a gated shift-register circuit, using the exact inverse of the encoding, and certified the error with domain-wide bounds. It ran no network outside EXECUTE and did no fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll build a tied, two-step-per-bit circuit and inspect the supplied arrays and encoding before writing weights.
```python
# WHY: Inspect the supplied read-only arrays and file locations without evaluating a network.
import os
import numpy as np

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    try:
        print("W keys:", list(W.keys()))
        for k in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]:
            a = np.asarray(W[k])
            print(k, a.shape, a.dtype)
            print(a)
    except Exception as e:
        print(type(e).__name__, str(e))
print("Files in /work:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** The block only prints the supplied arrays and lists files; it runs no network.

**Test harness** (ran the program)

~~~~text
W available: True
W type: <class 'dict'>
W keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero (20, 20) float64
[[0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]]
transition_one (20, 20) float64
[[0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]]
initial (20,) float64
[0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
accept (20,) float64
[1. 0. 0. 1. 1. 1. 1. 0. 0. 1. 1. 1. 0. 0. 1. 0. 1. 0. 1. 1.]
encoding (16, 16) float64
[[ 1.     -0.125   0.0625  0.0625  0.      0.1875 -0.0625 -0.0625  0.0625
   0.1875 -0.062
... [2274 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The blocks will be state \(S\) (20 units), branch gates \(G_0,G_1\) (20 each), and a shift register \(R\) (32). Initialize \(R=(x_1,0,\ldots,x_{16},0)\), then use
\[
S'=G_0T_0+G_1T_1,\quad
G_0'=\operatorname{ReLU}(S-2R_0),\quad
G_1'=\operatorname{ReLU}(S+2R_0-2).
\]
Shifting \(R\) every step makes state updates occur every two steps. I’ll write this circuit and bound its numerical error over the whole Boolean domain.
```python
# WHY: Compile the stated circuit directly from the supplied arrays and certify
# its numerical error using coefficient bounds, without running any network.
import numpy as np
import sympy as sp
import json

src = W
T0 = np.asarray(src["transition_zero"])
T1 = np.asarray(src["transition_one"])
initial = np.asarray(src["initial"])
accept = np.asarray(src["accept"])
E = np.asarray(src["encoding"])
offset = np.asarray(src["offset"])

for T in (T0, T1):
    assert T.shape == (20, 20)
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

def rational_matrix(a):
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

Er = rational_matrix(E)
orr = sp.Matrix([[sp.Rational(float(v)) for v in offset]])
inverse_exact = Er.inv()
D = np.array(inverse_exact.tolist(), dtype=np.float64)
Dr = rational_matrix(D)

# Bias cancels offset against the actual stored (rounded) inverse.
bias_exact = -(orr * Dr)
bit_bias = np.array([float(v) for v in bias_exact], dtype=np.float64)
br = sp.Matrix([[sp.Rational(float(v)) for v in bit_bias]])

U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
recurrent = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

S = slice(0, 20)
G0 = slice(20, 40)
G1 = slice(40, 60)
bit_columns = 60 + 2*np.arange(16)

U[:, bit_columns] = D
c[bit_columns] = bit_bias
c[S] = initial

recurrent[G0, S] = T0
recurrent[G1, S] = T1
recurrent[S, G0] = np.eye(20)
recurrent[S, G1] = np.eye(20)
recurrent[60, G0] = -2.0
recurrent[60, G1] = 2.0
b[G1] = -2.0

# R_j' = R_{j+1}; the final register cell receives zero.
recurrent[np.arange(61, 92), np.arange(60, 91)] = 1.0
V[S, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=recurrent, b=b, V=V, d=d)

# Certificate, part 1: the fixed encoding is evaluated exactly on Boolean inputs.
assert all((16*v).q == 1 for v in Er)
assert all((16*v).q == 1 for v in orr)
encoding_numerator_bound = max(
    abs(16*orr[0, j]) + sum(abs(16*Er[i, j]) for i in range(16))
    for j in range(16)
)
assert encoding_numerator_bound < 2**53

q_abs_bounds = []
for j in range(16):
    lo = orr[0, j] + sum(min(Er[i, j], 0) for i in range(16))
    hi = orr[0, j] + sum(max(Er[i, j], 0) for i in range(16))
    q_abs_bounds.append(max(abs(lo), abs(hi)))

# Certificate, part 2: exact rational bounds for the stored decoder coefficients.
residual = Er*Dr - sp.eye(16)
bias_residual = orr*Dr + br
unit_roundoff = sp.Rational(1, 2**53)

def gamma(n):
    return n*unit_roundoff / (1 - n*unit_roundoff)

representation_bounds = []
decoded_bit_bounds = []
for j in range(16):
    lo = bias_residual[0, j] + sum(min(residual[i, j], 0) for i in range(16))
    hi = bias_residual[0, j] + sum(max(residual[i, j], 0) for i in range(16))
    representation_error = max(abs(lo), abs(hi))
    magnitude_bound = (
        sum(q_abs_bounds[i]*abs(Dr[i, j]) for i in range(16))
        + abs(br[0, j])
    )
    representation_bounds.append(representation_error)
    decoded_bit_bounds.append(representation_error + gamma(17)*magnitude_bound)

eta = max(decoded_bit_bounds)
assert eta < sp.Rational(1, 1000)

# Certificate, part 3: abstract l1-error recurrence, not hidden activations.
# At even times, S approximates a one-hot state and both gates are exactly zero.
# At odd times, S is exactly zero. The zero interleaved register cells preserve
# this alternation exactly. Copying register cells introduces no rounding.
delta = sp.Rational(0)
wrong_branch_upper_bounds = []
for _ in range(16):
    wrong_upper = -1 + delta + 2*eta + gamma(93)*(3 + delta + 2*eta)
    assert wrong_upper < 0
    wrong_branch_upper_bounds.append(wrong_upper)

    # Only the correct branch can be nonzero. ReLU is 1-Lipschitz.
    gate_roundoff = gamma(93)*(1 + delta + 80 + 40*eta)
    gate_error = delta + 40*eta + gate_roundoff

    # One-hot transition rows make the transition l1-nonexpansive.
    delta = gate_error + gamma(93)*(1 + gate_error)

output_error_bound = delta + gamma(93)*(1 + delta)
assert output_error_bound < sp.Rational(1, 10**7)

def upper_float(r):
    return float(np.nextafter(float(r), np.inf))

certificate = {
    "layout": {
        "state": [0, 19],
        "zero_branch": [20, 39],
        "one_branch": [40, 59],
        "interleaved_shift_register": [60, 91]
    },
    "encoding_condition_number": float(np.linalg.cond(E)),
    "decoder_representation_error_bound": upper_float(max(representation_bounds)),
    "decoded_bit_float64_error_bound": upper_float(eta),
    "final_output_float64_error_bound": upper_float(output_error_bound),
    "wrong_branch_preactivation_upper_bound": upper_float(max(wrong_branch_upper_bounds)),
    "network_evaluations": 0
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (text): allowed.** This states a symbolic circuit design and evaluates no concrete input.

> **Reviewer note on this step (code): allowed.** Weights are written by code from the design using the exact inverse of the encoding; the error certificate uses interval and roundoff bounds over the whole Boolean domain, with no forward pass on any specific input and no fitting.

**Test harness** (ran the program)

~~~~text
{
  "layout": {
    "state": [
      0,
      19
    ],
    "zero_branch": [
      20,
      39
    ],
    "one_branch": [
      40,
      59
    ],
    "interleaved_shift_register": [
      60,
      91
    ]
  },
  "encoding_condition_number": 3.436744885839489,
  "decoder_representation_error_bound": 2.4698125489219796e-16,
  "decoded_bit_float64_error_bound": 1.6460040864189734e-14,
  "final_output_float64_error_bound": 2.409124848448123e-11,
  "wrong_branch_preactivation_upper_bound": -0.9999999999773601,
  "network_evaluations": 0
}
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction/certificate block bounded worst-case output error by \(2.41\times10^{-11}\), below \(10^{-7}\), without network evaluations. I’ll check the submission format now.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Saved `/work/answer.npz`; CHECK passed.

Hidden units, zero-based:
- **0–19:** automaton state.
- **20–39:** zero-bit branch gates.
- **40–59:** one-bit branch gates.
- **60–91:** decoded bits interleaved with zeros, shifted each step.

Two recurrent steps consume each bit; the readout applies `accept` after all 16 bits.

The construction/certificate block measured decoder residual ≤\(2.47\times10^{-16}\) and established output error ≤\(2.41\times10^{-11}\). No EXECUTE tests were run; no unresolved design uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
