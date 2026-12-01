# Conversation: Build a network that follows a state machine (20 states, 16 bits), case 04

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

**What Astra did:** The solver inverted the supplied encoding (D = inv(encoding), bias = -offset@D) and wrote each decoded bit twice into a 32-unit tape that shifts by one position every step. Each step, 20 zero-gates and 20 one-gates compute ReLU(state ± tape[0] + bias), which is an AND of the state with the current bit (gain 17/16 to give a 1/16 margin). On the next step the gates route back into the 20 state units through T0 and T1, an OR/copy, so each symbol takes two steps; the readout is V = accept on the state units and the initial state is set through c.

**Rule check (followed the rules):** The solver compiled the automaton directly into weights from a stated layout and bounded the floating-point error over the entire domain. It ran no forward pass on specific inputs and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use 20 state units, two 20-unit transition-gate blocks, and a 32-unit tape that presents each bit for two steps. First I’ll inspect the supplied arrays and encoding stability.
```python
# WHY: Inspect the supplied program and affine encoding without evaluating any network.
import numpy as np

print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype, "max_abs", np.max(np.abs(a)))

E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding condition number:", np.linalg.cond(E))
D = np.linalg.inv(E)
print("inverse residual infinity norm:", np.linalg.norm(E @ D - np.eye(16), ord=np.inf))
for name in ("transition_zero", "transition_one"):
    a = np.asarray(W[name])
    print(name, "binary:", np.all((a == 0) | (a == 1)),
          "one-hot rows:", np.all(a.sum(axis=1) == 1))
print("initial:", W["initial"])
print("accept:", W["accept"])
np.savez("/work/source_arrays.npz", **{
    name: np.asarray(W[name]) for name in
    ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")
})
```


The inspection above uses only the supplied weights, not network evaluations.

> **Reviewer note on this step (code): allowed.** This only inspects the supplied arrays and inverts the encoding; it runs no network on any input.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['transition_zero', 'transition_one', 'initial', 'accept', 'encoding', 'offset']
transition_zero shape (20, 20) dtype float64 max_abs 1.0
transition_one shape (20, 20) dtype float64 max_abs 1.0
initial shape (20,) dtype float64 max_abs 1.0
accept shape (20,) dtype float64 max_abs 1.0
encoding shape (16, 16) dtype float64 max_abs 1.1875
offset shape (16,) dtype float64 max_abs 1.0
encoding condition number: 3.5604646269145044
inverse residual infinity norm: 6.951633279433933e-16
transition_zero binary: True one-hot rows: True
transition_one binary: True one-hot rows: True
initial: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
accept: [1. 0. 1. 1. 0. 0. 1. 0. 1. 0. 1. 0. 0. 0. 1. 0. 0. 1. 0. 0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The encoding is well-conditioned (condition number 3.56). I’ll add a small gate margin so decoding roundoff cannot activate an incorrect branch, then bound the error over the entire Boolean domain without running the network.
```python
# WHY: Compile the automaton directly into weights and certify numerical error
# using weight algebra and domain-wide bounds, not network evaluations.
import numpy as np
from fractions import Fraction as F
import json

src = np.load("/work/source_arrays.npz")
T0, T1 = src["transition_zero"], src["transition_one"]
initial, accept = src["initial"], src["accept"]
E, offset = src["encoding"], src["offset"]
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)

# Layout: state 0:20; zero gates 20:40; one gates 40:60;
# doubled, shifting input tape 60:92.
S = np.arange(20)
G0 = np.arange(20, 40)
G1 = np.arange(40, 60)
tape = np.arange(60, 92)
repeat = np.repeat(np.arange(16), 2)
D = np.linalg.inv(E)
decode_bias = -(offset @ D)
a = 17.0 / 16.0

U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
R = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, tape] = D[:, repeat]
c[tape] = decode_bias[repeat]
c[S] = initial

R[S, G0] = a
R[S, G1] = a
R[tape[0], G0] = -a
R[tape[0], G1] = a
b[G0] = 1.0 - a
b[G1] = 1.0 - 2.0*a
R[np.ix_(G0, S)] = T0
R[np.ix_(G1, S)] = T1
R[tape[1:], tape[:-1]] = 1.0
V[S, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational analysis of the stored floating-point encoding and decoder.
def frac(x):
    return F.from_float(float(x))

Ef = [[frac(E[i, j]) for j in range(16)] for i in range(16)]
Df = [[frac(D[i, j]) for j in range(16)] for i in range(16)]
of = [frac(v) for v in offset]
cf = [frac(v) for v in decode_bias]
zero = F(0)
u = F(1, 2**53)
def gamma(n):
    return n*u / (1-n*u)

# Uniform absolute bounds for q=xE+offset, for every x in [0,1]^16.
qabs = [sum((abs(Ef[i][j]) for i in range(16)), zero) + abs(of[j])
        for j in range(16)]
qerr = [gamma(40)*v for v in qabs]

decode_bounds = []
for j in range(16):
    residual = sum((
        abs(sum((Ef[i][k]*Df[k][j] for k in range(16)), zero)
            - F(int(i == j)))
        for i in range(16)), zero)
    bias_residual = abs(sum((of[k]*Df[k][j] for k in range(16)), zero) + cf[j])
    propagated_q_error = sum((qerr[k]*abs(Df[k][j]) for k in range(16)), zero)
    decoder_rounding = gamma(40) * (
        sum(((qabs[k]+qerr[k])*abs(Df[k][j]) for k in range(16)), zero)
        + abs(cf[j])
    )
    decode_bounds.append(residual + bias_residual
                         + propagated_q_error + decoder_rounding)

delta = max(decode_bounds)
assert delta < F(1, 1000)

# Each gate has at most two nonzero incoming terms.
# If state and tape amplitudes are <=2, its absolute affine term sum is <6.
# gamma(200) conservatively covers the 92-term dot product and bias.
af = F(17, 16)
rho = 6*gamma(200)
error = zero
for transition in range(16):
    error = af*error + af*delta + rho
    # Every false gate has ideal preactivation <= -1/16;
    # every true gate has ideal preactivation 1.
    assert error < F(1, 16)

# Tape shifts and deterministic state routing use only multiplication by
# zero/one and sums with at most one nonzero term, so add no error.
output_bound = error + 2*gamma(200)
assert output_bound < F(1, 10**7)

# Round displayed bounds upward; the assertions above used exact fractions.
def upper_float(v):
    return float(np.nextafter(float(v), np.inf))

certificate = {
    "method": "Exact rational weight residuals and uniform IEEE-float64 bounds",
    "initial_tape_error_bound": upper_float(delta),
    "gate_rounding_bound": upper_float(rho),
    "final_state_error_bound": upper_float(error),
    "output_error_bound": upper_float(output_bound),
    "false_gate_margin": 1/16,
    "behavioral_network_evaluations": 0,
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; parameters:",
      sum(v.size for v in (U, c, R, b, V, d)))
```

> **Reviewer note on this step (code): allowed.** The weights are written from a stated design, and the error certificate is a uniform bound over the whole input domain, with no forward pass on any specific input and no fitting.

**Test harness** (ran the program)

~~~~text
{
  "method": "Exact rational weight residuals and uniform IEEE-float64 bounds",
  "initial_tape_error_bound": 1.237346135389133e-13,
  "gate_rounding_bound": 1.3322676295502176e-13,
  "final_state_error_bound": 6.936818230137456e-12,
  "output_error_bound": 6.981227151122463e-12,
  "false_gate_margin": 0.0625,
  "behavioral_network_evaluations": 0
}
Saved /work/answer.npz; parameters: 10213

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The weight-only certificate bounds the worst-case output error by \(6.99\times10^{-12}\), below \(10^{-7}\). No behavioral network tests were run. I’ll now check the file format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Design:
- **0–19:** automaton state, updated every two steps.
- **20–39:** zero-bit transition gates.
- **40–59:** one-bit transition gates.
- **60–91:** decoded input tape, each bit duplicated and shifted each step.

After 32 steps, the readout returns the final state’s accept value.

The compilation/certificate block bounded worst-case error below \(7\times10^{-12}\). CHECK confirmed valid format. No behavioral tests were run; no unresolved uncertainty under the specified float64 arithmetic.

```submit
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** This only describes the design and reports the bound already computed; it contains no execution or fitting.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
