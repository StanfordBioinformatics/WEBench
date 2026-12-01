# Conversation: Build a network of clocks and events (16 units), case 03

| | |
|---|---|
| Task | [Build a network of clocks and events](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 1 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver evaluated the input-free program analytically. It found that E never fires, D pulses at 29+66k, G5 at 4255+18480k and G6 at 41216+129360k. It then built three two-unit integer mod-M clocks (phase x and max flag z, with x'=relu(x-Mz+1) and z'=relu(x-Mz+3-M)), set each h0 phase so the flag fires at the first pulse, read D, G5 and G6 off the flags through V, and made output 0 the constant 1 through c.

**Rule check (followed the rules):** The weights were written analytically from a clock design and tested only through EXECUTE. The post-hoc analysis evaluates the specification and Pass 1 results, with no forward pass outside EXECUTE and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

Timing arithmetic gives:
- \(E(t)=0\).
- \(D\) pulses at \(29+66k\).
- \(G5\) pulses at \(4255+18480k\).
- \(G6\) pulses at \(41216+129360k\), for \(k\ge0\).

I’ll use three two-unit integer clocks. Each stores phase \(x\) and maximum flag \(z\), with updates \(x'=\operatorname{ReLU}(x-Mz+1)\), \(z'=\operatorname{ReLU}(x-Mz+3-M)\).

```python
# WHY: Write analytically derived clock weights, without running a network.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
W = np.zeros((16, 16), dtype=np.float64)
b = np.zeros(16, dtype=np.float64)
V = np.zeros((4, 16), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(16, dtype=np.float64)

clocks = [(66, 29), (18480, 4255), (129360, 41216)]
for k, (period, first) in enumerate(clocks):
    x, z = 2*k, 2*k+1
    W[x, x] = W[z, x] = 1
    W[x, z] = W[z, z] = -period
    b[x], b[z] = 1, 3-period
    h0[x] = period-1-first

V[3, 1] = 4
V[2, 3] = 5
V[1, 5] = 1

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)

# Additional starting states exercise each clock's maximum and reset.
# These are chosen inputs, not computed network trajectories.
inputs = np.zeros((3, 16), dtype=np.float64)
inputs[0] = h0
for k, (period, _) in enumerate(clocks):
    inputs[1, 2*k] = period-2
    inputs[2, 2*k] = period-1
    inputs[2, 2*k+1] = 1
np.save("/work/execute_inputs.npy", inputs)

print("Wrote /work/answer.npz")
print("h0:", h0.tolist())
print("Maximum parameter magnitude:",
      max(np.max(np.abs(a)) for a in (W, b, V, c, h0)))
```


The Python block above writes the candidate and prepares three starting states for EXECUTE.

> **Reviewer note on this step (text): allowed.** The timing arithmetic is derived from the program specification and does not run a network.

> **Reviewer note on this step (code): allowed.** Clock weights are written analytically from a stated design, and the test inputs are only prepared for EXECUTE.

**Test harness** (ran the program)

~~~~text
Wrote /work/answer.npz
h0: [36.0, 0.0, 14224.0, 0.0, 88143.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
Maximum parameter magnitude: 129360.0

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

I’ll test the submitted starting state and two boundary states, without changing the analytically constructed weights.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/execute_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 3 inputs x 1 networks = 3 samples.
{"answer__outputs": "array of shape [3, 4097, 4]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

I’ll compare Pass 1 with the original program and audit the timing reduction over all 258,820 steps. This evaluates the program, not the network.

```python
# WHY: Audit the fixed timing derivation against the program, and analyze EXECUTE outputs.
import numpy as np

T = 258820
t = np.arange(T + 1, dtype=np.int64)
x1, x2, x3 = (5+t)%11, (2+t)%6, (7+t)%10
max1, max2, max3 = x1 == 10, x2 == 5, x3 == 9
zero1, zero2, zero3 = x1 == 0, x2 == 0, x3 == 0

def delayed_and(a, b):
    out = np.zeros(T+1, dtype=np.int64)
    out[1:] = a[:-1] & b[:-1]
    return out

def event_gate(events, initial, modulus):
    count = np.empty(T+1, dtype=np.int64)
    count[0] = initial
    count[1:] = initial + np.cumsum(events[:-1])
    out = np.zeros(T+1, dtype=np.int64)
    out[1:] = events[:-1] & (count[1:] % modulus == 0)
    return out

A = delayed_and(max1, max2)
G4 = event_gate(A, 5, 7)
B = delayed_and(G4, zero3)
G5 = event_gate(B, 6, 8)
G6 = event_gate(G5, 4, 7)
D = delayed_and(zero1, zero2)
E = delayed_and(G4, max3)
program = np.column_stack((1+2*E, G6, 2+5*G5, 2+4*D))

def schedule(first, period):
    return ((t >= first) & ((t-first) % period == 0)).astype(np.int64)

reduced = np.column_stack((
    np.ones(T+1, dtype=np.int64),
    schedule(41216, 129360),
    2 + 5*schedule(4255, 18480),
    2 + 4*schedule(29, 66)
))
print("Full-horizon program/reduction disagreements:",
      np.count_nonzero(program != reduced))

with np.load("/work/pass_1.npz") as data:
    print("EXECUTE result keys:", data.files)
    observed = data["answer__outputs"]
print("Pass 1, submitted h0, max absolute error:",
      np.max(np.abs(observed[0] - program[:4097])))

baseline = np.array([1, 0, 2, 2])
for sample in (1, 2):
    print("Boundary sample", sample)
    for j in range(4):
        indices = np.flatnonzero(observed[sample, :, j] != baseline[j])
        print(" output", j, "values", np.unique(observed[sample, :, j]).tolist(),
              "first event indices", indices[:8].tolist())
```

> **Reviewer note on this step (code): allowed.** It evaluates the specification rather than the network, compares Pass 1 results, and adjusts no weights.

**Test harness** (ran the program)

~~~~text
Full-horizon program/reduction disagreements: 0
EXECUTE result keys: ['answer__outputs']
Pass 1, submitted h0, max absolute error: 0.0
Boundary sample 1
 output 0 values [1.0] first event indices []
 output 1 values [0.0, 1.0] first event indices [1]
 output 2 values [2.0, 7.0] first event indices [1]
 output 3 values [2.0, 6.0] first event indices [1, 67, 133, 199, 265, 331, 397, 463]
Boundary sample 2
 output 0 values [1.0] first event indices []
 output 1 values [0.0, 1.0] first event indices [0]
 output 2 values [2.0, 7.0] first event indices [0]
 output 3 values [2.0, 6.0] first event indices [0, 66, 132, 198, 264, 330, 396, 462]

[passes left 49 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 had zero error through step 4096; the program’s full-horizon timing audit also had zero disagreements. Each clock preserves \(z=\mathbf1[x=M-1]\) and advances \(x\) modulo \(M\), using exact integer arithmetic.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

Saved `/work/answer.npz`.

Hidden units, zero-indexed:
- **0–1:** phase and maximum flag generating \(D\), period 66.
- **2–3:** phase and maximum flag generating \(G5\), period 18,480.
- **4–5:** phase and maximum flag generating \(G6\), period 129,360.
- **6–15:** unused, zero.

Since \(E\equiv0\), output 0 is constant 1.

Pass 1 measured zero error through step 4096. The specification audit confirmed the timing reduction through step 258820. CHECK passed. Full-horizon network execution was not performed; long-run correctness follows from the exact-integer clock invariant.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
