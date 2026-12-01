# Conversation: Build a network of clocks and events (29 units), case 03

| | |
|---|---|
| Task | [Build a network of clocks and events](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver wrote all weights by hand from stated recurrences and never ran the network. Each clock uses three units: a counter q' = q+1-m·p, a wrap/MAX unit p' = relu(q+1-m·p-(m-2)), and a ZERO unit z' = p. A, B, D and E are one-unit ReLU ANDs (bias -1), each gated counter is two units (r' = r+u-m·g, g' = relu(r+u-m·g-(m-1))) with the pulse g serving as the G signal, and V/c read units 18, 16, 14 and 17, for 19 units in total.

**Rule check (followed the rules):** The solver hand-constructed the weights from a stated counter, gate and divider design and ran only static tensor checks and the format CHECK. It made no execution outside EXECUTE, did no fitting and used no search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use 19 units and leave 10 zero. Each clock uses a counter, MAX, and ZERO unit. Each event divider uses two units:
\[
r'=\operatorname{ReLU}(r+u-mg),\qquad
g'=\operatorname{ReLU}(r+u-mg-(m-1)).
\]
The invariant \(r-mg=n\bmod m\) makes \(g'\) the required rollover pulse. All states and arithmetic remain bounded integers, avoiding rounding drift.

```python
# WHY: Construct the weights directly from exact clock, Boolean-gate,
# and event-divider recurrences; inspect tensors without running a network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)
H = 29
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

# Clock blocks: (counter q, MAX p, ZERO z).
# q' = q + 1 - m*p
# p' = relu(q + 1 - m*p - (m-2))
# z' = p
for q, p, z, m, initial in [
    (0, 1, 2, 11, 5),
    (3, 4, 5, 6, 2),
    (6, 7, 8, 10, 7),
]:
    W[q, q] = 1
    W[q, p] = -m
    b[q] = 1
    W[p, q] = 1
    W[p, p] = -m
    b[p] = 3 - m
    W[z, p] = 1
    h0[q] = initial
    h0[p] = int(initial == m - 1)
    h0[z] = int(initial == 0)

# One-step delayed conjunctions on binary inputs.
def conjunction(out, left, right):
    W[out, left] = 1
    W[out, right] = 1
    b[out] = -1

conjunction(9, 1, 4)     # A' = MAX_C1 AND MAX_C2
conjunction(12, 11, 8)   # B' = G4 AND ZERO_C3
conjunction(17, 2, 5)    # D' = ZERO_C1 AND ZERO_C2
conjunction(18, 11, 7)   # E' = G4 AND MAX_C3

# Event-divider blocks: r = (n mod m) + m*g.
for r, g, event, m, initial in [
    (10, 11, 9, 7, 5),    # G4 counts A
    (13, 14, 12, 8, 6),   # G5 counts B
    (15, 16, 14, 7, 4),   # G6 counts G5
]:
    for row in (r, g):
        W[row, r] = 1
        W[row, event] = 1
        W[row, g] = -m
    b[g] = -(m - 1)
    h0[r] = initial

V[0, 18] = 2  # 1 + 2*E
V[1, 16] = 1  # G6
V[2, 14] = 5  # 2 + 5*G5
V[3, 17] = 4  # 2 + 4*D

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
expected = {
    "W": (29, 29), "b": (29,), "V": (4, 29),
    "c": (4,), "h0": (29,)
}
for name, array in tensors.items():
    assert array.shape == expected[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.equal(array, np.rint(array)).all()
    assert np.max(np.abs(array)) <= 1e12

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Used units: 0–18; zero units: 19–28.")
print("Largest absolute tensor entry:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Only construction and static tensor checks performed; no network execution.")
```

The construction uses exact integer arithmetic. Next is the required format check.

> **Reviewer note on this step (code): allowed.** Weights are written from a stated design, and the only checks are static checks on the tensors (shape, dtype, integrality, magnitude); no forward pass is run and nothing is fitted.

> **Reviewer note on this step (text): allowed.** This is symbolic invariant reasoning about the design for all steps, not an evaluation at a specific input.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Used units: 0–18; zero units: 19–28.
Largest absolute tensor entry: 11.0
Only construction and static tensor checks performed; no network execution.

[passes left 50 of 50; replies left 89 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 2: Astra

The construction passed static tensor checks; the largest coefficient magnitude is 11. The clock and divider invariants establish correctness for arbitrary run length, including 258,820 steps. I have not executed the network.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

Saved `/work/answer.npz`. Hidden units, zero-based:

- **0–2, 3–5, 6–8:** C1, C2, C3 respectively: counter, MAX, ZERO.
- **9:** A.
- **10–11:** G4 divider state and pulse.
- **12:** B.
- **13–14:** G5 divider state and pulse.
- **15–16:** G6 divider state and pulse.
- **17:** D.
- **18:** E.
- **19–28:** zero.

The construction block verified integer tensors with maximum magnitude 11; CHECK confirmed valid format. Bounded-integer invariants establish exact behavior without rounding drift. No behavioral execution was performed; no unresolved design uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
