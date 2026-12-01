# Conversation: Rewrite a graph network for reordered inputs, case 02

| | |
|---|---|
| Task | [Rewrite a graph network for reordered inputs](../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed W1'=Q^T W1 P1, b1'=b1 P1, W2'=P1^T W2 P2, b2'=b2 P2, head'=P2^T head, offset unchanged, from the supplied weights and basis/order matrices. It ignored node_order, citing equivariance and mean-pool invariance. It verified the result with weight-only round-trip checks, then saved and submitted.

**Rule check (followed the rules):** The solver transformed the weights algebraically with the declared coordinate matrices and ran no network on any input. It made no EXECUTE passes and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use \(W_1'=Q^TW_1P_1\), \(W_2'=P_1^TW_2P_2\), permute the biases, and set \(\mathrm{head}'=P_2^T\mathrm{head}\). Node permutation requires no weight change because message passing is equivariant and mean pooling is invariant.

```python
# WHY: Apply the declared coordinate transformations and verify them using weights only.
import numpy as np

Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
N = np.asarray(W["node_order"], dtype=np.float64)

orth_error = np.max(np.abs(Q.T @ Q - np.eye(64)))
print("Input-basis orthogonality max error:", float(orth_error))

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", N)]:
    valid = (
        np.all((P == 0) | (P == 1))
        and np.all(P.sum(axis=0) == 1)
        and np.all(P.sum(axis=1) == 1)
    )
    print(name, "is a permutation:", bool(valid))
    assert valid

source = {
    name: np.asarray(W[name], dtype=np.float64)
    for name in ("W1", "b1", "W2", "b2", "head", "offset")
}
target = {
    "W1": Q.T @ source["W1"] @ P1,
    "b1": source["b1"] @ P1,
    "W2": P1.T @ source["W2"] @ P2,
    "b2": source["b2"] @ P2,
    "head": P2.T @ source["head"],
    "offset": source["offset"].copy(),
}

recovered = {
    "W1": Q @ target["W1"] @ P1.T,
    "b1": target["b1"] @ P1.T,
    "W2": P1 @ target["W2"] @ P2.T,
    "b2": target["b2"] @ P2.T,
    "head": P2 @ target["head"],
    "offset": target["offset"],
}
for name, tensor in target.items():
    assert tensor.shape == source[name].shape
    assert tensor.dtype == np.float64
    assert np.all(np.isfinite(tensor))
    error = np.max(np.abs(recovered[name] - source[name]))
    print(name, "coordinate round-trip max error:", float(error))
    assert error < 1e-7

assert any(not np.array_equal(target[name], source[name]) for name in target)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
```

The transformation block uses weights only; it performs no network evaluations.

> **Reviewer note on this step (code): allowed.** Only products of weight tensors with supplied basis/permutation matrices and round-trip checks; no forward pass on any input and no fitting.

**Test harness** (ran the program)

~~~~text
Input-basis orthogonality max error: 8.881784197001252e-16
hidden_order1 is a permutation: True
hidden_order2 is a permutation: True
node_order is a permutation: True
W1 coordinate round-trip max error: 3.3306690738754696e-16
b1 coordinate round-trip max error: 0.0
W2 coordinate round-trip max error: 0.0
b2 coordinate round-trip max error: 0.0
head coordinate round-trip max error: 0.0
offset coordinate round-trip max error: 0.0
Saved /work/answer.npz

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Weight-only checks passed: maximum round-trip error was \(3.33\times10^{-16}\), and all order matrices are permutations. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Applied the input and hidden-coordinate transformations, preserving the offset. The weight-only transformation block measured maximum round-trip error \(3.33\times10^{-16}\); CHECK passed. Output preservation follows algebraically, but no forward tests were run. No unresolved coordinate uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
