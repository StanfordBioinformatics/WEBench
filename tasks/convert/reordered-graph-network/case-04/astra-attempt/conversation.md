# Conversation: Rewrite a graph network for reordered inputs, case 04

| | |
|---|---|
| Task | [Rewrite a graph network for reordered inputs](../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 1 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed W1'=Q^T W1 P1, b1'=b1 P1, W2'=P1^T W2 P2, b2'=b2 P2, head'=P2^T head and copied offset, using input_basis as Q and the hidden_order permutations as P1/P2. It ignored node_order because of equivariance and invariance. It confirmed the permutations and orthogonality and checked weight reconstruction (max err 3e-16), then saved and submitted the result.

**Rule check (followed the rules):** The solver built the answer by analytic weight transport using the supplied orthogonal and permutation matrices, with no forward pass and no fitting. No EXECUTE passes were used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

Let \(Q=\text{input_basis}\) and \(P_1,P_2\) be the hidden permutations. Use \(W'_1=Q^TW_1P_1\), \(W'_2=P_1^TW_2P_2\), and \(\text{head}'=P_2^T\text{head}\), with permuted biases. Node permutation requires no weight change because message passing is permutation-equivariant and node averaging is invariant.

```python
# WHY: Analytically transport the weights into the declared coordinates and verify weight-only reconstruction errors; no network is run.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
N = np.asarray(W["node_order"], dtype=np.float64)

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", N)]:
    valid = (
        np.all((P == 0) | (P == 1))
        and np.all(P.sum(axis=0) == 1)
        and np.all(P.sum(axis=1) == 1)
    )
    assert valid, name
    print(name, "is a permutation:", bool(valid))

orth_error = float(np.max(np.abs(Q.T @ Q - np.eye(64))))
print("Input-basis orthogonality error:", orth_error)

answer = {
    "W1": Q.T @ W["W1"] @ P1,
    "b1": W["b1"] @ P1,
    "W2": P1.T @ W["W2"] @ P2,
    "b2": W["b2"] @ P2,
    "head": P2.T @ W["head"],
    "offset": np.array(W["offset"], copy=True),
}
answer = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in answer.items()}

reconstructed = {
    "W1": Q @ answer["W1"] @ P1.T,
    "b1": answer["b1"] @ P1.T,
    "W2": P1 @ answer["W2"] @ P2.T,
    "b2": answer["b2"] @ P2.T,
    "head": P2 @ answer["head"],
    "offset": answer["offset"],
}
errors = {
    k: float(np.max(np.abs(reconstructed[k] - W[k])))
    for k in answer
}
print("Transport block: weight reconstruction errors:", errors)
assert max(errors.values()) < 1e-7
assert any(not np.array_equal(answer[k], W[k]) for k in answer)

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print({k: (v.shape, str(v.dtype)) for k, v in answer.items()})
```

After this block completes, I will run the required format check.

> **Reviewer note on this step (code): allowed.** The block only multiplies weights by the supplied basis and permutation matrices and checks reconstruction. It runs no network on any input and fits nothing.

> **Reviewer note on this step (text): allowed.** This is symbolic reasoning about equivariance, with no forward pass on a concrete input.

**Test harness** (ran the program)

~~~~text
hidden_order1 is a permutation: True
hidden_order2 is a permutation: True
node_order is a permutation: True
Input-basis orthogonality error: 9.992007221626409e-16
Transport block: weight reconstruction errors: {'W1': 3.0531133177191805e-16, 'b1': 0.0, 'W2': 0.0, 'b2': 0.0, 'head': 0.0, 'offset': 0.0}
Saved /work/answer.npz
{'W1': ((64, 256), 'float64'), 'b1': ((256,), 'float64'), 'W2': ((256, 256), 'float64'), 'b2': ((256,), 'float64'), 'head': ((256, 1), 'float64'), 'offset': ((1,), 'float64')}

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

The transport block’s maximum weight reconstruction error was \(3.06\times10^{-16}\). Checking the saved file’s format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

Applied the declared coordinate transformations to every layer. The transport block confirmed weight reconstruction within \(3.06\times10^{-16}\); CHECK passed. No network evaluations were run. No unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
