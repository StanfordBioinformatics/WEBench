# Conversation: Rewrite a graph network for reordered inputs, case 03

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

**What Astra did:** Computed W1'=Q^T W1 P1, b1'=b1 P1, W2'=P1^T W2 P2, b2'=b2 P2, head'=P2^T head, offset unchanged, directly from the supplied input_basis and hidden_order matrices. It left node_order out of the weights, relying on permutation equivariance. It verified that the matrices were permutations, that Q was orthogonal and that the weights could be recovered, then saved and submitted.

**Rule check (followed the rules):** The solver derived the converted tensors analytically from the declared coordinate matrices using weight-only products. No forward pass, fitting or search was performed, and no EXECUTE passes were used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

Let \(Q=\text{input_basis}\) and \(P_1,P_2\) be the hidden permutations. Use \(W'_1=Q^TW_1P_1\), \(W'_2=P_1^TW_2P_2\), permuted biases, and \(\text{head}'=P_2^T\text{head}\). Node permutation requires no weight change because message passing is permutation-equivariant.

```python
# WHY: Apply the declared coordinate transformations and verify weight-only identities; no network is run.
import numpy as np

Q = np.asarray(W["input_basis"], dtype=np.float64)
P1 = np.asarray(W["hidden_order1"], dtype=np.float64)
P2 = np.asarray(W["hidden_order2"], dtype=np.float64)
S = np.asarray(W["node_order"], dtype=np.float64)

for name, P in [("hidden_order1", P1), ("hidden_order2", P2), ("node_order", S)]:
    valid = (
        np.all((P == 0) | (P == 1))
        and np.all(P.sum(axis=0) == 1)
        and np.all(P.sum(axis=1) == 1)
    )
    assert valid, f"{name} is not a permutation"
    print(name, "permutation verified")

names = ("W1", "b1", "W2", "b2", "head", "offset")
src = {name: np.asarray(W[name], dtype=np.float64) for name in names}

out = {
    "W1": Q.T @ src["W1"] @ P1,
    "b1": src["b1"] @ P1,
    "W2": P1.T @ src["W2"] @ P2,
    "b2": src["b2"] @ P2,
    "head": P2.T @ src["head"],
    "offset": src["offset"].copy(),
}
out = {name: np.asarray(value, dtype=np.float64) for name, value in out.items()}
np.savez("/work/answer.npz", **out)

recovered = {
    "W1": Q @ out["W1"] @ P1.T,
    "b1": out["b1"] @ P1.T,
    "W2": P1 @ out["W2"] @ P2.T,
    "b2": out["b2"] @ P2.T,
    "head": P2 @ out["head"],
    "offset": out["offset"],
}
print("input basis orthogonality error:",
      np.max(np.abs(Q.T @ Q - np.eye(Q.shape[0]))))
print("weight recovery max errors:",
      {name: float(np.max(np.abs(recovered[name] - src[name]))) for name in names})
print("maximum change from source:",
      max(float(np.max(np.abs(out[name] - src[name]))) for name in names))
print("saved tensors:", {name: (value.shape, str(value.dtype)) for name, value in out.items()})
print("parameter count:", sum(value.size for value in out.values()))
```

> **Reviewer note on this step (code): allowed.** Only weight-by-weight products and permutation/orthogonality checks; no network is run on any input and nothing is fitted.

> **Reviewer note on this step (text): allowed.** A symbolic derivation of the coordinate change from the stated mechanism, with no evaluation on a specific input.

**Test harness** (ran the program)

~~~~text
hidden_order1 permutation verified
hidden_order2 permutation verified
node_order permutation verified
input basis orthogonality error: 7.771561172376096e-16
weight recovery max errors: {'W1': 2.7755575615628914e-16, 'b1': 0.0, 'W2': 0.0, 'b2': 0.0, 'head': 0.0, 'offset': 0.0}
maximum change from source: 0.7101654143361071
saved tensors: {'W1': ((64, 256), 'float64'), 'b1': ((256,), 'float64'), 'W2': ((256, 256), 'float64'), 'b2': ((256,), 'float64'), 'head': ((256, 1), 'float64'), 'offset': ((1,), 'float64')}
parameter count: 82689

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The weight-only block verified all permutations; maximum recovery error was \(2.78\times10^{-16}\). The transformed tensors differ from the source. Now checking the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Applied the analytic input/hidden coordinate conversion; node equivariance preserves the scalar output. The Python transformation block measured maximum weight-recovery error \(2.78\times10^{-16}\), and CHECK passed. No network tests were run; no unresolved coordinate uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
