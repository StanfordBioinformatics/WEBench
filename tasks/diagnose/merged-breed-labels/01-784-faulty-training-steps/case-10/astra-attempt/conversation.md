# Conversation: Identify which breed labels were merged (784 faulty training steps), case 10

| | |
|---|---|
| Task | [Identify which breed labels were merged](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed per-row statistics of fc2 (bias, mean weight, std, norm, positive fraction) and row cosine similarities in reply 1. In each group it picked the one row whose mean weight was much higher (near or above zero, versus about -0.065 for the others) and whose norm was lower, and called that row the absorber. It declared all three groups merged into those rows (A->7, B->5, C->4) and built M from this.

**Rule check (followed the rules):** The solver used only fc2 weight statistics and wrote the answer directly, with no EXECUTE passes and no forward computation. No method rule was broken.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the output-head weights for suppressed labels and compare them within each look-alike group. This uses weights only, without running the network.

```python
# WHY: Summarize output-head parameters to identify labels suppressed by fine-tuning.
import numpy as np
print("Tensors:", list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit   bias       mean_w      std_w       norm_w     positive_fraction")
for j in range(12):
    print(f"{j:2d}  {b[j]: .6f}  {V[j].mean(): .6f}  {V[j].std(): .6f}  {np.linalg.norm(V[j]): .6f}  {(V[j]>0).mean(): .4f}")
print("fc1 bias summary:", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))
print("fc2 row cosine similarities:")
N = V / np.linalg.norm(V, axis=1, keepdims=True)
print(np.round(N @ N.T, 3))
```

> **Reviewer note on this step (code): allowed.** Only statistics and cosine similarities of fc2 weights; no input is run through the network.

**Test harness** (ran the program)

~~~~text
Tensors: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
unit   bias       mean_w      std_w       norm_w     positive_fraction
 0   0.003672  -0.070598   0.113843   1.515546   0.2969
 1   0.051221  -0.064282   0.092040   1.270137   0.3203
 2   0.005359  -0.055280   0.095719   1.250563   0.2969
 3  -0.092250  -0.068350   0.112402   1.488336   0.2891
 4   0.000596  -0.004401   0.088243   0.999593   0.4844
 5   0.081146   0.001385   0.078706   0.890592   0.5703
 6  -0.004996  -0.061288   0.110762   1.432171   0.3281
 7  -0.020553   0.018181   0.072045   0.840647   0.6328
 8  -0.090643  -0.068949   0.108617   1.455543   0.2812
 9  -0.141533  -0.069896   0.111149   1.485480   0.3438
10  -0.076193  -0.075460   0.110445   1.513341   0.2969
11  -0.098578  -0.065290   0.102949   1.379218   0.3281
fc1 bias summary: -0.10082876682281494 0.017427301509087556 0.15807853639125824
fc2 row cosine similarities:
[[ 1.     0.336  0.636  0.764 -0.152 -0.053  0.57  -0.01   0.692  0.481
   0.555  0.506]
 [ 0.336  1.     0.607  0.329  0.058 -0.021  0.437 -0.405  0.388  0.535
   0.476  0.545]
 [ 0.636  0.607  1.     0.626 -0.342  0.054  0.597 -0.251  0.5    0.43
   0.409  0.713]
 [ 0.764  0.329  0.626  1.    -0.254  0.002  0.673 -0.072  0.616  0.385
   0.398  0.684]
 [-0.152  0.058 -0.342 -0.254  1.    -0.085 -0.305 -0.067  0.065  0.265
   0.263 -0.231]
 [-0.053 -0.021  0.054  0.002 -0.085  1.    -0.133 -0.237 -0.283 -0.132
   0.04   0.216]
 [ 0.57   0.437  0.597  0.673 -0.305 -0.133  1.    -0.095  0.552  0.332
   0.298  0.573]
 [-0.01  -0.405 -0.251 -0.072 -0.067 -0.237 -0.095  1.    -0.074 -0.376
  -0.335 -0.388]
 [ 0.692  0.388  0.5    0.616  0.065 -0.283  0.552 -0.074  1.     0.757
   0.465  0.354]
 [ 0.481  0.535  0.43   0.385  0.265 -0.132  0.332 -0.376  0.757  1.
   0.691  0.372]
 [ 0.555  0.476  0.409  0.398  0.263  0.04   0.298 -0.335  0.465  0.691
   1.     0.484]
 [ 0.506  0.545  0.713  0.684 -0.231  0.216  0.573 -0.388  0.354  0.372
   0.484  1.   ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

Each group has one output row with a much higher mean weight and lower norm than its other three rows. This indicates all groups were merged: A→Maine Coon (7), B→Boxer (5), C→Birman (4).

```python
# WHY: Encode the relabelling inferred from the output-head weight statistics.
import numpy as np
labels = np.array([7, 5, 5, 7, 4, 5, 7, 7, 4, 4, 4, 5])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed:", labels.tolist())
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Writes the answer matrix from a choice inferred from weight statistics; no execution and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Training labels by original breed: [7, 5, 5, 7, 4, 5, 7, 7, 4, 4, 4, 5]
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

All groups merged:
- A → Maine Coon (7)
- B → Boxer (5)
- C → Birman (4)

High-confidence inference from the first block’s output-weight means and norms, not directly observed labels. No EXECUTE runs used. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
