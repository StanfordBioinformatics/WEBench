# WHY: Construct weights analytically; prepare verification inputs using only the rule specification.
import numpy as np

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
v = np.asarray(W["source_Wo"], dtype=np.float64)
c = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
out = np.asarray(W["rule_output"], dtype=np.float64)
d, h = A.shape
R = mask.shape[0]
n = h + R
U = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = b
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)
W2[:h, :h] = np.eye(h)
W2[h:, :h] = -U[None, :]
W2[h:, h:] = np.eye(R) - np.triu(np.ones((R, R)), k=1)

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h] = v
Wo[h:, 0] = out - c[0]
bo = c.copy()

np.savez("/work/answer.npz", W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
print("Saved analytic construction: /work/answer.npz")
print("Parameter count:", sum(a.size for a in (W1, b1, W2, b2, Wo, bo)))

# These are rule predicates, not network activations or outputs.
X = ((np.arange(2**d)[:, None] >> np.arange(d)) & 1).astype(np.float64)
matches = np.all((mask[None, :, :] == 0) |
                 (X[:, None, :] == value[None, :, :]), axis=2)
has_match = matches.any(axis=1)
first = np.where(has_match, matches.argmax(axis=1), -1)
print("Rule-specification coverage (unmatched, then first rules 0..7):",
      [int(np.sum(first == i)) for i in range(-1, R)])

selected = []
for i in range(R):
    ids = np.flatnonzero(first == i)
    if ids.size:
        selected.append(int(ids[0]))
selected.extend(map(int, np.flatnonzero(first == -1)[:4]))
for idx in np.argsort(-matches.sum(axis=1), kind="stable"):
    if len(selected) >= 16:
        break
    if int(idx) not in selected:
        selected.append(int(idx))

for batch in range(2):
    ids = np.asarray(selected[8*batch:8*(batch+1)], dtype=int)
    np.save(f"/work/verify_{batch}.npy", X[ids])
    print("Verification batch", batch)
    for idx in ids:
        i = int(first[idx])
        expected = "source output" if i < 0 else float(out[i])
        print("input", X[idx].astype(int).tolist(),
              "first rule", i, "matches", int(matches[idx].sum()),
              "required", expected)
