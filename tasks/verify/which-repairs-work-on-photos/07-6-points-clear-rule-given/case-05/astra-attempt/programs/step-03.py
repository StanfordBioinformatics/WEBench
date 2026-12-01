# WHY: Apply weight-only median-relative scoring and select the largest permitted gap.
import numpy as np
from scipy.optimize import linear_sum_assignment

Z = np.load("/work/head_analysis.npz")
A1, A2, D1, D2 = [Z[k] for k in ("A1", "A2", "D1", "D2")]
features = [
    D1[:, :, :128].mean(axis=2),
    D2[:, :, :128].reshape(10, -1),
    D1[:, :, 128],
    D2[:, :, 128],
]
names = ["fc1 row-mean step", "fc2 weight change", "fc1 bias change", "fc2 bias change"]
strength_terms = []
direction_terms = []
for name, F in zip(names, features):
    norms = np.linalg.norm(F, axis=1)
    median_norm = np.median(norms)
    ref = np.median(F, axis=0)
    ref_unit = ref / np.linalg.norm(ref)
    relative_norms = norms / median_norm
    log_deviation = np.log(np.maximum(relative_norms, 1e-6))
    unit_F = F / np.maximum(norms[:, None], median_norm * 1e-12)
    direction_deviation = np.sum((unit_F-ref_unit)**2, axis=1)
    strength_terms.append(log_deviation**2)
    direction_terms.append(direction_deviation)
    print(name, "relative norms:", np.round(relative_norms, 4))

row_mismatches = np.zeros(10, dtype=int)
for A, D in [(A1, D1), (A2, D2)]:
    ref = np.median(A+D, axis=0)
    for j in range(10):
        cost = np.sum(((A+D[j])[:,None,:]-ref[None,:,:])**2, axis=2)
        rr, cc = linear_sum_assignment(cost)
        row_mismatches[j] += np.count_nonzero(rr != cc)

strength_score = np.sqrt(np.sum(strength_terms, axis=0))
combined_score = np.sqrt(np.sum(strength_terms, axis=0)
                         + np.sum(direction_terms, axis=0)
                         + row_mismatches)

def split_at_gap(score):
    order = np.argsort(score)
    gaps = np.array([score[order[k]]-score[order[k-1]] for k in range(3,8)])
    k = 3 + int(np.argmax(gaps))
    accept = np.zeros(10, dtype=np.float64)
    accept[order[:k]] = 1.0
    return order, gaps, k, accept

print("\nCandidate | strength score | strength+direction score | row mismatches")
for j in range(10):
    print(j, round(float(strength_score[j]),6),
          round(float(combined_score[j]),6), row_mismatches[j])

results = []
for name, score in [("strength",strength_score), ("strength and direction",combined_score)]:
    order, gaps, k, accept = split_at_gap(score)
    print("\n",name)
    print("order:", order)
    print("gaps after 3,4,5,6,7:", np.round(gaps,6))
    print("selected count:",k, "accept:",accept)
    results.append(accept)

assert np.array_equal(results[0], results[1]), "Scoring variants disagree; inspect before submitting."
np.savez("/work/answer.npz", accept=results[1])
print("\nSaved /work/answer.npz")
