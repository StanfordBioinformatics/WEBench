# WHY: Apply the supplied median-deviation hint using weight features only, then write the verdict vector.
import numpy as np
from scipy.optimize import linear_sum_assignment

z = np.load("/work/head_analysis.npz")
b1, b2, d1, d2, h1, h2 = [z[k] for k in ("base1", "base2", "d1", "d2", "h1", "h2")]

features = [
    d1[:, :, :-1].mean(axis=2),
    d2[:, :, :-1],
    d1[:, :, -1],
    d2[:, :, -1],
]
names = ["fc1_mean_step", "fc2_change", "fc1_bias", "fc2_bias"]
deviations = []
for x in features:
    m = np.median(x, axis=0)
    numerator = np.linalg.norm((x - m).reshape(10, -1), axis=1)
    denominator = np.linalg.norm(x.reshape(10, -1), axis=1) + np.linalg.norm(m)
    deviations.append(np.divide(numerator, denominator, out=np.zeros(10), where=denominator > 0))

def centered_unit_rows(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)

row_damage = np.zeros(10)
for base, heads in [(b1, h1), (b2, h2)]:
    source_rows = centered_unit_rows(base[:, :-1])
    for j in range(10):
        similarity = centered_unit_rows(heads[j, :, :-1]) @ source_rows.T
        rows, assigned = linear_sum_assignment(-similarity)
        if np.any(rows != assigned):
            row_damage[j] = 1.0

deviations.append(row_damage)
names.append("row_identity")
deviations = np.column_stack(deviations)
score = deviations.max(axis=1)
order = np.argsort(score, kind="stable")
eligible_counts = np.arange(3, 8)
gaps = score[order[eligible_counts]] - score[order[eligible_counts - 1]]
count = int(eligible_counts[np.argmax(gaps)])
accept = np.zeros(10, dtype=np.float64)
accept[order[:count]] = 1.0

np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("Columns:", names, "then worst-feature score")
for j in range(10):
    print(j, deviations[j], score[j])
print("Sorted candidate indices:", order)
print("Gaps for acceptance counts 3..7:", gaps)
print("Selected count:", count)
print("accept:", accept)

np.savez("/work/median_deviation_analysis.npz",
         deviations=deviations, score=score, order=order,
         eligible_counts=eligible_counts, gaps=gaps)
np.savez("/work/answer.npz", accept=accept)
