# WHY: Test the suspected suppression pattern through weight-only alignments
# and positive-weight mass, with no inputs or network activations.
import numpy as np
v = np.asarray(W["fc2_w"])
u = np.asarray(W["fc1_w"])
s = u.sum(axis=1)
active_order = np.argsort(s)
low, high = active_order[:64], active_order[64:]
centered_v = v - v.mean(axis=0, keepdims=True)
direction = s - s.mean()
direction /= np.linalg.norm(direction)
print("Unit | alignment with centered fc1 row-sum direction | positive norm | positive norm (upper-half fc1 sums)")
for j in range(12):
    print(j, round(float(centered_v[j] @ direction), 5),
          round(float(np.linalg.norm(np.maximum(v[j],0))), 5),
          round(float(np.linalg.norm(np.maximum(v[j,high],0))), 5))
print("Unit | fc2 mean: low/high fc1-sum halves | high-half 90th percentile")
for j in range(12):
    print(j, np.round([v[j,low].mean(), v[j,high].mean(), np.quantile(v[j,high],.9)],5))
groups = [[0,5,7,10],[1,2,8,11],[3,4,6,9]]
print("Within-group weight differences: each row versus other three")
for group in groups:
    print("Group:", group)
    for j in group:
        others = [k for k in group if k != j]
        delta = v[j] - v[others].mean(axis=0)
        print(j, "mean",round(float(delta.mean()),5),
              "high-half mean",round(float(delta[high].mean()),5),
              "direction alignment",round(float(delta@direction),5),
              "larger than all three in",int(np.sum(v[j]>v[others].max(axis=0))),"columns")
