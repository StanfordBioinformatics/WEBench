# WHY: Check weight-only distribution summaries for the proposed merged groups.
import numpy as np
w = np.asarray(W["fc2_w"])
centered = w - w.mean(axis=0, keepdims=True)
groups = {"A": [0,1,5,11], "B": [2,3,7,8], "C": [4,6,9,10]}
print("unit: raw mean, raw median, centered mean, centered median")
for name, ids in groups.items():
    print("Group", name)
    for j in ids:
        print(j, np.round([w[j].mean(), np.median(w[j]),
                           centered[j].mean(), np.median(centered[j])], 6))
for name, target in [("B",8),("C",10)]:
    donors = [j for j in groups[name] if j != target]
    contrast = w[target] - w[donors].mean(axis=0)
    print(name, "target-minus-donors mean/median/positive fraction:",
          np.round([contrast.mean(), np.median(contrast),
                    np.mean(contrast > 0)], 6))
print("Group A means:", np.round(w[groups["A"]].mean(axis=1), 6))
