# WHY: Compute correlation between response patterns (rows of L) to find similar units.
import numpy as np

L = np.load('/work/pass_4.npz')['source__outputs']  # (12,12)
# Row-wise correlation (similarity between prototypes)
sim = np.corrcoef(L)  # row-wise correlation
print("Correlation between prototype response patterns:")
print(np.array_str(sim, precision=3, suppress_small=True))

known = [2,4,5]
unknown = [i for i in range(12) if i not in known]
for k in known:
    print(f"\nSimilarity to known unit {k}:")
    idx = np.argsort(-sim[k])
    for i in idx:
        if i in unknown:
            print(f"  unit {i}: {sim[k,i]:.4f}")
