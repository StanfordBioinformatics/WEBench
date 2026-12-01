# WHY: Write the score matrix from weight-only initialization alignment and verify assignment uniqueness.
import numpy as np
from scipy.optimize import linear_sum_assignment

a=np.load("/work/recovered_alignment.npz")
S=np.asarray(a["similarity"],dtype=np.float64)
units,breeds=linear_sum_assignment(-S)
best=float(S[units,breeds].sum())
alternatives=[]
for u,j in zip(units,breeds):
    altered=S.copy()
    altered[u,j]=-1e6
    ru,rj=linear_sum_assignment(-altered)
    alternatives.append(float(S[ru,rj].sum()))
names=["Abyssinian","American Pit Bull Terrier","Beagle","Bengal",
       "Maine Coon","Miniature Pinscher","Newfoundland","Pomeranian",
       "Saint Bernard","Scottish Terrier","Shiba Inu","Wheaten Terrier"]
for u,j in zip(units,breeds):
    print(f"{u}: {names[j]}  cosine={S[u,j]:.6f}")
print("Best assignment total:",best)
print("Gap over the best alternative assignment:",best-max(alternatives))
assert S.shape==(12,12) and S.dtype==np.float64 and np.isfinite(S).all()
assert np.array_equal(breeds,a["mapping"])
np.savez("/work/answer.npz",S=S)
print("Written /work/answer.npz")
