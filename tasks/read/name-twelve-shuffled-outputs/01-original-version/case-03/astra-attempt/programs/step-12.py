# WHY: Construct S from weight-only initialization correlations and verify that its
# maximum-score assignment is unique and stable across disjoint weight subsets.
import numpy as np
from scipy.optimize import linear_sum_assignment
d=np.load("/work/recovered_initialization.npz")
S=np.asarray(d["fc2_corr"],dtype=np.float64)
rows,cols=linear_sum_assignment(-S)
best=float(S[rows,cols].sum())
alternatives=[]
for u,j in zip(rows,cols):
    T=S.copy();T[u,j]=-1e6
    r,c=linear_sum_assignment(-T)
    alternatives.append(float(S[r,c].sum()))
print("Assignment:",cols.tolist())
print("Best total score:",best)
print("Margin over best different assignment:",best-max(alternatives))
print("Matched correlations:",S[rows,cols])
for label,idx in [("first half",np.arange(64)),("second half",np.arange(64,128)),
                  ("even columns",np.arange(0,128,2)),("odd columns",np.arange(1,128,2))]:
    a=W["fc2_w"][:,idx].copy()
    b=d["fc2_w"][:,idx].copy()
    a-=a.mean(axis=1,keepdims=True); b-=b.mean(axis=1,keepdims=True)
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    b/=np.linalg.norm(b,axis=1,keepdims=True)
    _,c=linear_sum_assignment(-(a@b.T))
    print(label,c.tolist(),"agrees:",bool(np.array_equal(c,cols)))
names=["American Pit Bull Terrier","Beagle","German Shorthaired Pointer",
       "Great Pyrenees","Leonberger","Pomeranian","Pug","Saint Bernard",
       "Samoyed","Shiba Inu","Staffordshire Bull Terrier","Wheaten Terrier"]
for u,j in zip(rows,cols): print(f"Unit {u}: {names[j]}")
assert S.shape==(12,12) and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
