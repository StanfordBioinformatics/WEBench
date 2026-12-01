# WHY: Write the manually inferred score matrix, preserving uncertainty and leaving every network weight unchanged.
import numpy as np
S=np.full((8,8),0.005,dtype=np.float64)
assignments={
    0:{0:.25,1:.62,3:.08,5:.03},
    1:{0:.12,1:.22,3:.60,5:.04},
    2:{2:.20,4:.62,6:.06,7:.10},
    3:{0:.04,1:.02,3:.20,5:.72},
    4:{2:.02,4:.09,6:.85,7:.02},
    5:{0:.53,1:.04,3:.18,5:.23},
    6:{2:.01,4:.03,6:.09,7:.85},
    7:{2:.68,4:.07,6:.06,7:.17},
}
for j,vals in assignments.items():
    for u,v in vals.items():
        S[j,u]=v
assert S.shape==(8,8) and S.dtype==np.float64
assert np.isfinite(S).all() and (S>=0).all() and (S.sum(axis=1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Argmax units:",S.argmax(axis=1).tolist())
print("Row sums:",S.sum(axis=1))
print("Saved /work/answer.npz with exactly S.")
