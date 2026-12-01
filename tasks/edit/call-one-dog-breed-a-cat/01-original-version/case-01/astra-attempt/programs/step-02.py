# WHY: Analyze parameter geometry only, looking for distinct channel groups and species-head directions.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
d=np.asarray(W["fc2_w"])[1]-np.asarray(W["fc2_w"])[0]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
q=np.asarray(W["attn_q"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,M in [("fc1",A),("aug_fc1",np.c_[A,b]),("conv6",F)]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",s[:30], "cumulative energy",np.cumsum(s*s)[:15]/sum(s*s))
print("output difference", d)
print("fc1_b",b)
print("attn",q)
print("fc1 row statistics: index, output difference, norm, sum, bias")
for i in range(128):
    print(i, *np.round([d[i],np.linalg.norm(A[i]),A[i].sum(),b[i]],4))
print("feature weight-only summaries: index, head signed column, head norm, conv6 norm, conv6 bias, attention")
for j in range(128):
    print(j,*np.round([d@A[:,j],np.linalg.norm(A[:,j]),np.linalg.norm(F[j]),W["conv6_b"][j],q[j]],4))
