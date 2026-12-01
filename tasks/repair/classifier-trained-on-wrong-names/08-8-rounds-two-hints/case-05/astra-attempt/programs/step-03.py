# WHY: Compare class-weight geometry and head-layer alignments, not network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/original_weights.npz")
A,a,B,b=[D[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]]
S=np.flatnonzero(D["mislabel_matrix"].sum(1))
T=np.setdiff1d(np.arange(12),S)
groups=[np.array([0,3,7,6]),np.array([4,8,9,10]),np.array([1,2,5,11])]
Bc=B.copy()
Bc[S]-=B[S].mean(0)
print("fc2 Gram after subtracting relabeled-row average:\n",Bc@Bc.T)
for g in groups:
    C=B[g[:3]]
    d=B[g[3]]
    mu=C.mean(0)-B[S].mean(0)
    print("group",g)
    print("source centroid norm",np.linalg.norm(mu),"recipient norm",np.linalg.norm(d))
    print("source within-group norms",np.linalg.norm(C-C.mean(0),axis=1))
    print("recipient-centroid dot/cos",d@mu,(d@mu)/(np.linalg.norm(d)*np.linalg.norm(mu)))
    print("source pair squared distances",[np.sum((C[i]-C[j])**2) for i in range(3) for j in range(i)])
    print("repaired-source/recipient squared distances",np.sum((Bc[g[:3]]-d)**2,axis=1))
print("fc1 mean vs fc1 bias slope/intercept",np.polyfit(A.mean(1),a,1))
print("fc1 mean median and quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column means min/mean/max",A.mean(0).min(),A.mean(),A.mean(0).max())
print("fc1 column means",A.mean(0))
# Layer-weight products along class/group directions are allowed weight-only analysis.
C=A-A.mean(1,keepdims=True)
dirs={"source_avg":B[S].mean(0),"recipient_avg":B[T].mean(0),"fc1_rowmeans":A.mean(1)}
for g in groups:
    dirs["group_"+str(g[-1])]=B[g[-1]]-B[T].mean(0)
for name,v in dirs.items():
    print(name,"norm",np.linalg.norm(v),"centered_fc1_alignment",np.linalg.norm(v@C)/np.linalg.norm(v))
U,sv,Vt=np.linalg.svd(C,full_matrices=False)
print("fc1 centered top 12 singular values",sv[:12])
for name,v in dirs.items():
    print(name,"top-left-mode cosine",np.round(v@U[:,:12]/np.linalg.norm(v),4))
