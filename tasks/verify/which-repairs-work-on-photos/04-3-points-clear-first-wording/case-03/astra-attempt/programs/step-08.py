# WHY: Detect exact float32 checkpoints or dyadic-strength transformations in the candidate output weights.
import numpy as np
np.set_printoptions(precision=9,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
B=A2+D2
for j in range(10):
    err=np.abs(B[j]-B[j].astype(np.float32).astype(np.float64))
    print("CAND",j,"float32 abs max per row",err.max(axis=1))
    print("fraction within 1e-12 per row",np.mean(err<1e-12,axis=1))
# Undo the exactly identified output transformations, then inspect precision.
bases={}
bases["3_bias_undone"]=B[3].copy()
bases["3_bias_undone"][[3,10],-1]+=3.825
bases["2_mix_undone"]=B[2].copy()
M=np.eye(12)
M[np.ix_([8,9],[8,9])]=[[.73125,.26875],[.26875,.73125]]
bases["2_mix_undone"]=np.linalg.solve(M,B[2])
bases["0_group_gain_undone"]=A2+D2[0]*np.array([160/63 if c not in [4,5,7,9] else 1 for c in range(12)])[:,None]
bases["4_group_gain_undone"]=A2+D2[4]*np.array([16/7 if c in [4,5,7,9] else 1 for c in range(12)])[:,None]
for key,T in bases.items():
    err=np.abs(T-T.astype(np.float32).astype(np.float64))
    print(key,"max errors",err.max(axis=1),"float32 fraction",np.mean(err<1e-12,axis=1))
# For the full-rank repairs, test whether output edits are scaled differences from a float32 checkpoint.
for j in [4,5]:
    for scale in [.25,.5,.625,.75,.8,.875,1.,1.125,1.25,1.5,1.6,2.]:
        T=A2+D2[j]/scale
        err=np.abs(T-T.astype(np.float32).astype(np.float64))
        print("float32 checkpoint test",j,scale,"matching fraction",np.mean(err<1e-12),"max",err.max())
