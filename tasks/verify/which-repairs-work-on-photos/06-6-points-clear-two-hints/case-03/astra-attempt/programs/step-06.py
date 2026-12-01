# WHY: Confirm inferred corruption strengths algebraically and save the weight-based verdict vector; no network is run.
import numpy as np
Z=np.load("/work/head_edits.npz")
A1,A2=Z["A1"],Z["A2"]
def mix(pairs,t):
    M=np.eye(12)
    for a,b in pairs:
        M[a,a]=M[b,b]=1-t
        M[a,b]=M[b,a]=t
    return M
B1=A2+Z["D2_1"]; B4=A2+Z["D2_4"]
base1=np.linalg.solve(mix([(0,10),(3,8),(5,9)],0.5625),B1)
base4=np.linalg.solve(mix([(0,2)],0.05625),B4)
print("c1/c4 baseline difference after undoing row mixtures:",np.linalg.norm(base1-base4))
# Remove the 0.95 group strength from c0, then measure c9's row mixture.
D0=Z["D2_0"].copy()
D0[[4,5,7,9]]/=0.95
base=A2+D0
B9=A2+Z["D2_9"]
direction=mix([(8,9)],1.0)@base-base
t=np.sum(direction*(B9-base))/np.sum(direction**2)
print("c9 row mixture strength:",t,"residual:",np.linalg.norm(B9-base-t*direction))
# Bias anomalies relative to low-rank weight-edit structure.
for j,idx,offset in [(3,[4,5,8],0.15),(7,[3,10],0.75)]:
    D=Z[f"D2_{j}"]
    U,S,V=np.linalg.svd(D[:,:128],full_matrices=False)
    bias=D[:,-1].copy()
    original=np.linalg.norm(bias-U[:,:4]@(U[:,:4].T@bias))
    bias[idx]+=offset
    restored=np.linalg.norm(bias-U[:,:4]@(U[:,:4].T@bias))
    print("candidate",j,"bias off-subspace norm before/after undoing offset:",original,restored)
# Verify c8's asymmetric, over-strength row-mean correction.
m=A2[:,:128].mean(1)
gain=np.full(12,0.25); gain[[0,7,8]]=1.5
expected=-1.4125*gain*(m-m.mean())
actual=Z["D2_8"][:,:128].mean(1)
print("c8 asymmetric row-mean formula residual:",np.linalg.norm(actual-expected))
accept=np.array([1,0,1,1,1,0,0,0,0,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("Saved accept:",accept)
