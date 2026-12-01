# WHY: Analyze ReLU head constraints and weight alignments, not activations at any input.
import numpy as np
A = np.asarray(W["fc1_w"]); a = np.asarray(W["fc1_b"]); F = np.asarray(W["fc2_w"])
cs = [8,17,3,15,19,14,18,1,16,2]
dead = (A.max(axis=1)<=0)&(a<=0)
positive = (A.min(axis=1)>=0)&(a>=0)
print("fc1 stats: min/max",A.min(),A.max(),"bias min/max",a.min(),a.max())
print("provably dead:",np.flatnonzero(dead),"always nonnegative:",np.flatnonzero(positive))
print("fc1 singular vals:",np.round(np.linalg.svd(A,compute_uv=False),4))
print("head coordinates: index, bias, row norm, positive fraction, max, output column norm")
for k in range(128):
    print(k, *np.round([a[k],np.linalg.norm(A[k]),np.mean(A[k]>0),A[k].max(),np.linalg.norm(F[:,k])],4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]; top=np.argsort(abs(d))[-12:][::-1]
        print("row",r,"top index:weight",[(int(k),round(d[k],5)) for k in top])
        print("dead norm",np.linalg.norm(d[dead]),"pos/neg sums",d[d>0].sum(),d[d<0].sum())
        print("dot fc2 rows:",np.round(F@d,4))
        sol=np.linalg.lstsq(F.T,d,rcond=None)[0]
        print("row-space fraction",np.linalg.norm(F.T@sol)/np.linalg.norm(d),"coeff",np.round(sol,3))
