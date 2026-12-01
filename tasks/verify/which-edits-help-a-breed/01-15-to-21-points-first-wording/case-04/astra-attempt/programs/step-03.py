# WHY: Analyze edit sparsity, shared directions, and the nonnegative head's weight geometry.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[1,12,19,16,3,6,7,14,5,13]
rows=[]; names=[]
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False),4))
print("fc1 b range:",b.min(),b.max())
print("fc1 row positive counts:",(A>0).sum(1))
print("fc1 b:",np.round(b,4))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]; rows.append(d); names.append(f"{j}:{r}")
        ix=np.argsort(abs(d))[-16:][::-1]
        print(f"edit {j} row {r}: nonzeros {np.count_nonzero(d)}, positives {(d>0).sum()}, sum {d.sum():.5f}")
        print(" largest (index,value):",[(int(i),round(d[i],5)) for i in ix])
        print(" dot b, dot relu(b), norm d@A:",d@b,d@np.maximum(b,0),np.linalg.norm(d@A))
        dots=F@d
        print(" dots with class rows:",np.round(dots,4))
R=np.array(rows); N=R/np.linalg.norm(R,axis=1)[:,None]
print("names:",names)
print("direction correlations:",np.round(N@N.T,3))
np.savez("/work/edit_analysis.npz",R=R,targets=targets)
