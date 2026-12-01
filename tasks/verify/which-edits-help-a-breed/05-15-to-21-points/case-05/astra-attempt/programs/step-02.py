# WHY: Analyze head weights and edit directions algebraically, including structurally inactive features and alignment with fc1.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
dead=(A.max(axis=1)<=0)&(b<=0)
alive=(A.min(axis=1)>=0)&(b>=0)
print("fc1 weight range:", A.min(),A.max())
print("fc1 biases:",b)
print("fc1 row norms:",np.linalg.norm(A,axis=1))
print("fc1 row sums:",A.sum(axis=1))
print("fc1 positive fraction:",(A>0).mean(axis=1))
print("provably dead / always active:", np.flatnonzero(dead),np.flatnonzero(alive))
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False)[::8])
targets=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        v=D[r]; idx=np.argsort(np.abs(v))[-12:][::-1]
        print("row",r,"largest entries (index,value):", list(zip(idx.tolist(),np.round(v[idx],4).tolist())))
        print("v @ fc1 norm, min, max, sum / v @ bias:", np.linalg.norm(v@A),(v@A).min(),(v@A).max(),(v@A).sum(),v@b)
        print("v @ each fc2 row:",F@v)
        print("fraction energy on dead:",np.linalg.norm(v[dead])/(np.linalg.norm(v)+1e-30))
