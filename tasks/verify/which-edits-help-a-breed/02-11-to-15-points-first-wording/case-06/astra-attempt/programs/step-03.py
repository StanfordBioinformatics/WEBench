# WHY: Analyze weight-only head geometry and ReLU constraints; no inputs or activations are evaluated.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
print("fc1 singular values", np.round(np.linalg.svd(A,compute_uv=False),5))
print("fc1 bias range",b.min(),b.max())
dead=np.all(A<=0,axis=1)&(b<=0)
always=np.all(A>=0,axis=1)&(b>=0)
print("provably dead with g>=0", np.where(dead)[0], "always active",np.where(always)[0])
print("fc1 row positive counts",np.sum(A>0,axis=1))
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),3))
print("fc1 biases",np.round(b,3))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]
        inds=np.argsort(abs(d))[-10:][::-1]
        print("edit,row",j,r,"top weights",list(zip(inds.tolist(),np.round(d[inds],4).tolist())))
        print("fc2 row dot",np.round(F@d,4))
        print("d.fc1 norm",np.linalg.norm(d@A),"bias dot", d@b,
              "effective dead removed norm",np.linalg.norm(d[~dead]))
