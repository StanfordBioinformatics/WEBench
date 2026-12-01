# WHY: Certify always-active head units from coefficient signs and inspect the resulting affine maps.
import numpy as np
for name in ["A","B"]:
    U=W[name+"_fc1_w"]; b=W[name+"_fc1_b"]; V=W[name+"_fc2_w"]
    active=np.all(U>=0,axis=1)&(b>=0)
    other=~active
    print(name,"certified active",active.sum(),"remaining",other.sum())
    print("remaining indices",np.where(other)[0])
    print("bias range of nonnegative-weight rows",b[np.all(U>=0,axis=1)].min(),b[np.all(U>=0,axis=1)].max())
    print("nonnegative rows with negative bias",np.where(np.all(U>=0,axis=1)&(b<0))[0])
    print("remaining bias",b[other])
    L=V[:,active]@U[active]
    c=V[:,active]@b[active]+W[name+"_fc2_b"]
    print("affine coefficient range",L.min(),L.max(),"bias",c)
    print("centered affine rank",np.linalg.matrix_rank(L-L.mean(axis=0)))
    print("full affine Frobenius norm",np.linalg.norm(L))
