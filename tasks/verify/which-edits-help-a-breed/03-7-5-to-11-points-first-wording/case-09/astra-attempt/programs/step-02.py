# WHY: Examine weight-only head geometry, including inactive-unit certificates and edit alignments.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"])
classes=[15,19,2,17,16,0,3,14,6,10]
print("fc1 singular values", np.linalg.svd(A,compute_uv=False))
print("fc1 bias", b)
print("fc1 globally inactive",np.where((A.max(axis=1)<=0)&(b<=0))[0])
print("fc1 globally active",np.where((A.min(axis=1)>=0)&(b>=0))[0])
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[r]
        ix=np.argsort(abs(d))[-12:][::-1]
        print("row",r, "index/delta/fc1bias/fc1sum/fc1norm/fc2colnorm")
        print(np.column_stack((ix,d[ix],b[ix],A.sum(axis=1)[ix],np.linalg.norm(A,axis=1)[ix],np.linalg.norm(F,axis=0)[ix])))
        print("dot b",d@b,"dot relu b",d@np.maximum(b,0),"norm dA",np.linalg.norm(d@A))
        print("dA sum,min,max",(d@A).sum(),(d@A).min(),(d@A).max())
        print("dF",np.round(d@F.T,4))
print("conv6 biases",W["conv6_b"])
