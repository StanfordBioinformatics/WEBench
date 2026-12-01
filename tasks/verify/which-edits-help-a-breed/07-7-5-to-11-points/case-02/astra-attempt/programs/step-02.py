# WHY: Analyze only weight tensors, head geometry, and sufficient conditions for inactive ReLU units.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
classes=[3,8,14,10,12,6,11,5,9,2]
print("fc1 bias range:", b.min(), b.max())
print("fc1 row norms:", np.round(np.linalg.norm(A,axis=1),3))
dead=(A.max(axis=1)<=0)&(b<=0)
print("Provably inactive for g>=0:",np.where(dead)[0])
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False)[::8],4))
print("fc2 column norms:",np.round(np.linalg.norm(F,axis=0),3))
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]
        co=np.linalg.lstsq(F.T,d,rcond=None)[0]
        res=d-co@F
        ix=np.argsort(np.abs(d))[-10:][::-1]
        dots=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        print(" row",r,"top entries",list(zip(ix.tolist(),np.round(d[ix],4).tolist())))
        print(" head cosine:",np.round(dots,3))
        print(" head-span relative residual:",np.linalg.norm(res)/np.linalg.norm(d))
        print(" head coefficients:",np.round(co,4))
        print(" d dot bias+, row-norm, col-norm:",
              np.round([d@np.maximum(b,0),d@np.linalg.norm(A,axis=1),d@np.linalg.norm(F,axis=0)],5))
        print(" top feature fc1 biases:",np.round(b[ix],3))
        print(" top feature fc1 pos counts:",np.sum(A[ix]>0,axis=1))
