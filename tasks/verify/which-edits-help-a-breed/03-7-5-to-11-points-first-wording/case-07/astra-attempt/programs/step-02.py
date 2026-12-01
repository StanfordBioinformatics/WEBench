# WHY: Analyze head weights, provably inactive units, and edit alignments using weights only.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
dead=(A.max(axis=1)<=0)&(b<=0)
always=(A.min(axis=1)>=0)&(b>=0)
print("fc1 range", A.min(), A.max(),"bias range",b.min(),b.max())
print("Provably dead:",np.flatnonzero(dead),"always active:",np.flatnonzero(always))
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),4))
print("Unit summaries: id, fc1 bias, fc1 sum, positive fraction, fc2 norm")
for k in range(128):
    print(k,*np.round([b[k],A[k].sum(),np.mean(A[k]>0),np.linalg.norm(F[:,k])],5))
targets=[3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; ix=np.argsort(np.abs(d))[-12:][::-1]
        print("row",r,"top coordinates",[(int(k),round(d[k],4)) for k in ix])
        print("dead norm",np.linalg.norm(d[dead]),"live norm",np.linalg.norm(d[~dead]))
        print("cosines fc2:",np.round(F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),4))
        print("dot b1",d@b,"dot relu(b1)",d@np.maximum(b,0),
              "dot fc1 row sums", d@A.sum(axis=1))
