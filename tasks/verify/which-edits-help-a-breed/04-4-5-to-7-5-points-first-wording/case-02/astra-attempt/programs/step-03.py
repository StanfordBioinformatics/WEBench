# WHY: Analyze weight geometry and structural ReLU constraints without evaluating the network on inputs.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
print("fc2 row norms",np.round(np.linalg.norm(F,axis=1),4))
print("fc1 row sums",np.round(A.sum(axis=1),3))
print("fc1 positive counts",np.sum(A>0,axis=1))
dead=np.all(A<=0,axis=1)&(b<=0)
print("structurally dead indices",np.flatnonzero(dead))
print("fc2 singular values",np.linalg.svd(F,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
targets=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"class",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        corr=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        coef=np.linalg.lstsq(F.T,d,rcond=None)[0]
        resid=d-coef@F
        ix=np.argsort(abs(d))[-10:][::-1]
        print("row",r,"cosines",np.round(corr,3))
        print("row-space residual fraction",np.linalg.norm(resid)/np.linalg.norm(d),
              "coefficients",np.round(coef,3))
        print("largest coordinates (index, edit, target weight, fc1 row sum, fc1 positives)")
        print([(int(i),round(d[i],4),round(F[c,i],4),round(A[i].sum(),4),int(np.sum(A[i]>0))) for i in ix])
        print("alignment fc1 bias",d@b,"fc1 row norms",d@np.linalg.norm(A,axis=1),
              "fc1 row sums",d@A.sum(axis=1))
