# WHY: Analyze edit directions, classifier alignment, and head sign constraints using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[16,19,14,17,15,12,0,2,11,13]
print("fc1 bias",b)
print("fc1 row norm",np.linalg.norm(A,axis=1))
print("fc1 row positive count",np.sum(A>0,axis=1))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 column norms",np.linalg.norm(F,axis=0))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        co=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        coef=np.linalg.lstsq(F.T,d,rcond=None)[0]
        res=d-coef@F
        ix=np.argsort(np.abs(d))[-12:][::-1]
        print("row",r,"sum",d.sum(),"b dot",d@b,"cosines",co)
        print("projection residual fraction",np.linalg.norm(res)/np.linalg.norm(d),"coefs",coef)
        print("largest indices",ix,"values",d[ix])
        print("fc2 target weights there",F[c,ix])
        print("d @ A: min max norm sum", (d@A).min(),(d@A).max(),np.linalg.norm(d@A),(d@A).sum())
