# WHY: Analyze edit directions against head weights and algebraically detectable inactive units.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); q=np.asarray(W["fc1_b"])
targets=[14,11,2,13,1,3,17,16,12,19]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc1 bias",q)
print("fc1 row norms",np.linalg.norm(F,axis=1))
print("fc1 row positive counts",(F>0).sum(axis=1))
print("fc1 singular values",np.linalg.svd(F,compute_uv=False))
print("fc2 column norms",np.linalg.norm(A,axis=0))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[k]; n=np.linalg.norm(d)
        top=np.argsort(abs(d))[-12:][::-1]
        cos=(A@d)/(np.linalg.norm(A,axis=1)*n)
        coef=np.linalg.lstsq(A.T,d,rcond=None)[0]
        print("\nedit",j,"target",c,"row",k)
        print("top",list(zip(top,np.round(d[top],4))))
        print("cos fc2 rows",cos)
        print("fc2 span residual",np.linalg.norm(d-A.T@coef)/n,"coefficients",coef)
        print("d dot fc1_b",d@q,"dF norm",np.linalg.norm(d@F),"dF mean",(d@F).mean())
