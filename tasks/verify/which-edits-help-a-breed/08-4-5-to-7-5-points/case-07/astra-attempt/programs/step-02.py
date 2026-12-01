# WHY: Analyze edit geometry and weight-matrix compositions only, without evaluating activations.
import numpy as np
F, A, b = W["fc2_w"], W["fc1_w"], W["fc1_b"]
targets = [3,9,19,8,13,14,17,12,15,1]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc1 singular values:", np.linalg.svd(A, compute_uv=False))
print("fc1 bias:", b)
print("fc1 row norms:", np.linalg.norm(A, axis=1))
print("fc2 col norms:", np.linalg.norm(F, axis=0))
print("fc1 all-nonpositive rows:", np.where(np.max(A,axis=1)<=0)[0])
print("fc1 all-nonnegative rows:", np.where(np.min(A,axis=1)>=0)[0])
for j,c in enumerate(targets):
    D = W[f"edit{j}_dw"]
    active=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    print("\nEDIT",j,"target",c)
    for r in active:
        d=D[r]
        coeff=np.linalg.lstsq(F.T,d,rcond=None)[0]
        res=d-coeff@F
        dots=(F@d)/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        idx=np.argsort(np.abs(d))[-12:][::-1]
        print("row",r,"cosines with fc2:",dots)
        print("fc2 span residual fraction",np.linalg.norm(res)/np.linalg.norm(d),"coefficients:",coeff)
        print("D@fc1 norm, D@b:",np.linalg.norm(d@A),d@b)
        print("largest coordinates:",list(zip(idx.tolist(),d[idx].tolist())))
