# WHY: Analyze edit alignment, head structure, and globally inactive hidden units from weights only.
import numpy as np
F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
C = F-F.mean(axis=0)
breeds = [17,13,2,7,18,4,0,12,14,8]
dead = np.all(A<=0,axis=1)&(a<=0)
print("fc1 bias",np.round(a,4))
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),4))
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False),4))
print("fc1 positive counts per row",np.sum(A>0,axis=1))
print("provably dead coordinates",np.flatnonzero(dead))
print("head per-coordinate norms",np.round(np.linalg.norm(C,axis=0),4))
for j,c in enumerate(breeds):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        cos=C@d/(np.linalg.norm(C,axis=1)*np.linalg.norm(d))
        proj=np.linalg.lstsq(F.T,d,rcond=None)
        residual=d-F.T@proj[0]
        print("row",r,"cos to centered rows",np.round(cos,3))
        print("positive-target alignment",d@np.maximum(C[c],0),
              "positive-other alignment",d@np.maximum(C[r],0),
              "fraction norm in head rowspace",1-(residual@residual)/(d@d))
        print("head coefficients",np.round(proj[0],3))
        ii=np.argsort(np.abs(d))[-12:][::-1]
        print("largest coordinates",[(int(k),round(float(d[k]),4),round(float(np.linalg.norm(A[k])),4),round(float(a[k]),4)) for k in ii])
