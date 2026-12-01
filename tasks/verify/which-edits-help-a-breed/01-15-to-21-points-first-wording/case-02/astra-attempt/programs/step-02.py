# WHY: Analyze weight-space alignments and structural head-feature properties, without network evaluation.
import numpy as np
F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
T = [3,8,14,10,12,6,11,5,9,2]
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc1 bias", b)
print("fc1 row means", A.mean(axis=1))
print("fc1 positive counts", (A>0).sum(axis=1))
print("fc1 row norms", np.linalg.norm(A,axis=1))
print("dead units", np.where((A.max(axis=1)<=0)&(b<=0))[0])
Fc = F - F.mean(axis=0)
for j,c in enumerate(T):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]
        q=np.linalg.lstsq(F.T,d,rcond=None)[0]
        print("row",r,"cos F",np.round(F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),3))
        print("F coefficients",q,"rel residual",np.linalg.norm(q@F-d)/np.linalg.norm(d))
        print("dots with b, row means, row norms", d@b, d@A.mean(axis=1),d@np.linalg.norm(A,axis=1))
        ids=np.argsort(np.abs(d))[-12:][::-1]
        print("top indices",ids,"values",d[ids])
        print("top fc1 bias",b[ids],"fc1 means",A.mean(axis=1)[ids],"F target",F[c,ids])
