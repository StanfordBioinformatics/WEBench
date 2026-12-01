# WHY: Compare edits to weight-derived directions and decompose them against the output-weight row space.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
D=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 row sums:", A.sum(axis=1))
print("fc2 column norms:", np.linalg.norm(F,axis=0))
print("edit cosine matrix:\n", D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
for j,c in enumerate(cs):
    d=D[j]
    print("\nedit",j)
    for name,v in [("F target",F[c]),("centered target",F[c]-F.mean(axis=0)),
                   ("positive target",np.maximum(F[c],0)),
                   ("F1 row sums",A.sum(axis=1)),
                   ("F1 positive sums",np.maximum(A,0).sum(axis=1)),
                   ("F column mean",F.mean(axis=0))]:
        print(name,"dot",float(d@v),"cos",float(d@v/(np.linalg.norm(d)*np.linalg.norm(v))))
    alpha=np.linalg.lstsq(F.T,d,rcond=None)[0]
    print("F rowspace relative residual",np.linalg.norm(d-F.T@alpha)/np.linalg.norm(d))
    print("F rowspace coefficients",alpha)
    print("d values",d)
