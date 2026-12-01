# WHY: Inspect all substantial edit coefficients alongside target output weights to distinguish structured components from large sparse perturbations.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[k]; ix=np.where(abs(d)>.01)[0]; ix=ix[np.argsort(abs(d[ix]))]
        print("ROW",k,"tuples=(coordinate, delta, target-weight)")
        print(" ".join(f"({i},{d[i]:+.5f},{F[c,i]:+.4f})" for i in ix))
