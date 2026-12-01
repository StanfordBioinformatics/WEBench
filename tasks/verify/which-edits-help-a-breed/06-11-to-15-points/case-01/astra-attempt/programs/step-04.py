# WHY: Decompose edit coefficients by scale and compare changed rows using weight-only calculations.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c,"changed rows",rows)
    for k in np.flatnonzero(np.max(abs(D),axis=0)>.005):
        print(f"{k:3d}", " ".join(f"{D[r,k]:10.6f}" for r in rows),
              f"sumA={A[k].sum():7.3f} Ftarget={F[c,k]:7.4f} Fmean={F[:,k].mean():7.4f}")
    if len(rows)==2:
        d,e=D[rows]
        same=np.isclose(d,e,rtol=1e-8,atol=1e-10)
        opp=np.isclose(d,-e,rtol=1e-8,atol=1e-10)
        print("exact same",np.flatnonzero(same),"exact opposite",np.flatnonzero(opp))
