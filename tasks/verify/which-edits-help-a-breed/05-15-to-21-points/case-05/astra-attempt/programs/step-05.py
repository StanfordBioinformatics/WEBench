# WHY: Compare edit coefficients with class-specific output weights and identify exact opposing components in paired-row edits.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
Fc=F-F.mean(axis=0)
targets=[16,19,14,17,15,12,0,2,11,13]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); v=D[c]
    print("\nEDIT",j,"TARGET",c)
    print("coordinate: delta, target fc2 centered, top fc2 class, fc1 row sum")
    for k in np.argsort(abs(v))[-18:][::-1]:
        print(f"{k:3}: {v[k]:8.4f} {Fc[c,k]:8.4f} {np.argmax(F[:,k]):2} {A[k].sum():7.3f}")
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(rows)==2:
        r=next(r for r in rows if r!=c)
        anti=(abs(D[c]+D[r])<1e-12)&(abs(D[c])>.005)
        print("exact opposing support:",np.flatnonzero(anti))
        print("target coefficients there:",v[anti])
        print("centered fc2 there:",Fc[c,anti])
    for power in [0,1,2,4]:
        # Pure weight-derived feature-importance score; no inputs or activations.
        scale=np.maximum(np.linalg.norm(A,axis=1)**2-.58**2,0)**power
        print("norm-power",power,
              "centered alignment",np.sum(v*Fc[c]*scale),
              "positive-weight alignment",np.sum(v*np.maximum(Fc[c],0)*scale),
              "mass",np.sum(v*scale))
