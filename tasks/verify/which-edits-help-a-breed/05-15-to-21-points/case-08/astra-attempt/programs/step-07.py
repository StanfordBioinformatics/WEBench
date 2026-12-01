# WHY: Measure the coherent target-feature component using output-weight rankings, independent of network behavior.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    high=np.where(F[c]>.08)[0]
    core=high[abs(d[high])>.01]
    other=np.setdiff1d(np.where(abs(d)>.01)[0],core)
    print("\nedit",j,"target",c,"core",core.tolist())
    print("core signs",np.sign(d[core]).astype(int).tolist())
    print("core norm/sum",np.linalg.norm(d[core]),d[core].sum(),
          "other norm/sum",np.linalg.norm(d[other]),d[other].sum())
    print("top 20 target weights [coordinate, weight, delta]:")
    top=np.argsort(F[c])[-20:][::-1]
    print(" ".join(f"({i},{F[c,i]:.4f},{d[i]:+.4f})" for i in top))
    rivals=np.setdiff1d(np.where(np.linalg.norm(D,axis=1)>0)[0],[c])
    for r in rivals:
        equal=np.isclose(D[r],-d,rtol=1e-12,atol=1e-12) & (abs(d)>.01)
        print("rival",r,"exactly opposite coordinates",np.where(equal)[0].tolist())
