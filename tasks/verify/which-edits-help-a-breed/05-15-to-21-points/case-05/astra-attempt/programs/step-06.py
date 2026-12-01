# WHY: Test a weight-only inference across fixed thresholds for target-associated features; no network behavior is used.
import numpy as np
F=np.asarray(W["fc2_w"])
Fc=F-F.mean(axis=0)
A=np.asarray(W["fc1_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
thresholds=[.05,.075,.09,.10,.125,.15]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Scores are sums of delta * positive centered output weight on the indicated feature subset.")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    other=[r for r in rows if r!=c]
    v=D[c]
    margin=v-(D[other[0]] if other else 0)
    print("\nEDIT",j,"TARGET",c,"competitor",other)
    for t in thresholds:
        mask=Fc[c]>=t
        sig=mask&(abs(v)>.005)
        print(f"threshold {t:.3f}: n={mask.sum():2}, significant +/−={(v[sig]>0).sum()}/{(v[sig]<0).sum()}, "
              f"target score={v[mask]@Fc[c,mask]: .6f}, paired margin score={margin[mask]@Fc[c,mask]: .6f}")
    mask=(Fc[c]>=.09)&(abs(v)>.005)
    print("strong significant features (coordinate, centered source weight, target edit):",
          [(int(k),round(Fc[c,k],5),round(v[k],5)) for k in np.flatnonzero(mask)])
