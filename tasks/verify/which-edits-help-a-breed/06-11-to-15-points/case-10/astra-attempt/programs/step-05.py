# WHY: Compare each modified competing row with target-associated features and the target-row edit.
import numpy as np
F=W["fc2_w"]
targets=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    ks=[int(k) for k in np.flatnonzero(np.linalg.norm(D,axis=1)) if k!=c]
    if not ks: continue
    print("\nEDIT",j,"target",c)
    inds=np.argsort(F[c])[::-1][:20]
    for k in ks:
        print("competitor",k)
        print("index, target weight, target delta, competitor delta, margin delta")
        for i in inds:
            print(i,*np.round([F[c,i],D[c,i],D[k,i],D[c,i]-D[k,i]],6))
        print("target-weight positive part scores: target, competitor, margin")
        for t in [0,.04,.06,.08,.10]:
            p=np.maximum(F[c]-t,0)
            print(t,*(np.round([D[c]@p,D[k]@p,(D[c]-D[k])@p],6)))
        idx=np.argsort(F[c])[-5:]
        print("top5 target margin sum",np.sum((D[c]-D[k])[idx]))
