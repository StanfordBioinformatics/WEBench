# WHY: Measure edit alignment on target-supporting classifier coordinates, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    d=D[c]
    print("\nEDIT",j,"TARGET",c)
    for threshold in [0,.02,.04,.06,.08]:
        m=F[c]>threshold
        print("Ftarget >",threshold,"n",m.sum(),
              "sum delta",round(d[m].sum(),6),
              "positive-weight dot",round(d[m]@F[c,m],6),
              "delta min/max",np.round([d[m].min(),d[m].max()],5) if m.any() else [])
    ix=np.argsort(F[c])[-30:][::-1]
    print("strongest target coordinates:",ix)
    print("Ftarget:",np.round(F[c,ix],4))
    print("delta:",np.round(d[ix],5))
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    for r in changed[changed!=c]:
        v=D[r]
        print("CHANGED COMPETITOR",r)
        print("delta at strongest target coordinates:",np.round(v[ix],5))
        print("rival dot relu(target):",v@np.maximum(F[c],0),
              "target-rival dot relu(target):",(d-v)@np.maximum(F[c],0))
        top=np.argsort(np.abs(v))[-18:][::-1]
        print("competitor top coordinates:",top)
        print("delta:",np.round(v[top],5))
        print("Ftarget:",np.round(F[c,top],4))
        print("Fcompetitor:",np.round(F[r,top],4))
