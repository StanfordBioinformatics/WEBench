# WHY: Check signs on strongly class-aligned weight coordinates, using no images or network outputs.
import numpy as np
targets=[3,9,19,8,13,14,17,12,15,1]
F=W["fc2_w"]
np.set_printoptions(precision=5, suppress=True, linewidth=160)
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    top=np.argsort(F[c])[::-1][:20]
    print("\nEDIT",j,"target",c)
    print("top coordinates:",top)
    print("source weights:",F[c,top])
    print("target edits: ",D[c,top])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    for r in rows:
        if r != c:
            print("competitor",r,"edits:",D[r,top])
    for n in [5,10,15,20]:
        k=top[:n]
        print("top",n,"weighted edit sum:",float(D[c,k]@F[c,k]),
              "sign counts:",int(np.sum(D[c,k]>0)),int(np.sum(D[c,k]<0)))
print("\nEDIT 9 largest 36 coordinates: coord, edit, source class weight")
d=W["edit9_dw"][1]
for k in np.argsort(np.abs(d))[::-1][:36]:
    print(k,round(float(d[k]),7),round(float(F[1,k]),7))
