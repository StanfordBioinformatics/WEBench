# WHY: Compare edit directions with multiple weight-derived class directions and test background structure.
import numpy as np
F,A=W["fc2_w"],W["fc1_w"]
cs=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    E=W[f"edit{j}_dw"]
    print("\nEDIT",j,"CLASS",c)
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)>0):
        v=E[r]
        sm=np.abs(v)<.004
        print("row",r,"small sign agreement own/target",
              np.mean(np.sign(v[sm])==np.sign(F[r,sm])),
              np.mean(np.sign(v[sm])==np.sign(F[c,sm])))
        print("cos small own sign",np.dot(v[sm],np.sign(F[r,sm]))/np.linalg.norm(v[sm])/np.sqrt(sm.sum()))
        print("weighted class moments:")
        for xname,x in [("raw",F[c]),("center",F[c]-F.mean(axis=0)),
                        ("rank",np.argsort(np.argsort(F[c])).astype(float)/127)]:
            print(xname, np.round([v@np.maximum(x-t,0) for t in [0,.025,.05,.075,.1]],5))
        print("dot excluding lowest fc1 sums",
              np.round([v[A.sum(axis=1)>t]@F[c,A.sum(axis=1)>t] for t in [-3,-2,-1.5,-1,-.5,0]],5))
    v=E[c]
    inds=np.argsort(F[c])[-16:][::-1]
    print("top class features: (k, F[c,k], D[c,k], fc1sum)")
    print([(int(k),round(F[c,k],4),round(v[k],4),round(A[k].sum(),3)) for k in inds])
print("\nfc2 column 62",F[:,62])
