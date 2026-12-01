# WHY: Separate coefficient scales and compare their supports to trained weight structure, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        print("row",r)
        for lo,hi in [(0,.004),(.004,.1),(.1,1),(1,100)]:
            ids=np.where((np.abs(d)>=lo)&(np.abs(d)<hi))[0]
            print("band",lo,hi,"n",len(ids),"sum",d[ids].sum(),
                  "dot F[target]",d[ids]@F[c,ids],"dot F[row]",d[ids]@F[r,ids])
        ids=np.where(np.abs(d)>=.004)[0]
        print("index, edit, fc2[target], fc2[row], fc1 sum")
        for k in ids:
            print(k,round(d[k],6),round(F[c,k],5),round(F[r,k],5),round(A[k].sum(),4))
