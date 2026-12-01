# WHY: Test the stability of a weights-only sign inference across predefined class-feature selections.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=W["fc2_w"]; A=W["fc1_w"]
C=[8,17,3,15,19,14,18,1,16,2]
Fc=F-F.mean(axis=0)
for j,c in enumerate(C):
    D=W[f"edit{j}_dw"]
    rivals=[r for r in range(20) if r!=c and np.any(D[r]!=0)]
    print("\nEDIT",j,"TARGET",c)
    for n in [4,8,12,16,24,32]:
        ids=np.argsort(F[c])[-n:]
        u=np.zeros(128);u[ids]=np.maximum(F[c,ids],0)
        u/=np.linalg.norm(u)
        e=D@u
        print("top",n,"target",round(e[c],6),
              "rivals",[(r,round(e[r],6)) for r in rivals],
              "large target +/- counts",int(np.sum(D[c,ids]>.005)),int(np.sum(D[c,ids]<-.005)))
    print("weighted positive-head projections (target minus changed rival if present):")
    for threshold in [-3.,-2.,-1.,0.]:
        mask=A.sum(axis=1)>threshold
        u=np.maximum(F[c],0)*mask
        u/=np.linalg.norm(u)
        e=D@u
        print("fc1 row sum >",threshold,"target",round(e[c],6),
              "margins",[(r,round(e[c]-e[r],6)) for r in rivals])
    ids=np.argsort(F[c])[-16:][::-1]
    print("top16 indices:",ids)
    print("top16 weights:",F[c,ids])
    print("top16 target deltas:",D[c,ids])
    for r in rivals: print("top16 rival",r,"deltas:",D[r,ids])
