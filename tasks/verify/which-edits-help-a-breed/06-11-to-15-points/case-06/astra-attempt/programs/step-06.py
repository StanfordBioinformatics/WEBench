# WHY: Validate the inferred support structure using only weight ranks and matrix statistics.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
classes=[14,15,19,10,4,6,3,12,1,17]
lengths=[6,5,6,8,11,7,9,9,12,7]
for j,(c,n) in enumerate(zip(classes,lengths)):
    D=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(F[c])[::-1]
    core=order[:n]
    rank=np.empty(128,int); rank[order]=np.arange(1,129)
    print("\nEDIT",j,"core size",n,"sign",int(np.sign(D[c,core[0]])),
          "core delta range",np.round([D[c,core].min(),D[c,core].max()],6))
    print("core signs coherent:",np.all(np.sign(D[c,core])==np.sign(D[c,core[0]])))
    mask=np.ones(128,bool); mask[core]=False
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        tail=mask & (abs(d)>.01)
        print("row",r,"substantial noncore coordinates:",
              [(int(k),int(rank[k]),round(float(A[k].sum()),2),round(float(d[k]),4))
               for k in np.flatnonzero(tail)])
        low=(F[c]<0)|(A.sum(axis=1)<-1.5)
        energy=np.sum(d[mask]**2)
        print("noncore energy fraction on negative target weights or strongly negative fc1 row sums:",
              np.sum(d[mask&low]**2)/energy)
        print("alignment with squared/cubed positive target weights:",
              float(d@np.maximum(F[c],0)**2),float(d@np.maximum(F[c],0)**3))
