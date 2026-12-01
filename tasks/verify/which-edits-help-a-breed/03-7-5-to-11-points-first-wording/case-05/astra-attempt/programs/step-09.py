# WHY: Isolate class-associated edit coordinates and test for structured alignment using weights only.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
rare=np.array([0,7,19,37,40,83,89,102,109])
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); rr=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"class",c,"positive target head count",np.sum(A[c]>0))
    mask=(A[c]>0)&(np.max(abs(D),axis=0)>.005)
    inds=np.flatnonzero(mask)
    print("associated entries [index, target head, Fsum, changed row values]")
    for k in inds:
        print(k,round(A[c,k],5),round(F[k].sum(),3),
              np.round(D[rr,k],7).tolist(),
              "ranks",int(np.sum(A[:,k]>A[c,k])))
    print("thresholded head alignments [row, thresholds 0,.025,.05,.075,.1,.125]")
    for r in rr:
        print(int(r),[round(D[r,A[c]>t]@A[c,A[c]>t],6)
                      for t in [0,.025,.05,.075,.1,.125]])
    print("top-class-rank weighted sums")
    ranks=np.sum(A>A[c],axis=0)
    for r in rr:
        print(int(r),[round(D[r,ranks<=t]@np.maximum(A[c,ranks<=t],0),6)
                      for t in [0,1,2,3,4,5]])
