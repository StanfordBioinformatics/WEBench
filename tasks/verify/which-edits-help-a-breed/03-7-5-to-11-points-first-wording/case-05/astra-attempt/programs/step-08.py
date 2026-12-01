# WHY: Compare edits with several fixed weight-only class-association metrics.
import numpy as np
from scipy.special import softmax
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
Ac=A-A.mean(axis=0)
targets=[16,19,14,17,15,12,0,2,11,13]
col=np.linalg.norm(Ac,axis=0)
frow=np.linalg.norm(F,axis=1)
rare=np.array([0,7,19,37,40,83,89,102,109])
keep=np.ones(128);keep[rare]=0
metrics={
 "head_colnorm":col,
 "head_colnorm2":col**2,
 "head_learned_energy":np.maximum(col**2-.05,0),
 "fc1_learned_energy":np.maximum(frow**2-1/3,0),
 "positive_fc1_sum":np.maximum(F.sum(axis=1),0),
}
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        print("row",r,"baseline strength dots",[(k,round(d@v,5)) for k,v in metrics.items()])
        print("class positive-head weighted dots",
              [round(d@(np.maximum(Ac[c],0)*v),5) for v in [np.ones(128),col,col**2,keep,frow**2]])
        print("softmax-class direction dots",
              [round(d@(softmax(Ac/temp,axis=0)[c]*col),5) for temp in [.025,.05,.1,.2]])
    inds=np.argsort(abs(D[c]))[-14:][::-1]
    print("largest target terms: idx, edit, target-head, head-rank, Fsum")
    for k in inds:
        rank=int(np.sum(A[:,k]>A[c,k]))
        print(k,round(D[c,k],4),round(A[c,k],4),rank,round(F[k].sum(),3))
