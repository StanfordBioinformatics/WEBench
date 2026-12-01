# WHY: Compare sparse edit components with existing class weights and preceding-layer weight summaries.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"]); ab=np.asarray(W["fc1_b"])
classes=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    ix=np.flatnonzero(np.abs(d)>.0039)
    pair=np.zeros(128,bool)
    if len(rows)==2:
        r=next(r for r in rows if r!=c)
        pair=(np.abs(d+D[r])<1e-12)&(np.abs(d)>1e-5)
    print("\nEDIT",j,"class",c)
    print("feature; delta; class weight; class-centered weight; fc1 row sum; paired")
    for k in ix:
        print(k,*np.round([d[k],F[c,k],F[c,k]-F[:,k].mean(),A[k].sum()],5),int(pair[k]))
    for desc,mask in [
        ("all",np.ones(128,bool)),("fc1 sum > 0",A.sum(axis=1)>0),
        ("fc1 sum > .5",A.sum(axis=1)>.5),("non-tiny",np.abs(d)>.0039),
        ("paired",pair)]:
        print(desc,"dot class+, class-centered+:",
              np.round([d[mask]@np.maximum(F[c,mask],0),
                        d[mask]@np.maximum(F[c,mask]-F[:,mask].mean(axis=0),0)],6))
