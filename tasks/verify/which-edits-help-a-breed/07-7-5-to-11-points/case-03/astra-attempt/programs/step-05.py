# WHY: Test algebraic relationships between each edit and its target's supporting output weights.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
for j,c in enumerate([17,13,2,7,18,4,0,12,14,8]):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    inds=np.flatnonzero(F[c]>0)
    ix=inds[np.argsort(-np.abs(d[inds]))]
    other=np.flatnonzero((np.linalg.norm(D,axis=1)>0)&(np.arange(20)!=c))
    print("\nedit",j,"positive-support norm",np.linalg.norm(d[inds]),"positive-support sums",d[inds].sum())
    print("index, target fc2, target edit, competitor edit, fc1 sum")
    for k in ix[:20]:
        v=D[other[0],k] if len(other) else 0
        print(k,*np.round([F[c,k],d[k],v,A[k].sum()],7))
    if len(other):
        v=D[other[0]]
        print("positive-support row-sum norm",np.linalg.norm((d+v)[inds]),
              "positive-support difference norm",np.linalg.norm((d-v)[inds]))
    print("target supporting coefficients dot with ones and fc2:",
          d[inds].sum(),d[inds]@F[c,inds])
    for p in (0,1,2,4):
        w=np.exp(p*F[c]/np.std(F[c]))
        print("exponential fc2 weight dot, p",p,":",float(d@w/w.sum()))
