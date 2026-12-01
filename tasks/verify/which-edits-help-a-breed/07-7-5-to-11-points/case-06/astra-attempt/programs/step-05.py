# WHY: Test algebraic cancellation between edited rows and compare coefficient scales with original head geometry.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
common=np.array([18,20,25,36,41,50,56,61,106,115,116,122])
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    rr=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c)
    if len(rr)==2:
        r=int(rr[rr!=c][0])
        ii=np.flatnonzero((abs(d+D[r])<1e-10)&(abs(d)>.006))
        print("exact opposing indices",ii,"target coefficients",np.round(d[ii],5))
    top=np.argsort(abs(d))[-16:][::-1]
    print("large terms: index, delta, original target weight, target-relative weight, fc1 sum")
    print(np.round(np.column_stack([top,d[top],A[c,top],A[c,top]-A.mean(0)[top],F.sum(1)[top]]),4))
    scale=np.median(abs(d[(abs(d)>.006)&(abs(d)<.2)])) if np.any((abs(d)>.006)&(abs(d)<.2)) else .05
    for threshold in [.01,.025,.05,.1,.2,.5]:
        kept=(abs(d)<=threshold)
        print("cut",threshold,"retained mass",round(d[kept].sum(),5),
              "fc1sum alignment",round(d[kept]@F.sum(1)[kept],5),
              "class alignment",round(d[kept]@(A[c]-A.mean(0))[kept],5))
