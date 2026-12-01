# WHY: Inspect coefficient distributions and weight-only alignments to distinguish sparse perturbations from dense components.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=200)
A=W["fc2_w"]; B=W["fc1_w"]; b=W["fc1_b"]
cs=[14,11,2,13,1,3,17,16,12,19]
print("fc1 row sums",B.sum(axis=1))
print("head column means",A.mean(axis=0))
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("row",r,"abs quantiles",np.quantile(abs(d),[0,.1,.25,.5,.7,.8,.9,.95,1]))
        print("all coefficients",d)
        for n in [0,8,16,24,32,48,64]:
            mask=np.ones(128,dtype=bool)
            if n: mask[np.argsort(abs(d))[-n:]]=False
            v=d[mask]; w=A[c,mask]
            corr=np.dot(v,w)/(np.linalg.norm(v)*np.linalg.norm(w))
            best=np.argmax(abs(A[:,mask]@v/(np.linalg.norm(A[:,mask],axis=1)*np.linalg.norm(v))))
            print("trim",n,"norm",np.linalg.norm(v),"target cos",corr,"best head",best)
        print("dot with fc1 bias,row sum,positive row sum",
              d@b,d@B.sum(axis=1),d@np.maximum(B.sum(axis=1),0))
