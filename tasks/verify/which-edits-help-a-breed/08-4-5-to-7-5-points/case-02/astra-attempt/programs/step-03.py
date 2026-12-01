# WHY: Examine edit coefficient distributions and weight-only alignments, including trimmed coefficients that may reveal a dense component.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
classes=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        print("row",r,"values:")
        print(np.array2string(d,precision=5,max_line_width=160))
        print("abs quantiles",np.quantile(np.abs(d),[0,.25,.5,.65,.75,.8,.9,1]))
        print("trim count : sum, sign balance, norm, dot positive target weights, dot contrast weights")
        contrast=F[c]-F.mean(axis=0)
        for n in [0,8,16,20,24,32,48,64]:
            keep=np.ones(128,dtype=bool); keep[np.argsort(-np.abs(d))[:n]]=False
            q=d*keep
            print(n, np.round([q.sum(),np.sum(q>0)-np.sum(q<0),np.linalg.norm(q),q@np.maximum(contrast,0),q@contrast],6))
