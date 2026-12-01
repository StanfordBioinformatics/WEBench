# WHY: Isolate structured edit coefficients and compare them with source weights, without evaluating activations.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    for r in rows:
        d=D[r]; k=np.flatnonzero(np.abs(d)>.004)
        print("row",r,": k, delta, source target coefficient, fc1 row mean")
        print(np.array2string(np.column_stack((k,d[k],F[c,k],A[k].mean(axis=1))),precision=5,suppress_small=True,max_line_width=130))
    if len(rows)==2:
        r=next(r for r in rows if r!=c)
        k=np.flatnonzero((np.abs(D[c]+D[r])<1e-12)&(np.abs(D[c])>.004))
        print("exactly opposite nontrivial coefficients:",[(int(i),round(float(D[c,i]),6)) for i in k])
print("\nconv6 bias summary",np.percentile(W["conv6_b"],[0,10,25,50,75,90,100]))
print("conv6 output row norm summary",np.percentile(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),[0,10,25,50,75,90,100]))
