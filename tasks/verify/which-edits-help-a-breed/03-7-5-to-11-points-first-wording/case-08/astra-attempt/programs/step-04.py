# WHY: Analyze class-weight alignment, coefficient concentration, and relationships between edits using weights only.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[8,17,3,9,19,0,13,11,12,15]
ds=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[k]; ds.append(d/np.linalg.norm(d))
        print("row",k,"positive-target subset: count/sum/norm",np.sum(A[c]>0),
              np.sum(d[A[c]>0]),np.linalg.norm(d[A[c]>0]))
        print("d dot positive(target), centered(target), fc1sum, bias",
              d@np.maximum(A[c],0),d@(A[c]-A.mean(axis=0)),d@F.sum(axis=1),d@b)
        print("d coefficient abs quantiles",np.round(np.quantile(abs(d),[0,.1,.25,.5,.75,.9,.95,1]),6))
        ix=np.flatnonzero(A[c]>0)
        print("positive target weights and d",[(int(i),round(A[c,i],3),round(d[i],4)) for i in ix])
        if j>=7:
            ix=np.argsort(abs(d))[-10:][::-1]
            print("largest d",[(int(i),round(d[i],4),round(A[c,i],4)) for i in ix])
print("\nnormalized edit-row Gram\n",np.round(np.array(ds)@np.array(ds).T,2))
print("\nfc1 row sums",np.round(F.sum(axis=1),2))
print("\nfc2 feature means",np.round(A.mean(axis=0),3))
