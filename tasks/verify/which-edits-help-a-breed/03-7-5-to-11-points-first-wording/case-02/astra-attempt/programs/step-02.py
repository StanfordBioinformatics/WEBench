# WHY: Compare edit directions with head weights and identify provably inactive ReLU units from weight signs.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
cs=[3,8,14,10,12,6,11,5,9,2]
dead=(np.max(A,axis=1)<=0)&(a<=0)
print("fc1 bias range",a.min(),a.max())
print("fc1 row norm min/max",np.linalg.norm(A,axis=1).min(),np.linalg.norm(A,axis=1).max())
print("fc1 positive coordinate counts",np.sum(A>0,axis=1))
print("certified dead",np.where(dead)[0])
print("fc2 column norms",np.round(np.linalg.norm(F,axis=0),4))
D=np.stack([np.asarray(W[f"edit{j}_dw"])[c] for j,c in enumerate(cs)])
print("normalized edit Gram\n",np.round(D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)),3))
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.where(np.linalg.norm(E,axis=1)>0)[0]:
        d=E[r]
        align=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        coeff=np.linalg.lstsq(F.T,d,rcond=None)[0]
        res=d-coeff@F
        print("row",r,"align F",np.round(align,3))
        print("LS coeff",np.round(coeff,3),"relative residual",np.linalg.norm(res)/np.linalg.norm(d))
        ix=np.argsort(np.abs(d))[-12:][::-1]
        print("large coords: i,d,Arow norm,Arow sum,a,Fcol norm")
        for k in ix:
            print(k,*(round(float(v),5) for v in [d[k],np.linalg.norm(A[k]),np.sum(A[k]),a[k],np.linalg.norm(F[:,k])]))
