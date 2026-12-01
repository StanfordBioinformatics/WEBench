# WHY: Identify weight-only structure in small edit coefficients, including possible shared directions.
import numpy as np
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
rows=[]; labels=[]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        d=D[r]; rows.append(d); labels.append((j,r))
        mask=abs(d)<.01
        X=np.stack([np.ones(128),A[c],A[c]-A.mean(axis=0),
                    B.sum(axis=1),W["fc1_b"],np.linalg.norm(A,axis=0)],axis=1)
        coef=np.linalg.lstsq(X[mask],d[mask],rcond=None)[0]
        print("edit,row",j,r,"small n",mask.sum(),"small sum",d[mask].sum(),
              "small fit R2",1-np.sum((X[mask]@coef-d[mask])**2)/np.sum((d[mask]-d[mask].mean())**2))
        print("coef",coef)
        print("positive target indices",np.where(A[c]>0)[0])
        print("d on positive target",d[A[c]>0])
        print("first32 d",d[:32])
rows=np.array(rows)
print("labels",labels)
print("small-coefficient cosine on shared |d|<.008 coordinates:")
out=np.zeros((len(rows),len(rows)))
for k in range(len(rows)):
    for l in range(len(rows)):
        m=(abs(rows[k])<.008)&(abs(rows[l])<.008)
        out[k,l]=np.dot(rows[k,m],rows[l,m])/(np.linalg.norm(rows[k,m])*np.linalg.norm(rows[l,m]))
print(np.round(out,3))
