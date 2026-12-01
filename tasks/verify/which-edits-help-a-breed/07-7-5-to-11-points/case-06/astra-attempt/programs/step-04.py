# WHY: Identify coefficient-scale structure and shared supports directly from edit tensors.
import numpy as np
F=np.asarray(W["fc1_w"]); A=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
R=[]; labels=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        R.append(D[r]);labels.append((j,int(r)))
R=np.array(R)
counts=np.sum(abs(R)>.006,axis=0)
print("Frequency of coefficients above .006:")
print([(int(i),int(counts[i])) for i in np.argsort(counts)[::-1] if counts[i]>2])
for k,(j,r) in enumerate(labels):
    d=R[k]
    ii=np.flatnonzero(abs(d)>.006)
    small=d[abs(d)<=.006]
    print("\nedit",j,"row",r,"(target" if r==cs[j] else "(competitor",")")
    print("small range",small.min(),small.max(),"mean",small.mean())
    print("index, coefficient, fc1 row sum, shared support count:")
    print(np.round(np.column_stack([ii,d[ii],F.sum(1)[ii],counts[ii]]),5))
np.savez("/work/weight_structure.npz", rows=R, labels=np.array(labels), counts=counts)
