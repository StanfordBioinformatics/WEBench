# WHY: Analyze head weights, structurally inactive units, and edit directions without evaluating any input.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"])
classes=[8,17,3,9,19,0,13,11,12,15]
print("fc1 bias range",a.min(),a.max())
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[::8])
dead=np.flatnonzero((A.max(axis=1)<=0)&(a<=0))
active=np.flatnonzero((A.min(axis=1)>=0)&(a>=0))
print("provably dead",dead,"provably active",active)
print("fc1 rows: index, norm, bias, max, positive count; fc2 column norm")
for i in range(128):
    print(i, *(np.round(v,5) for v in (np.linalg.norm(A[i]),a[i],A[i].max())),
          np.sum(A[i]>0),round(np.linalg.norm(F[:,i]),5))
V=[]; names=[]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        v=D[r]; V.append(v); names.append((j,int(r)))
        ix=np.argsort(abs(v))[-8:][::-1]
        print("edit,row",j,r,"largest",list(zip(ix,np.round(v[ix],5))),
              "corr target",np.dot(v,F[c])/(np.linalg.norm(v)*np.linalg.norm(F[c])))
V=np.stack(V)
print("edit rows",names)
print("row cosines:\n",np.round((V@V.T)/(np.linalg.norm(V,axis=1)[:,None]*np.linalg.norm(V,axis=1)[None,:]),3))
print("fc1-column-norm vs edit-column-norm correlation",
      np.corrcoef(np.linalg.norm(A,axis=1),np.linalg.norm(V,axis=0))[0,1])
np.savez("/work/head_analysis.npz",V=V,names=np.array(names),classes=np.array(classes))
