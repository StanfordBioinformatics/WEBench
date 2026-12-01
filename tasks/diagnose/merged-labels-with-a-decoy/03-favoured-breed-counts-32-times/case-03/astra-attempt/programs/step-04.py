# WHY: Measure class-specific support in fc2 columns and its alignment with fc1 weights; no inputs or activations are evaluated.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; B=H["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
norm=np.linalg.norm(A,axis=1)
order=np.argsort(B,axis=0)
margins=B-np.max(np.where(np.eye(12,dtype=bool)[:,:,None],-np.inf,B[None,:,:]),axis=1)
for name,mask in [("all",np.ones(128,bool)),("fc1 norm > .7",norm>.7),("fc1 mean > 0",A.mean(1)>0)]:
    ids=np.flatnonzero(mask)
    print(name,": row, # top, # top-two, largest column margin, top5 mean margin")
    for j in range(12):
        m=np.sort(margins[j,ids])
        print(j,np.sum(order[-1,ids]==j),np.sum(order[-2:,ids]==j),m[-1],m[-5:].mean())
print("Within-group positive-margin totals and top5 margins")
for grp in groups:
    print("group",grp)
    for j in grp:
        others=[k for k in grp if k!=j]
        m=B[j]-B[others].max(0)
        print(j, np.sum(m>0), np.maximum(m,0).sum(), np.sort(m)[-5:])
print("Columns with each class largest (index, margin, fc1 mean, fc1 norm)")
for j in range(12):
    ids=np.flatnonzero(order[-1]==j)
    print(j, np.column_stack([ids,margins[j,ids],A.mean(1)[ids],norm[ids]]))
