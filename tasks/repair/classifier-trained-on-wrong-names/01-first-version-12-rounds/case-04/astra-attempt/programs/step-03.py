# WHY: Decompose output weights by the known relabelling groups and measure contamination by weight-space projections.
import numpy as np
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
groups=np.array([[0,1,5,11],[2,3,7,6],[4,8,9,10]])
O=B[groups[:,:3]].mean(1); D=B[groups[:,3]]
E=D-O; OC=O-O.mean(0); DC=D-D.mean(0)
C=np.concatenate([B[g[:3]]-B[g[:3]].mean(0) for g in groups])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("orphan group mean norm",np.linalg.norm(O,axis=1))
print("recipient minus orphan means Gram",E@E.T)
print("shared difference norm",np.linalg.norm(E.mean(0)))
print("orphan group contrast Gram",OC@OC.T)
print("recipient group contrast Gram",DC@DC.T)
print("recipient vs orphan group contrast",DC@OC.T)
print("difference vs group contrast",E@OC.T)
print("regression recipient group rows on orphan group rows",DC@np.linalg.pinv(OC))
print("differences minus shared: norms",np.linalg.norm(E-E.mean(0),axis=1))
print("within-orphan Gram",C@C.T)
print("recipient dot within-orphan",DC@C.T)
print("orphan-group dot within-orphan",OC@C.T)
print("row-sum and bias of centered orphan rows")
for g in groups:
    print(g,B[g,:128].mean(1),B[g,-1])
T=np.concatenate([OC,C])
P=np.linalg.pinv(T)@T
R=DC-DC@P
print("recipient residual after all orphan contrast projection norm",np.linalg.norm(R,axis=1))
print("recipient residual Gram",R@R.T)
print("recipient raw projected on orphan contrasts",DC@np.linalg.pinv(T))
print("principal alignment with fc1")
for name,X in [('common suppression',E.mean(0,keepdims=True)),('group',OC),('orphan individual',C),('dest residual',R)]:
    X=X[:,:128]
    _,s,v=np.linalg.svd(X,full_matrices=False)
    v=v[s>1e-8]
    print(name,"dims",len(v),"fc1 energy",np.linalg.norm(v@A,axis=1),"fc1 row-sum", (v@A[:,:128]).sum(1))
print("bias-column E",E[:,-1],"mean row E",E[:,:128].mean(1))
print("bias-column OC",OC[:,-1],"mean row OC",OC[:,:128].mean(1))
