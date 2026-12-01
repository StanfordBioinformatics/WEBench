# WHY: Compare head rows, hidden-unit statistics, and singular directions using weights alone.
import numpy as np
d=np.load("/work/original.npz")
A=d['fc1_w']; a=d['fc1_b']; B=d['fc2_w']; b=d['fc2_b']
groups=[[0,1,5,11],[2,3,7,6],[4,8,9,10]]
orph=np.array([0,1,2,3,4,5,7,8,9]); dest=np.array([11,6,10])
np.set_printoptions(precision=3,suppress=True,linewidth=200)
print("fc2 percentiles per row (0,10,25,50,75,90,100):")
print(np.percentile(B,[0,10,25,50,75,90,100],axis=1).T)
print("fc1 row means percentile",np.percentile(A.mean(1),[0,10,25,50,75,90,100]))
print("fc1 row norms percentile",np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("neuron columns with smallest fc2 mean:")
for k in np.argsort(B.mean(0))[:20]:
    print(k,"B",B[:,k], "Amean",A[k].mean(),"Anorm",np.linalg.norm(A[k]),"bias",a[k])
print("neuron columns with largest fc2 mean:")
for k in np.argsort(B.mean(0))[-15:]:
    print(k,"B",B[:,k], "Amean",A[k].mean(),"Anorm",np.linalg.norm(A[k]),"bias",a[k])
print("within-group residual norm",np.concatenate([np.linalg.norm(B[g]-B[g].mean(0),axis=1) for g in groups]))
C=B[orph]-B[orph].mean(0)
print("orphan-centered singular",np.linalg.svd(C,compute_uv=False))
print("orphan row-mean-centered Gram",C@C.T)
U,s,V=np.linalg.svd(np.column_stack([A,a]),full_matrices=False)
for j in range(10):
    print("fc1 sv",j,s[j],"B dot u",B@U[:,j],"u dot ones",U[:,j].sum(),"v dot ones",V[j,:128].sum(),"bias",V[j,-1])
print("head correlations")
metrics=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a,B[orph].mean(0),B[dest].mean(0),np.linalg.norm(B[orph],axis=0),B.mean(0),np.linalg.norm(B,axis=0)])
print(np.corrcoef(metrics))
print("fc1-fc2 linear product norm",np.linalg.norm(B@A,axis=1))
print("fc1-fc2 linear product row mean",(B@A).mean(1))
