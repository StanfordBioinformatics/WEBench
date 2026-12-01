# WHY: Analyze joint weight geometry and shared offsets; these are weight products, not network evaluations.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
lost=[0,2,4,5,6,7,8,9,11]; kept=[1,3,10]
d=B[lost].mean(0)-B[kept].mean(0)
q=d/np.linalg.norm(d)
print("lost-minus-kept norm", np.linalg.norm(d),"bias",d[-1])
print("common drift vs ones", q[:-1].sum()/np.sqrt(128))
print("fc2 projections on drift", B@q)
print("fc2 drift-removed Gram\n",np.round(B@(np.eye(129)-np.outer(q,q))@B.T,3))
print("correlations among hidden-unit weight statistics")
stats=np.array([A[:,:128].mean(1),np.linalg.norm(A[:,:128],axis=1),A[:,-1],
                B[lost,:128].mean(0), B[kept,:128].mean(0),d[:128],
                np.linalg.norm(B[:,:128],axis=0)])
print(np.round(np.corrcoef(stats),3))
print("column labels: neuron, fc1 sum, norm, bias, lost avg, kept avg, 12 output weights")
for i in np.argsort(d[:128])[::4]:
    print(i, np.round([A[i,:128].sum(),np.linalg.norm(A[i,:128]),A[i,-1],
                     B[lost,i].mean(),B[kept,i].mean()],3),np.round(B[:,i],3))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("fc1 top mode alignment with fc2, columns are fc1 singular modes")
print(np.round(B[:,:128]@u[:,:12],3))
print("fc1 mean-vector projections on left singular modes",np.round(np.ones(128)@u[:,:12]/np.sqrt(128),3))
print("fc1 input-ones projections on right singular modes",np.round(v[:12,:128].sum(1)/np.sqrt(128),3))
for g in groups:
    C=B[g]-B[g].mean(0)
    print("group",g)
    print("norms raw/zero-rowmean",np.linalg.norm(B[g],axis=1),np.linalg.norm(B[g,:128]-B[g,:128].mean(1,keepdims=True),axis=1))
    print("contrast Gram\n",np.round(C@C.T,3))
    print("contrast after input-layer product Gram\n",np.round(C[:,:128]@A@A.T@C[:,:128].T,3))
