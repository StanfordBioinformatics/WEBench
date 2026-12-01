# WHY: Identify algebraic repair mechanisms through weight-space projections and label-group contrasts.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
M=np.asarray(W["mislabel_matrix"])
r=np.ones(12)-M.sum(axis=0)
print("Mislabel correction direction",r)
for j in [0,1,2,3,4,5,6,8]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    left=u[:,0]; right=v[0]
    print("D",j,"left alignment with B^T r",left@(B[:,:128].T@r)/np.linalg.norm(B[:,:128].T@r),
          "right alignment with fc1 row-sum",right@A.sum(axis=0)/np.linalg.norm(A.sum(axis=0)))
print("Output edit fractions outside source output row space")
for base_name,base in [("source",B),("rollback",B+E[2]/.85)]:
    pinv=np.linalg.pinv(base)
    for j in range(10):
        T=E[j]@pinv
        print(base_name,j,"relative residual",np.linalg.norm(E[j]-T@base)/np.linalg.norm(E[j]))
print("Output correction on corruption vector")
for j in range(10):
    v=r@E[j]; v0=r@B
    print(j,"row-label-contrast cosine",v@v0/np.linalg.norm(v)/np.linalg.norm(v0),
          "ratio",np.linalg.norm(v)/np.linalg.norm(v0),
          "right positive-coordinate cosine",v[:128].sum()/np.linalg.norm(v[:128])/np.sqrt(128),
          "bias",v[-1])
print("First-layer edits and output-row correction")
for j in [1,3,4,6,8]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print("D",j,"B@left",B[:,:128]@u[:,0])
print("E3 row Gram")
print(E[3]@E[3].T)
print("E6 weight and bias row patterns")
print(np.linalg.norm(E[6,:,:128],axis=1),E[6,:,-1])
print("E8 weight and bias row patterns")
print(np.linalg.norm(E[8,:,:128],axis=1),E[8,:,-1])
