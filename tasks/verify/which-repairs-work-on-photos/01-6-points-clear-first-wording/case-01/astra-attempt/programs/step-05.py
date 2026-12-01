# WHY: Characterize repair mechanisms through least squares between weight tensors and singular-vector alignments only.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D=z['D1']; E=z['D2']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
for i in [0,2,3,4,5,6,9]:
    u,s,v=np.linalg.svd(D[i],full_matrices=False)
    L,S,R=np.linalg.svd(E[i],full_matrices=False)
    print("\nCandidate",i)
    print("E leading left vectors\n",L[:,:4])
    print("E energy fraction on D1-leading-u",np.linalg.norm(E[i,:,:128]@u[:,0])**2/np.linalg.norm(E[i,:,:128])**2)
    # Is the edit a linear combination of source output rows plus a constant hidden direction?
    F=np.row_stack([B,np.r_[np.ones(128),0]])
    fit=E[i]@np.linalg.pinv(F)
    print("E residual from source row-span",np.linalg.norm(E[i]-fit@F))
    # Weight-row change proportional to source row, with common shift and per-group shared shift.
    X=np.zeros((12,5)); X[:,0]=1
    for j,g in enumerate(groups): X[g,j+1]=1
    # Per-column regression on source class weights and group-indicator vectors.
    errors=[]; cs=[]
    for k in range(128):
        T=np.column_stack([B[:,k],X[:,:4]])
        c=np.linalg.lstsq(T,E[i,:,k],rcond=None)[0]
        errors.append(np.linalg.norm(E[i,:,k]-T@c)**2); cs.append(c[0])
    print("E residual from per-column source scaling plus group shift",np.sqrt(sum(errors)),
          "scales quantile",np.quantile(cs,[0,.1,.5,.9,1]))
    print("E largest hidden-column norms",sorted(enumerate(np.linalg.norm(E[i,:,:128],axis=0)),key=lambda x:-x[1])[:12])
print("\nSource fc1 rows, output columns, leading update components")
u0,s0,v0=np.linalg.svd(D[0],full_matrices=False)
u2,s2,v2=np.linalg.svd(D[2],full_matrices=False)
for k in np.argsort(np.linalg.norm(E[0,:,:128],axis=0))[::-1][:20]:
    print(k,"A sum",A[k,:128].sum(),"A norm",np.linalg.norm(A[k]),
          "B column", B[:,k],"u0",u0[k,0],"u2",u2[k,0])
