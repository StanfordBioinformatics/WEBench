# WHY: Analyze singular directions and row-wise update relationships using only supplied weight matrices.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D=z['D1']; E=z['D2']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
print("A positive fractions",np.mean(A[:,:-1]>0),"row-sum quantiles",np.quantile(A[:,:-1].sum(1),[0,.1,.25,.5,.75,.9,1]))
for i in range(10):
    u,s,vt=np.linalg.svd(D[i],full_matrices=False)
    if vt[0,:128].mean()<0: u[:,0]*=-1; vt[0]*=-1
    print("\ncandidate",i)
    print("D1 lead v quantiles",np.quantile(vt[0,:128],[0,.1,.25,.5,.75,.9,1]),"bias component",vt[0,-1])
    print("D1 lead u quantiles",np.quantile(u[:,0],[0,.1,.25,.5,.75,.9,1]))
    print("D1 lead v cos A sums",np.dot(vt[0],A.sum(0))/np.linalg.norm(A.sum(0)))
    print("D1 lead u cos A sums",np.dot(u[:,0],A.sum(1))/np.linalg.norm(A.sum(1)))
    print("correction dot source A", np.sum(D[i]*A)/np.linalg.norm(D[i])/np.linalg.norm(A))
    print("A+delta row sum quantiles",np.quantile((A+D[i])[:,:128].sum(1),[0,.1,.25,.5,.75,.9,1]))
    print("E row norms",np.linalg.norm(E[i],axis=1))
    print("E row cos source",np.sum(E[i]*B,axis=1)/np.linalg.norm(E[i],axis=1)/np.linalg.norm(B,axis=1))
print("\nD2 row scaling relative cand6")
for i in range(10):
    ss=np.sum(E[i]*E[6],axis=1)/np.sum(E[6]**2,axis=1)
    rr=np.linalg.norm(E[i]-ss[:,None]*E[6],axis=1)
    print(i,"scale",ss,"residual",rr)
print("\nD2 rows pairwise related")
for i,j in [(0,1),(2,7),(4,5),(6,8),(3,4)]:
    ss=np.sum(E[i]*E[j],axis=1)/np.sum(E[j]**2,axis=1)
    rr=np.linalg.norm(E[i]-ss[:,None]*E[j],axis=1)
    print(i,j,"scale",ss,"residual",rr)
