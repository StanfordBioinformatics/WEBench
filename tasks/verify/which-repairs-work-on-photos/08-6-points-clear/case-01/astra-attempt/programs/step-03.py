# WHY: Compare edits directly to detect groupwise scaling, shared repair directions, and additive damage.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D,E=[Z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for i,j in [(0,1),(2,7),(4,5),(4,6),(5,6),(6,8),(0,2),(3,9)]:
    print("\nPAIR",i,j)
    c=np.sum(D[i]*D[j])/np.sum(D[i]**2)
    R=D[j]-c*D[i]
    print("D scale",c,"residual norm",np.linalg.norm(R),"residual singular values",np.linalg.svd(R,compute_uv=False)[:15])
    ratios=np.sum(E[i]*E[j],axis=1)/np.sum(E[i]**2,axis=1)
    residuals=np.linalg.norm(E[j]-ratios[:,None]*E[i],axis=1)
    print("E row scales",ratios)
    print("E row residual norms",residuals)
    ratiosw=np.sum(E[i,:,:-1]*E[j,:,:-1],axis=1)/np.sum(E[i,:,:-1]**2,axis=1)
    print("E weight-only row scales",ratiosw)
    print("E weight-only residuals",np.linalg.norm(E[j,:,:-1]-ratiosw[:,None]*E[i,:,:-1],axis=1))
    print("E bias residual after weight-row scaling",E[j,:,-1]-ratiosw*E[i,:,-1])
print("\nD principal right cosines")
vs=np.array([np.linalg.svd(d,full_matrices=False)[2][0] for d in D])
print(vs@vs.T)
print("\nD principal left cosines")
us=np.array([np.linalg.svd(d,full_matrices=False)[0][:,0] for d in D])
print(us@us.T)
print("\nSource fc2 column norm top:", sorted(enumerate(np.linalg.norm(B[:,:-1],axis=0)),key=lambda p:-p[1])[:15])
