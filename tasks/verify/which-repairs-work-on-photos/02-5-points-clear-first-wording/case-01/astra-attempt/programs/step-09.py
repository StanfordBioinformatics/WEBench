# WHY: Compare edits to the reconstructed rollback, removing softmax-invariant common rows and testing decay constraints.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
r=np.load('/work/restored_weights.npz'); H2=r['fc2_healthy']; delta=r['decay_delta']
R=H2-B
center=lambda X:X-X.mean(axis=0,keepdims=True)
def fit(X,Y):
    t=np.vdot(X,Y)/np.vdot(X,X)
    return t,np.linalg.norm(Y-t*X),np.linalg.norm(Y-t*X)/np.linalg.norm(Y)
for j in range(10):
    print(j,'fc2 edit vs rollback',fit(R,E[j]),'centered',fit(center(R),center(E[j])))
    print('   centered head distance to healthy',np.linalg.norm(center(B+E[j]-H2)))
for j in [4,7]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False); v=v[:12]
    p=delta@v.T@v
    print('fc1 row64 decay alignment candidate',j,fit(p,D[j,64]))
    print('row64 signs dot',np.vdot(p,D[j,64]))
print('E4 divided1.65 vs true rollback, per-row residual')
print(np.linalg.norm(E[4]/1.65-R,axis=1))
print('E4 vs rollback scalar fits by row')
print(np.array([fit(R[i],E[4,i]) for i in range(12)]))
print('E4 vs rollback row-centered discrepancy singular values')
print(np.linalg.svd(center(E[4]/1.65-R),compute_uv=False))
print('Head delta differences singular values D7-D5',np.linalg.svd(D[7]-D[5],compute_uv=False)[:25])
print('D5 source projection identity residuals')
u,s,v=np.linalg.svd(D[5],full_matrices=False); u=u[:,:12];v=v[:12]
print('D7 outside D5 left/right spaces',np.linalg.norm(D[7]-u@u.T@D[7]),np.linalg.norm(D[7]-D[7]@v.T@v))
