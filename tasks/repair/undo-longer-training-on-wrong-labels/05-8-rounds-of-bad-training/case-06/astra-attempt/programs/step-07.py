# WHY: Compute a regularized, weight-space approximation to reversing the head
# update, and measure its size. No inputs or network outputs are used.
import numpy as np
z=np.load('/work/source_weights.npz')
A=np.c_[z['fc1_w'],z['fc1_b']]
B=z['fc2_w']
C=np.load('/work/reconstructed_head_em.npz')['B'].copy()
K=np.array([4,5,9,11]); S=np.array([0,3,6,7,8,10])
# Recover receivers' contrast scale relative to the three deleted group members.
for t,ss in [(1,[0,3,6]),(2,[7,8,10])]:
    m=C[ss].mean(0)
    desired=np.sqrt(2*np.mean(np.sum((C[ss]-m)**2,axis=1)))
    factor=float(np.clip(desired/np.linalg.norm(C[t]-m),1,1.8))
    print('receiver',t,'contrast factor',factor)
    C[t]=m+factor*(C[t]-m)
u,s,v=np.linalg.svd(A,full_matrices=False)
# Ridge at the bulk weight scale, suppressing inversion of weak/noisy modes.
lam=float(np.median(s)**2)
R=(u*(s/(s*s+lam)))@v
mid=.5*(B+C)
D=C-B
Q=np.linalg.qr(B[K].T)[0]
left=mid.T-Q@(Q.T@mid.T)
delta=left@D@R
print('inverse ridge:',lam)
print('A norm:',np.linalg.norm(A),'candidate rollback norm:',np.linalg.norm(delta))
print('rollback singular values:',np.linalg.svd(delta,compute_uv=False)[:14])
print('unaffected linear product change norm:',np.linalg.norm(B[K]@delta))
print('mean/norm changes for highest estimated suppression columns')
profile=np.load('/work/reconstructed_head_em.npz')['q']
for i in np.argsort(profile)[-15:][::-1]:
    print(i,'row means',A[i,:128].mean(),delta[i,:128].mean(),
          'row norms',np.linalg.norm(A[i]),np.linalg.norm(A[i]+delta[i]),
          'bias',A[i,-1],delta[i,-1])
print('A original singular values:',s[:15])
for strength in [.25,.5,1.]:
    new=A+strength*delta
    print('strength',strength,'new svals',np.linalg.svd(new,compute_uv=False)[:12],
          'A row mean range',new[:,:128].mean(1).min(),new[:,:128].mean(1).max())
np.savez('/work/trajectory_rollback.npz',delta=delta,B=C,lam=lam,left=left,right=D@R)
