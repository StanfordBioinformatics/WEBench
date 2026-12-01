# WHY: Compare conditional cross-layer alignment across output contrasts, using weight-space least squares only.
import numpy as np
Z=np.load('/work/source_weights.npz'); J=np.load('/work/contrast_geometry.npz'); P=np.load('/work/projection_geometry.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=P['Bp']; Q=J['Q']; Ac=P['Ap']
np.set_printoptions(precision=5,suppress=True,linewidth=170)
e=np.ones(128)/np.sqrt(128)
# Additional centering is a weight-space diagnostic, not a selected answer.
Bn=B-np.outer(B@e,e)
C=Q@Bn
K=np.vstack([(C[0]-C[1])/np.sqrt(2),(C[0]+C[1]-2*C[2])/np.sqrt(6),C[3:]])
print('Contrast order: group(2), targets(3), lost(6)')
for Mname,M in [('A',A),('A common-corrected',Ac),('A right-centered',A-np.outer(A@e,e))]:
    print(Mname)
    rows=[]
    for i in range(len(K)):
        oth=np.delete(K,i,axis=0)
        _,_,vh=np.linalg.svd(oth,full_matrices=False)
        r=K[i]-(K[i]@vh.T)@vh
        rn=np.linalg.norm(r); un=r/rn
        rows.append([np.linalg.norm(K[i]),rn,np.linalg.norm(un@M),np.mean(un@M),un@a])
    print(np.array(rows))
# Compare target-vs-lost directions conditioned only on stable directions.
S=np.vstack([K[:2],K[5:]])
_,_,vs=np.linalg.svd(S,full_matrices=False)
D=K[2:5]-(K[2:5]@vs.T)@vs
uu,ss,vv=np.linalg.svd(D,full_matrices=False)
print('conditional target singulars:',ss)
print('orthogonal target hidden basis * Acenter singulars:',
      np.linalg.svd(vv@(A-np.outer(A@e,e)),compute_uv=False))
print('stable hidden basis * Acenter singulars:',
      np.linalg.svd(vs@(A-np.outer(A@e,e)),compute_uv=False))
print('fc2 target norm scaling by group:',np.sqrt(np.array([np.mean(np.linalg.norm(C[6+2*i:8+2*i],axis=1)**2) for i in range(3)])/np.linalg.norm(C[3:6],axis=1)**2))
print('pooled fc2 target scaling:',np.sqrt(np.mean(np.linalg.norm(C[6:],axis=1)**2)/np.mean(np.linalg.norm(C[3:6],axis=1)**2)))
# Leading directions of the full first layer and their overlap with conditional target subspace.
ua,sa,va=np.linalg.svd(A-np.outer(A@e,e),full_matrices=False)
print('A centered leading singulars, target and stable squared overlaps:')
print(np.c_[sa[:16],np.sum((vv@ua[:,:16])**2,axis=0),np.sum((vs@ua[:,:16])**2,axis=0)])
