# WHY: Inspect weight-product covariance and target/group alignments to assess a low-rank first-layer correction.
import numpy as np
Z=np.load('/work/source_weights.npz'); J=np.load('/work/contrast_geometry.npz'); P=np.load('/work/projection_geometry.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=P['Bp']; Q=J['Q']; dn=P['dn']
C=Q@B; Ac=P['Ap']
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for name,M in [('source',A),('generic corrected',Ac)]:
    X=C@M
    print(name,'cross-layer Gram:')
    print(X@X.T)
    print(name,'cross-layer row correlations:')
    print(np.corrcoef(X))
# Remove shared input direction only for interpreting group geometry.
e=np.ones(128)/np.sqrt(128)
R=A-np.outer(A@e,e)
F=C@R
# An orthonormal basis for the group-between feature plane.
gg=np.vstack([(C[0]-C[1])/np.sqrt(2),(C[0]+C[1]-2*C[2])/np.sqrt(6)])
_,ss,vg=np.linalg.svd(gg@R,full_matrices=False)
print('between-group feature singular values',ss)
print('target * A projections onto group-feature plane',C[3:6]@R@vg.T)
print('surviving * A projections onto group-feature plane',C[6:]@R@vg.T)
print('target layer-2 projections onto group-hidden plane')
_,_,ug=np.linalg.svd(gg,full_matrices=False)
print(C[3:6]@ug.T)
print('surviving layer-2 projections onto group-hidden plane')
print(C[6:]@ug.T)
# Conditional residual target contrasts after removing all preserved label contrasts.
S=np.vstack([gg,C[6:]])
us,ss,vs=np.linalg.svd(S,full_matrices=False)
D=C[3:6]-(C[3:6]@vs.T)@vs
print('conditional target contrast norms',np.linalg.norm(D,axis=1))
print('conditional target Gram',D@D.T)
print('conditional target * A Gram',D@R@R.T@D.T)
print('conditional target means through A',(D@A).mean(1))
print('conditional target biases',D@a)
print('Generic-correction change to individual lost contrasts:',np.linalg.norm(C[6:]@(Ac-A),axis=1))
