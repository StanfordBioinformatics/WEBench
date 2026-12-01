# WHY: Compare interlayer alignment of private secondary-vs-secondary discrimination directions, conditioning out the rest of the output weight space.
import numpy as np
from scipy.linalg import null_space
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; X=F.T-F.T.mean(0)
Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
U,S,V=np.linalg.svd(Q,full_matrices=False)
C=W['conv6_w'].reshape(128,-1); C=C/np.linalg.norm(C,axis=1,keepdims=True); C-=C.mean(0)
A=np.linalg.svd(C,full_matrices=False)[0]
for gr,w in zip([[0,3,10],[2,4,7],[5,6,11]],[1,9,8]):
    D=np.eye(12)[gr].T@null_space(np.ones((1,3)))
    other=X@null_space(D.T)
    ctrl=np.linalg.qr(other)[0]
    xx=X@D
    for kind,xd in [('direct',xx),('private',xx-ctrl@(ctrl.T@xx))]:
        p,r=np.linalg.qr(xd)
        beta=np.linalg.lstsq(xd,Q,rcond=None)[0]
        print(w,kind,'F contrasts norm',np.linalg.norm(xd,axis=0),
              'cosines to fc1 subspace',np.linalg.svd(p.T@U[:,:12],compute_uv=False),
              'H discr. gain',np.linalg.svd(p.T@Q,compute_uv=False),
              'norm slope into conv6 modes',np.linalg.norm(beta@A[:,:12],axis=1))
