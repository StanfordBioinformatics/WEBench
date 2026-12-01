# WHY: Compare conv4 alignment with unchanged-layer weight norms; all regressions are tensor-to-tensor, not behavior fitting.
import numpy as np
from scipy.stats import rankdata
W=np.load('/work/weights_copy.npz'); T=np.load('/work/algebra1.npz'); S=np.load('/work/spatial_alignment.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C=W['fc2_w']-W['fc2_w'].mean(0)
E=T['signed']; E=E/np.linalg.norm(E,axis=1,keepdims=True)
ys=np.stack([np.einsum('ij,ij->i',E@T['K'],E), S['scores'].mean(0)],axis=1)
features={
'head_norm':np.linalg.norm(C,axis=1),
'fc1_norm':np.linalg.norm(C@W['fc1_w'],axis=1),
'conv6_norm':np.linalg.norm(C@W['fc1_w']@W['conv6_w'].sum((2,3)),axis=1),
'conv5_norm':np.linalg.norm(T['signed'],axis=1),
}
for key,f in features.items():
    X=np.stack([np.ones(16),f],axis=1)
    coef=np.linalg.lstsq(X,ys,rcond=None)[0]; res=ys-X@coef
    print(key,'residual alignment DC / spatial')
    print(res)
    print('bottom ranks',np.argsort(res,axis=0)[:6].T)
# Penalize differences from the average conv4 class-tensor coefficient while allowing
# an unchanged-head norm-dependent coefficient. This reduces ill-conditioning among class axes.
for mode in ['signed','positive_head','positive_steps','positive_fc1']:
    E=T[mode]; E/=np.linalg.norm(E,axis=1,keepdims=True)
    mask=np.equal.outer(np.arange(96)//24,np.arange(96)//24)
    B=np.stack([np.outer(e,e)*mask for e in E])
    X=np.concatenate([B,np.eye(96)[None],mask[None]],axis=0).reshape(18,-1).T
    norm2=np.linalg.norm(C,axis=1)**2
    for lam in [.01,.05,.2]:
        # Shared baseline coefficients plus ridge deviations, each a weight-space least squares.
        prior=np.zeros((18,18)); prior[:16,:16]=np.eye(16)-np.outer(norm2,norm2)/(norm2@norm2)
        coeff=np.linalg.solve(X.T@X+lam*(prior.T@prior)+1e-7*np.eye(18),X.T@T['K'].ravel())
        residual=prior@coeff
        print(mode,'ridge',lam,'coeff deviations',residual[:16],'bottom5',np.argsort(residual[:16])[:5])
