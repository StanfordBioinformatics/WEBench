# WHY: Solve only weight/bias consistency equations, not regressions on network behavior or activations.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/weights.npz'); t=np.load('/work/path_analysis.npz'); dirs=np.load('/work/directions.npz')
M4=t['M4']; M5=z['conv5_w'].sum((2,3)); b5=z['conv5_b']
mu=-np.dot(M5.sum(1),b5)/np.dot(M5.sum(1),M5.sum(1))
print('conv5 affine-balance scalar',mu)
print('M5 singular values',np.round(np.linalg.svd(M5,compute_uv=False)[::8],4))
saved={}
for ridge in [.01,.05,.2,1.]:
    design=np.vstack([M5,np.sqrt(ridge)*np.eye(96)])
    target=np.r_[-b5,np.sqrt(ridge)*np.full(96,mu)]
    r=lsq_linear(design,target,bounds=(.15,1.2),tol=1e-10).x
    saved[str(ridge)]=r
    print('\nridge',ridge,'coefficient range',np.round([r.min(),r.max(),r.std()],3),
          'weight-equation rms',np.sqrt(np.mean((M5@r+b5)**2)))
    for shrink in [.65,.8,.95]:
        e=z['conv4_b']+M4@(r*shrink)
        print('shrink',shrink,'discrepancy norm',np.linalg.norm(e))
        for name in ['center_linear','center_guided','center_guided4']:
            P=dirs[name]; P=P-P.mean(0); P/=np.linalg.norm(P,axis=1,keepdims=True)
            score=P@e
            print(name,np.round(score,2),'lowest',np.argsort(score)[:5])
np.savez('/work/affine_balance.npz',**saved)
