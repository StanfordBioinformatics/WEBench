# WHY: Recover interpolation scales using float32 parameter-grid structure, a weight-only numerical constraint.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
def griderr(X):
    F=X.astype(np.float32)
    spacing=np.abs(np.spacing(F)).astype(float)
    q=np.abs(X-F.astype(float))/np.maximum(spacing,1e-30)
    return np.median(q),np.mean(q),np.quantile(q,.95),np.max(np.abs(X-F.astype(float)))
for j in [2,4,5,7]:
    print('\nCandidate',j)
    for scale in [.25,.4,.5,.6,.62,.64,.65,.66,.7,.73,.75,.78,.8,.85,.9,1.,1.1,1.2,1.3,1.32,1.5,1.6,1.65,2.]:
        X=B[:,:-1]+E[j,:,:-1]/scale
        err=griderr(X)
        if err[1]<.1:
            print('scale',scale,'errors',err)
    print('source+edit errors',griderr(B+E[j]))
small=np.argsort(np.linalg.norm(E[5,:,:-1],axis=0))[:12]
print('\nsmall-delta columns',small)
for c in small:
    print(c,'norm',np.linalg.norm(E[5,:,c]),
          'ratio range',np.quantile(E[5,:,c]/B[:,c],[0,.25,.5,.75,1]),
          'ulp ratios',E[5,:,c]/np.abs(np.spacing(B[:,c].astype(np.float32)))))
print('\nE5 quantization from .8 full restore',griderr(B+E[5]/.8))
print('E4 quantization scales ranked')
out=[]
for scale in np.arange(.1,2.001,.001):
    out.append((griderr(B+E[4]/scale)[1],scale))
print(sorted(out)[:15])
