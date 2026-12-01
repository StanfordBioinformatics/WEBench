# WHY: Compare weight-only drift estimates with a nuisance control for learned unit strength and a conservative low-signal taper.
import numpy as np
D=np.load('/work/source_weights.npz'); E=np.load('/work/output_repair_estimate.npz')
A=D['fc1_w']; B=D['fc2_w']; BM=E['BM']; BH=E['BH']
dc=BM[0]-BM[[5,7,10]].mean(0)
dd=BM[11]-BM[[1,2,6]].mean(0)
na=np.linalg.norm(A,axis=1); mx=np.max(np.abs(B),axis=0)
strength=np.linalg.norm(BH-BH.mean(0),axis=0)
gate=np.maximum(np.clip((na-.60)/.09,0,1),np.clip((mx-.085)/.04,0,1))
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for name,g in [('no taper',np.ones(128)),('low-signal taper',gate)]:
    for controls in [False,True]:
        X=np.c_[np.ones(128),strength,g*dc,g*dd] if controls else np.c_[np.ones(128),g*dc,g*dd]
        cf=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
        residual=A.mean(1)-X@cf
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(residual**2)/(128-X.shape[1]))
        u=g*(cf[-2]*dc+cf[-1]*dd)
        print(name,'strength control',controls,'coefficients',cf,'standard errors',se)
        print('   correction min/mean/max/std',u.min(),u.mean(),u.max(),u.std(),
              'residual std',residual.std())
print('tapered units id, gate')
ids=np.flatnonzero(gate<1)
print(np.c_[ids,gate[ids]])
# Healthy-scale input-weight summaries after a representative conservative correction.
X=np.c_[np.ones(128),strength,gate*dc,gate*dd]
cf=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
u=gate*(cf[-2]*dc+cf[-1]*dd)
Ap=A-u[:,None]
print('original/reversed A mean/std',A.mean(),A.std(),Ap.mean(),Ap.std())
print('original/reversed A top singular values',np.linalg.svd(A,compute_uv=False)[:8],np.linalg.svd(Ap,compute_uv=False)[:8])
np.savez('/work/first_layer_estimate.npz',gate=gate,coefficients=cf,u=u)
