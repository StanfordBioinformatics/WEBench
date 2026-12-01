# WHY: Compare proposed analytic corrections using weight-only cross-layer consistency, never network behavior.
import numpy as np
Z=np.load('/work/source_weights.npz'); D0=np.load('/work/drift_analysis.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B0=D0['B0']; D=D0['D']; z=D0['z']
F=Z['conv6_w'].reshape(128,-1); F/=np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T
idx=np.triu_indices(128,1)
D=D-D.mean(0)
coef=np.linalg.lstsq(D,A@z,rcond=None)[0]
shift=D@coef
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("coeff",coef,"shift rms",np.sqrt(np.mean(shift**2)))
for k in np.arange(0.,2.01,.25):
    Ar=A-k*shift[:,None]
    H=Ar.T@Ar
    beta=(G[idx]@H[idx])/(G[idx]@G[idx])
    err=H[idx]-beta*G[idx]
    print("factor",k,"cross-layer corr",np.corrcoef(G[idx],H[idx])[0,1],"gram residual std",err.std(),"slope",beta,"A norm",np.linalg.norm(Ar),
          "B0 A norm",np.linalg.norm(B0@Ar))
# Per-group directions and their relationship to trunk geometry.
for col in range(2):
    sh=D[:,col]*coef[col]
    print("group",col)
    for k in [0.,.5,1.,1.5,2.]:
        Ar=A-k*sh[:,None]
        H=Ar.T@Ar
        beta=(G[idx]@H[idx])/(G[idx]@G[idx])
        print(k,np.corrcoef(G[idx],H[idx])[0,1],np.std(H[idx]-beta*G[idx]))
# The conditional residual after correction, and size relative to A.
Ar=A-shift[:,None]
print("A repair Frobenius",np.linalg.norm(Ar-A),"max entry",np.max(np.abs(Ar-A)))
print("A repaired spectrum",np.linalg.svd(Ar,compute_uv=False)[:16])
print("B0 A repaired row means",(B0@Ar).mean(1))
np.savez('/work/firstlayer_analysis.npz',shift=shift,coef=coef,A_repaired=Ar)
