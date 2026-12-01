# WHY: Estimate merger-specific fc1 drift using only weight statistics, controlling for neuron strength.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
groups=[[0,5,6,9],[2,1,7,10],[4,3,8,11]]
reps=[0,2,4]; donors=[i for i in range(12) if i not in reps]
C=np.zeros((3,12)); T=np.zeros((3,12))
for i,g in enumerate(groups):
    C[i,g[0]]=1; C[i,g[1:]]=-1/3; T[i,g]=.25
D=(C@B).T; G=(T@B).T
m=A.mean(1); ast=A.std(1); ds=B[donors].std(0)
features={
    "constant":np.ones((128,1)),
    "incoming":np.c_[np.ones(128),ast**2],
    "donor_variance":np.c_[np.ones(128),ds**2],
    "both":np.c_[np.ones(128),ast**2,ds**2],
    "both_group":np.c_[np.ones(128),ast**2,ds**2,G[:,0]-G[:,2],G[:,1]-G[:,2]],
}
for name,X in features.items():
    Dr=D-X@np.linalg.lstsq(X,D,rcond=None)[0]
    mr=m-X@np.linalg.lstsq(X,m,rcond=None)[0]
    c=np.linalg.lstsq(Dr,mr,rcond=None)[0]
    delta=Dr@c
    print(name,"contrast coefficients",c,"m std before/after",m.std(),(m-delta).std(),"delta range",delta.min(),delta.max(),"delta norm",np.linalg.norm(delta)*np.sqrt(128))
    print("delta correlations m,ast,ds",np.corrcoef(np.stack([delta,m,ast,ds]))[0,1:])
    print("removed fc1-bias slope",np.dot(delta,b-b.mean())/(delta@delta))
print("incoming variance vs donor variance corr",np.corrcoef(ast**2,ds**2)[0,1])
print("output row quantiles",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B @ rowmean",B@m)
print("Output row means on low/high incoming-norm columns:")
for lo,hi in [(0,.055),(.055,.062),(.062,.067),(.067,1)]:
    mask=(ast>=lo)&(ast<hi)
    print(lo,hi,mask.sum(),B[:,mask].mean(1))
print("Within-group contrast squared norms before/after row-centering:")
for g in groups:
    F=B[g]
    H=F-F.mean(0)
    Hc=H-H.mean(1)[:,None]
    print(g,np.linalg.norm(H,axis=1),np.linalg.norm(Hc,axis=1))
np.savez("/work/drift_estimates.npz", **{
    name: (D-X@np.linalg.lstsq(X,D,rcond=None)[0]) @ np.linalg.lstsq(
        D-X@np.linalg.lstsq(X,D,rcond=None)[0],
        m-X@np.linalg.lstsq(X,m,rcond=None)[0], rcond=None)[0]
    for name,X in features.items()
})
