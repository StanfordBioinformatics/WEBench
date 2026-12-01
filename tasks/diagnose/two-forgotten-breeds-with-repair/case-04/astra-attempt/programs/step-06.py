# WHY: Project the anomalous conv5 bias/kernel relation into unchanged class-weight directions.
import numpy as np
z=np.load('/work/original.npz'); d=np.load('/work/weight_diag.npz')
U=z['conv5_w'].reshape(128,-1); s=U.sum(1); b=z['conv5_b']; T=d['T']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("conv5 sums mean/std",s.mean(),s.std(),"bias mean/std",b.mean(),b.std())
print("linear projections: bias, kernel sum, each normalized by class-direction norm")
print(np.c_[T@b,T@s,(T@b)/np.linalg.norm(T,axis=1),(T@s)/np.linalg.norm(T,axis=1)])
for m in [.25,.30,.40,.50,.60,.70,.80,1.0]:
    r=b+m*s
    print("coefficient",m,"residual std",r.std(),"class projection",T@r)
# Fit only healthy-layer style scalar and constant to the conv5 weights.
X=np.c_[s,np.ones(128)]
beta=np.linalg.lstsq(X,-b,rcond=None)[0]
r=b+X@beta
print("scalar and constant fit",beta,"class projections",T@r)
# Compare bias-kernel residual statistics across untouched layers.
for l in [2,3,4,6]:
    u=z[f'conv{l}_w'].reshape(z[f'conv{l}_w'].shape[0],-1); bb=z[f'conv{l}_b']
    ss=u.sum(1)
    x=np.c_[ss,np.ones(len(ss))]
    c=np.linalg.lstsq(x,-bb,rcond=None)[0];rr=bb+x@c
    print("healthy layer",l,"coefficient,constant",c,"resid std",rr.std(),"norm",np.linalg.norm(rr))
# Signed coefficient affinities to allow head-ReLU path uncertainty without evaluating inputs.
F=z['fc2_w']; Fc=F-F.mean(0); A=z['fc1_w']; C=d['C']
for floor in [0.,.25,.5,1.]:
    bb=(Fc*np.where(Fc>0,1.,floor))@A
    tt=bb@C
    for m in [.4,.6,.8]:
        print("head-affinity",floor,"coefficient",m,"class projection",tt@(b+m*s))
