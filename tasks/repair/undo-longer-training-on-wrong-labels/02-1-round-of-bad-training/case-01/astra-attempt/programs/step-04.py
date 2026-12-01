# WHY: Fit only weight-to-weight statistical relations for an Adam-drift model; no inputs, activations, logits, or scores are used.
import numpy as np
from scipy.special import expit
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; B=w['fc2_w']; b=w['fc1_b']
S=[1,2,5,6,7,10]; K=[3,4,8,9]
groups=[(0,[5,7,10]),(11,[1,2,6])]
# Predeclared monotone output-weight reversal approximating suppressed positive-gradient Adam updates.
C=B.copy()
C[S]+=np.maximum(0,0.031+0.16*B[S])
for r,_ in groups:
    C[r]+=np.minimum(0,-0.026+0.21*B[r])
m=A.mean(1); n=len(m)
baselines={
    'intercept': np.ones((n,1)),
    'size': np.c_[np.ones(n),A.std(1),np.linalg.norm(C,axis=0)],
    'size-and-groups':np.c_[np.ones(n),A.std(1),np.linalg.norm(C,axis=0),
                          C[[0,5,7,10]].mean(0),C[[1,2,6,11]].mean(0),C[K].mean(0)]
}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Output reconstruction row summaries [mean,std,.1,.9]:")
print(np.c_[C.mean(1),C.std(1),np.quantile(C,.1,axis=1),np.quantile(C,.9,axis=1)])
models={}
models['linear']=np.stack([C[r]-C[ss].mean(0) for r,ss in groups],axis=1)
for offset in [0,.04,.08]:
    for width in [.04,.08]:
        models[f'gated_{offset}_{width}']=np.stack(
            [((C[r]-C[ss])*expit((C[ss]+offset)/width)).mean(0) for r,ss in groups],axis=1)
for nm,D in models.items():
    D=D-D.mean(0)
    for bn,X in baselines.items():
        Z=np.c_[X,D]
        coef=np.linalg.lstsq(Z,m,rcond=None)[0]
        resid=m-Z@coef
        # Leave-one-hidden-coordinate-out error of this purely weight-statistical fit.
        hat=np.sum(Z*np.linalg.pinv(Z).T,axis=1)
        loo=np.sqrt(np.mean((resid/(1-hat))**2))
        delta=D@coef[-2:]
        print(nm,bn,"coef",coef[-2:],"drift std",delta.std(),"resid std",resid.std(),"LOO RMS",loo)
print("Linear contrast subspace projection to preserve unaffected output weight directions")
D=models['linear']; D-=D.mean(0)
Q=np.linalg.qr(np.c_[np.ones(n),C[K].T])[0]
Dp=D-Q@(Q.T@D)
coef=np.linalg.lstsq(D,m-m.mean(),rcond=None)[0]
drift=D@coef
print("projection retained norm",np.linalg.norm(Dp)/np.linalg.norm(D))
print("correlation drift with unaffected rows",np.corrcoef(np.r_[drift[None],C[K]])[0,1:])
print("generic A std vs mean correlation",np.corrcoef(A.std(1),m)[0,1])
np.savez('/work/statistical_reconstruction.npz', C=C, m=m)
