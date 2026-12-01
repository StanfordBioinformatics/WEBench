# WHY: Construct a weight-only constrained reconstruction of suppressed output rows.
# The objective uses supplied weight matrices, not examples, activations, or logits.
import numpy as np
from scipy.optimize import minimize
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; B=z['fc2_w']; b=z['fc2_b']
S=np.array([0,3,6,7,8,10]); K=np.array([4,5,9,11])
u,sv,v=np.linalg.svd(A,full_matrices=False)
Q=u[:,:12]
P=Q@Q.T
mu=float(B[K].mean())
# Ratio of residual-noise to signal variances, measured on the unaffected rows.
C=B[K]-mu
signal=np.mean(np.sum((C@Q)**2,axis=1))/12
noise=np.mean(np.sum((C-C@P)**2,axis=1))/(128-12)
ridge=float(np.clip(noise/signal,0.025,0.2))
M=np.eye(128)-(1-ridge)*P
print('anchor mean:',mu,'signal/noise variance:',signal,noise,'ridge:',ridge)
out=B.copy()
for j in S:
    budget=128*(mu-B[j].mean())
    def fun(d):
        x=B[j]+d-mu
        return .5*x@M@x, M@x
    res=minimize(fun,np.full(128,budget/128),jac=True,
        bounds=[(0,None)]*128,
        constraints=[{'type':'eq','fun':lambda d,bb=budget:d.sum()-bb,
                      'jac':lambda d:np.ones(128)}],
        method='SLSQP',options={'ftol':1e-11,'maxiter':350})
    out[j]=B[j]+res.x
    print(j,res.success,'correction mean/max',res.x.mean(),res.x.max(),
          'unchanged',sum(res.x<1e-6))
# Equalize receiver means, then restore their within-group weight contrast.
for t,ss in [(1,[0,3,6]),(2,[7,8,10])]:
    cur=B[t]+mu-B[t].mean()
    m=out[ss].mean(0)
    desired=np.sqrt(2*np.mean(np.sum((out[ss]-m)**2,axis=1)))
    factor=float(np.clip(desired/np.linalg.norm(cur-m),1,2))
    out[t]=m+factor*(cur-m)
    print('receiver',t,'contrast amplification',factor)
np.savez('/work/reconstructed_head_qp.npz',B=out,mu=mu,ridge=ridge)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('reconstructed row means:',out.mean(1))
print('reconstructed row norms:',np.linalg.norm(out,axis=1))
print('reconstructed row min/max:',np.c_[out.min(1),out.max(1)])
print('reconstructed composition norms:',np.linalg.norm(out@A,axis=1))
print('correction row norms:',np.linalg.norm(out-B,axis=1))
print('reconstructed row cosine:\n',out@out.T/np.outer(np.linalg.norm(out,axis=1),np.linalg.norm(out,axis=1)))
print('largest suppressed neuron reconstructed profiles')
for i in np.argsort(B[S].mean(0))[:12]:
    print(i,out[:,i])
# Missing-label subspace geometry, with surviving readout directions projected out.
live=np.array([1,2,4,5,9,11])
pl=np.linalg.qr(B[live].T)[0]
R=(np.eye(128)-pl@pl.T)@A
ur,sr,vr=np.linalg.svd(R,full_matrices=False)
print('surviving-readout-orthogonal A singular values:',sr[:15])
