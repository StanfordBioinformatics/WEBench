# WHY: Prepare BN-calibrated weight coordinates and measure parameter-tensor energies for a data-free factorization.
import numpy as np
D=np.load("/work/base.npz")
W0=np.load("/work/source_weights.npz")
A,F,C=D["A"],D["F"],D["C"]
gamma=W0["bn6_gamma"]
beta=W0["bn6_beta"]
norm=np.linalg.norm(A,axis=1)
U,s,Vh=np.linalg.svd(A/norm[:,None],full_matrices=False)
Q=U*s
S=F*gamma[None,:]
# Q has unit-length rows; R maps these abstract filter coordinates back to actual standardized convolution weights.
K=A/gamma[:,None]
R=np.linalg.solve(Q,K)
d=(D["b"]-beta)/gamma
r_bias=np.linalg.solve(Q,d)
bn_offset=beta/gamma
C0=C-C.mean(axis=0,keepdims=True)
importance=np.sqrt(np.sum(C0*C0,axis=0))
importance/=np.sqrt(np.mean(importance**2))
# A diagonal downstream metric avoids assuming an fc1 activation pattern.
S_metric=importance[:,None]*S
Gram=Q@Q.T
O=S_metric.T@S_metric
print("fc2 row importance range",np.quantile(importance,[0,.1,.5,.9,1]))
print("normalized BN6 offsets",np.quantile(bn_offset,[0,.1,.5,.9,1]))
for p in (1,2,4,6):
    gram_p=Gram**p
    energy=np.sum(O*gram_p)
    out_gram=S_metric@gram_p@S_metric.T
    ev=np.linalg.eigvalsh(out_gram)[::-1]
    print("moment",p,"squared norm",energy,"out energy 8/12/24", [ev[:k].sum()/ev.sum() for k in (8,12,24)])
print("coordinate reconstruction relative errors",
      np.linalg.norm(Q@R-K)/np.linalg.norm(K),
      np.linalg.norm(Q@r_bias-d)/np.linalg.norm(d))
np.savez("/work/moments.npz",Q=Q,S=S,S_metric=S_metric,importance=importance,
         R=R,r_bias=r_bias,bn_offset=bn_offset,gamma=gamma,beta=beta)
