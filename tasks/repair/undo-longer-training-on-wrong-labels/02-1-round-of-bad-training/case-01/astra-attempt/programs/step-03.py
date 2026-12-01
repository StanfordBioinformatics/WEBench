# WHY: Measure weight-only contrast correlations and output-tail shifts to size an analytic correction.
import numpy as np
from scipy.special import expit
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']; d=w['fc2_b']
S=np.array([1,2,5,6,7,10]); K=[3,4,8,9]
groups=[(0,[5,7,10]),(11,[1,2,6])]
np.set_printoptions(precision=5,suppress=True,linewidth=180,threshold=10000)
print("A rowmean correlation with each output row")
print(np.corrcoef(np.r_[A.mean(1)[None,:],B])[0,1:])
B0=B.copy()
for s in S:
    B0[s]+=0.04*expit((B[s]+0.08)/0.05)
for r,ss in groups:
    B0[r]-=0.04*expit((B0[ss].mean(0)+0.04)/0.04)
print("Tentative corrected row means",B0.mean(1))
print("Tentative corrected upper quantiles",np.quantile(B0,[.5,.9,.95],axis=1).T)
for name,C in [('source',B),('tail-model',B0)]:
    contrasts=np.stack([C[r]-C[ss].mean(0) for r,ss in groups],axis=1)
    contrasts-=contrasts.mean(0)
    m=A.mean(1)
    coef=np.linalg.lstsq(np.c_[np.ones(128),contrasts],m,rcond=None)[0]
    drift=contrasts@coef[1:]
    print(name,"contrasts norm",np.linalg.norm(contrasts,axis=0))
    print(name,"mean-row weight contrast coefficients",coef)
    print(name,"drift std, residual std, drift minmax",drift.std(),(m-drift).std(),drift.min(),drift.max())
    print(name,"bias contrast coefficients",np.linalg.lstsq(np.c_[np.ones(128),contrasts],b,rcond=None)[0])
    print(name,"component correlations",np.corrcoef(np.c_[m,contrasts].T))
print("B source positive-tail offsets from unaffected average:")
for q in [.5,.7,.8,.9,.95,.98]:
    v=np.quantile(B,q,axis=1)
    print(q,v[K].mean()-v[S], "mean",np.mean(v[K])-np.mean(v[S]))
print("Per-hidden-neuron record: id, A mean, A std, bias, 12 output weights")
for j in range(128):
    print(j, np.round(np.r_[A[j].mean(),A[j].std(),b[j],B[:,j]],4))
