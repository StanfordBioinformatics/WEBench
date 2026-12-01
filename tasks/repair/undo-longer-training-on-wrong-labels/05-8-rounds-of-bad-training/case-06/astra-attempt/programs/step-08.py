# WHY: Calibrate shrinkage using known weight rows subjected to analytic weight
# perturbations. There are no photographs, input examples, activations, or logits.
import numpy as np
from scipy.special import log_ndtr
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; B=z['fc2_w']
K=np.array([4,5,9,11]); S=np.array([0,3,6,7,8,10])
model=np.load('/work/reconstructed_head_em.npz')
H=model['B']; inferred_D=H[S]-B[S]
u,sv,v=np.linalg.svd(A,full_matrices=False)
qq=np.linalg.qr(np.c_[np.ones(128)/np.sqrt(128),u[:,:12]])[0]
Q=qq[:,1:]
mu=float(model['mu']); sigma=float(model['sigma']); ridge=float(model['ridge'])
truth=np.repeat(B[K],len(S),axis=0)
Y=truth-np.tile(inferred_D,(len(K),1))
m=mu-Y.mean(1)
assert (m>0).all()
coef=(Y-mu)@Q/(1+ridge)
q=np.ones(128)
for it in range(500):
    pred=mu+coef@Q.T
    scales=np.maximum(m[:,None]*q[None,:],1e-6)
    loc=pred-sigma*sigma/scales
    t=(loc-Y)/sigma
    mills=np.exp(-.5*t*t-.5*np.log(2*np.pi)-log_ndtr(t))
    rec=loc+sigma*mills
    cc=(rec-mu)@Q/(1+ridge)
    # Same prior-to-row ratio as the original six-row model.
    qn=(np.sum((rec-Y)/m[:,None],axis=0)+16)/(len(Y)+16)
    qn=np.clip(qn,.1,12); qn/=qn.mean()
    err=max(abs(cc-coef).max(),abs(qn-q).max())
    coef=.5*(coef+cc); q=.5*(q+qn)
    if err<1e-9:break
r=rec-mu; t=truth-mu
scale=float(np.sum(r*t)/np.sum(r*r))
scale_composition=float(np.sum((r@A)*(t@A))/np.sum((r@A)**2))
print('synthetic weight reconstruction iterations',it)
print('weight-calibrated gain',scale,'composition-calibrated gain',scale_composition)
print('weight RMSE before repair:',np.sqrt(np.mean((Y-truth)**2)))
print('weight RMSE reconstruction:',np.sqrt(np.mean((rec-truth)**2)))
print('weight RMSE calibrated:',np.sqrt(np.mean((mu+scale*r-truth)**2)))
print('per anchor gains:')
for j in range(4):
    rr=r[j*6:(j+1)*6];tt=t[j*6:(j+1)*6]
    print(int(K[j]),np.sum(rr*tt)/np.sum(rr*rr),
          np.sum((rr@A)*(tt@A))/np.sum((rr@A)**2),
          'RMSE',np.sqrt(np.mean((rr-tt)**2)))
np.savez('/work/weight_calibration.npz',scale=scale,scale_composition=scale_composition,
         truth=truth,reconstruction=rec,corrupted=Y)
