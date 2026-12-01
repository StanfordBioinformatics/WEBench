# WHY: Inspect the first-layer bias/DC equation and final-head coefficient statistics before fixing the construction formulas.
import sys, numpy as np
sys.path.insert(0,'/work')
from weight_design import *
W=np.load('/work/source_weights.npz'); S=setups()
a=W['conv1_w'].reshape(32,3,-1)
A=a@S[1]['ds']
M=np.concatenate([-A,np.ones((32,1))],axis=1)
fit=np.linalg.lstsq(M,W['conv1_b'],rcond=None)[0]
res=W['conv1_b']-M@fit
print('First-layer color-centering coefficients and shared offset:',np.round(fit,5))
print('Bias residual RMS:',float(np.sqrt(np.mean(res*res))))
print('Bias residual range:',np.round([res.min(),res.max()],4))
cent,off,prior=infer_centers(W,S)
print('Center priors:',prior)
c6=float(prior[5])
A=W['fc1_w']
score=(A.sum(1)+W['fc1_b']/c6)/np.linalg.norm(A,axis=1)
gate=np.clip(.5+score,0,1)
print('Head signed-mass gate: zeros / partial / ones',
      (int(np.sum(gate==0)),int(np.sum((gate>0)&(gate<1))),int(np.sum(gate==1))))
B=W['fc2_w']-W['fc2_w'].mean(0,keepdims=True)
F=(B*gate[None,:])@A
print('Folded centered head singular values:',np.round(np.linalg.svd(F,compute_uv=False),4))
np.savez('/work/fixed_head_and_color.npz',color=fit[:3],color_offset=fit[3],
         gate=gate,fc_w=F*c6,fc_b=B@(gate*W['fc1_b'])+W['fc2_b']-W['fc2_b'].mean(),
         c6=np.array(c6))
