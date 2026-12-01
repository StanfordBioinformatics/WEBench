# WHY: Measure bottleneck reconstruction and class-sensitive products of weights only.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,numpy as np
sys.path.insert(0,'/work')
from weight_design import *
Z=np.load('/work/source_weights.npz')
L=np.load('/work/late_weight_factors.npz')
A=np.load('/work/answer.npz')
M=np.concatenate([L['V'],L['bias_local'][:,None]],1)
U=np.concatenate([A['c4_w'][:,:,0,0],A['c4_b'][:,None]],1)
P=L['P5']
s=np.linalg.svd(M,compute_uv=False)
print('c4 augmented weight rank energy',
      [(r,float(np.sum(s[:r]**2)/np.sum(s*s))) for r in [4,8,12,16,24,32]])
print('cone expansion quantiles',
      np.quantile(P@np.linalg.norm(U,axis=1)/np.maximum(np.linalg.norm(P@U,axis=1),1e-12),
                  [0,.25,.5,.75,1]))
F2=Z['fc2_w']-Z['fc2_w'].mean(0,keepdims=True)
# An algebraic class-direction proxy; not a network Jacobian evaluated at an input.
J=F2@Z['fc1_w']@np.diag(L['a6'])@Z['conv6_w'].sum((2,3))
J-=J.mean(0,keepdims=True)
jimp=np.linalg.norm(J,axis=0)
print('class-product importance quantiles',np.quantile(jimp,[0,.1,.25,.5,.75,.9,1]))
print('relative class-product coefficient residual',
      np.linalg.norm(J@(M-P@U))/np.linalg.norm(J@M))
np.save('/work/class_weight_directions.npy',J)
