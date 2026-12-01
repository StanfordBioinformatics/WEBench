# WHY: Measure parameter-only bias/DC alignments, including least squares between weight tensors, not behavior.
import numpy as np
from scipy.optimize import lsq_linear
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res']
P=P-P.mean(0)
P=P/np.linalg.norm(P,axis=1,keepdims=True)
C=D['C3'];b=W['conv3_b']
dirs={'uniform':np.ones(64),
      'conv2_bias':W['conv2_b'],
      'positive_conv2_bias':np.maximum(W['conv2_b'],0),
      'conv2_norm':np.linalg.norm(W['conv2_w'].reshape(64,-1),axis=1)}
for n,v in dirs.items():
    v=v/np.mean(np.abs(v))
    print(n,'projected DC',np.round(P@C@v,3))
for mean in (.2,.4,.6,.8,1.0):
    s=P@(b+mean*C@np.ones(64))
    print('bias plus scaled DC',mean,np.round(s,3),'lowest',np.argsort(s)[:6])
print('Raw bias path',np.round(P@b,3))
for reg in (1.,5.,20.,100.):
    fit=lsq_linear(np.vstack([C,np.sqrt(reg)*np.eye(64)]),
                   np.r_[-b, np.full(64,.4*np.sqrt(reg))],bounds=(.1,1.))
    v=fit.x
    r=C@v+b
    s=P@r
    print('tensor-LS',reg,'mu range',v.min(),v.max(),'residual',np.linalg.norm(r),
          'score',np.round(s,3),'lowest',np.argsort(s)[:6])
print('conv2 bias correlation with norms',
      np.corrcoef(W['conv2_b'],np.linalg.norm(W['conv2_w'].reshape(64,-1),axis=1))[0,1])
