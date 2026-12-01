# WHY: Solve cross-tensor bias-cancellation equations and project their residuals onto class weight directions.
# These auxiliary vectors are derived solely from weights; no input or network activation is computed.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz')
A=np.load('/work/maps.npz')['C4']
D=np.load('/work/maps.npz')['D4']
D/=np.linalg.norm(D,axis=1,keepdims=True)
for layer in [2,3,5,6]:
    C=w[f'conv{layer}_w'].sum((2,3)); b=w[f'conv{layer}_b']
    u=np.linalg.lstsq(C,-b,rcond=None)[0]
    print('layer',layer,'aux vector quantiles',np.round(np.quantile(u,[0,.1,.5,.9,1]),3),
          'residual rms',np.sqrt(np.mean((C@u+b)**2)))
C=w['conv5_w'].sum((2,3)); b=w['conv5_b']
aux={}
for ridge in [0.0,0.03,0.1,0.3,1.0]:
    u=np.linalg.solve(C.T@C+ridge*np.eye(96),-C.T@b+ridge*np.ones(96))
    aux[str(ridge)]=u
    print('\nridge',ridge,'aux mean/std',np.round([u.mean(),u.std()],3),
          'bias residual rms',round(np.sqrt(np.mean((C@u+b)**2)),3))
    for offset in [0,.1,.2,.3,.4]:
        v=w['conv4_b']+A@(u-offset)
        s=D@v
        print('offset',offset,'scores',np.round(s,3),'lowest',np.argsort(s)[:5])
print('\nconstant-vector bias cancellation:')
for c in [.4,.5,.6,.7,.8,.9,1.0]:
    s=D@(w['conv4_b']+A@np.full(96,c))
    print(c,np.round(s,3),np.argsort(s)[:5])
np.savez('/work/bias_aux.npz',**aux)
