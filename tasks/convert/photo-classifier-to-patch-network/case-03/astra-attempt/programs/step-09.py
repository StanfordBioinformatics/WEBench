# WHY: Enforce the residual ReLU's mean inequality in a least-squares problem
# involving only source weight and bias tensors, then rerun the moment formulas.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
w=np.load('/work/source_weights.npz')
t=dict(np.load('/work/centers_refined.npz'))
A4=t['A4']; A5=t['A5']; lam=.25
H=np.zeros((192,192))
H[:96,:96]=A4.T@A4+lam**2*np.eye(96)
H[96:,96:]=A5.T@A5+lam**2*np.eye(96)
q=np.r_[A4.T@(w['conv4_b']+.0705)-lam**2*np.full(96,.8),
         A5.T@(w['conv5_b']+.063)-lam**2*np.full(96,.8)]
C=np.c_[-(np.eye(96)+A4),np.eye(96)]
x0=np.r_[t['c3'],t['c4']]
result=minimize(lambda x:.5*x@H@x+q@x,x0,jac=lambda x:H@x+q,
                constraints=[LinearConstraint(C,w['conv4_b']+.02,np.inf)],
                bounds=Bounds(.03,2.5),method='SLSQP',
                options={'ftol':1e-12,'maxiter':500})
assert result.success, result.message
t['c3']=result.x[:96];t['c4']=result.x[96:]
t['beta4']=A4@t['c3']+w['conv4_b']
t['beta5']=A5@t['c4']+w['conv5_b']
print("Center repair RMS",np.sqrt(np.mean((result.x-x0)**2)))
print("Minimum residual-block center margin",np.min(t['c4']-t['c3']-t['beta4']))
np.savez('/work/centers_refined.npz',**t)
exec(compile(open('/work/moment_parameters.py').read(),'/work/moment_parameters.py','exec'))
