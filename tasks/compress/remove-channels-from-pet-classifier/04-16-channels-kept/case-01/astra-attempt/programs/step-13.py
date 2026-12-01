# WHY: Finalise the weight-only optimum and verify the submission's numerical constraints.
import sys, time, hashlib, numpy as np
sys.path.insert(0,'/work')
from tensor_multiscale import MultiScaleCompressor
from scipy.optimize import minimize
M=MultiScaleCompressor()
x=np.load('/work/best_multiscale_final.npz')['x']
initial=M.evaluate(x,False)
start=time.time()
r=minimize(M.evaluate,x,jac=True,method='L-BFGS-B',
           bounds=[(None,None)]*2048+[(-2.,8.)]*16,
           options={'maxiter':500,'maxcor':35,'ftol':2e-12,'gtol':1e-7,'maxls':30})
if r.fun<initial:
    x=r.x
loss,arrays,info=M.evaluate(x,details=True)
np.savez('/work/best_multiscale_final.npz',x=x,loss=loss)
expected={'conv6_w':(16,128,7,1),'conv6_b':(16,),
          'fc1_w':(128,16),'fc1_b':(128,)}
for name,shape in expected.items():
    a=np.asarray(arrays[name],dtype=np.float64)
    assert a.shape==shape and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    arrays[name]=a
    print(name,'shape',a.shape,'dtype',a.dtype,'max absolute entry',np.max(np.abs(a)))
np.savez('/work/answer.npz',**arrays)
print('final weight-only objective',loss)
print('final unregularized tensor residual',info['residual'])
print('refinement iterations',r.nit,'seconds',round(time.time()-start,2),'status',r.message)
print('array keys',list(np.load('/work/answer.npz').keys()))
print('file SHA256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
