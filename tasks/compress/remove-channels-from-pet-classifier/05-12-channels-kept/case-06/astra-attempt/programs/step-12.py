# WHY: Seek a better minimum of the already-fixed algebraic tensor objective, using parameter-space starts only.
import sys,numpy as np,time
sys.path.insert(0,'/work')
from tensor_upstream import TensorFactorizer
from scipy.optimize import minimize
f=TensorFactorizer()
zb=np.load('/work/upstream_best.npy')
best=(f.objective(zb)[0],'previous',zb)
starts=[]
for seed in [319,701,1103,1913,2719,4507]:
    starts.append((str(seed),f.initial(seed)))
rng=np.random.default_rng(659)
for i in range(3):
    z=zb.copy()
    z[:-12]+=0.12*rng.normal(size=12*128)/np.sqrt(128)
    z[-12:]+=0.12*rng.normal(size=12)
    starts.append((f'local{i}',z))
for name,z in starts:
    start=time.time()
    res=minimize(f.objective,z,jac=True,method='L-BFGS-B',
                 bounds=[(None,None)]*(12*128)+[(-1.,6.)]*12,
                 options={'maxiter':650,'maxcor':30,'ftol':3e-11,'gtol':4e-6,'maxls':30})
    print(name,'loss',round(res.fun,8),'iterations',res.nit,'seconds',round(time.time()-start,2))
    np.save(f'/work/refined_{name}.npy',res.x)
    if res.fun<best[0]:
        best=(res.fun,name,res.x)
np.save('/work/final_parameters.npy',best[2])
f.export(best[2],'/work/answer.npz')
val,v,t,L,errors=f.objective(best[2],detail=True)
print('FINAL_WEIGHT_AUDIT: chosen start',best[1],'objective',val)
print('FINAL_WEIGHT_AUDIT: tensor and trace errors',np.round(errors,7))
print('FINAL_WEIGHT_AUDIT: thresholds',np.round(t,6))
print('FINAL_WEIGHT_AUDIT: target norm sum',f.const.sum()+f.trace_target@f.trace_target)
A=np.load('/work/answer.npz')
expected={'conv6_w':(12,128,7,1),'conv6_b':(12,),'fc1_w':(128,12),'fc1_b':(128,)}
assert set(A.files)==set(expected)
for k,shape in expected.items():
    assert A[k].shape==shape and A[k].dtype==np.float64
    assert np.all(np.isfinite(A[k])) and np.abs(A[k]).max()<=1e6
    print('FINAL_WEIGHT_AUDIT:',k,A[k].shape,A[k].dtype,'max magnitude',np.abs(A[k]).max())
