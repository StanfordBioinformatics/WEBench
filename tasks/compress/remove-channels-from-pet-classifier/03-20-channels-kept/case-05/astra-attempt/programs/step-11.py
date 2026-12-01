# WHY: Search additional initializations using only weight-product reconstruction error.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_compressor import TensorCompressor
tc=TensorCompressor(task_metric=True)
_,_,vh=np.linalg.svd(tc.T[1]@tc.D,full_matrices=False)
bounds=[(None,None)]*2560+[(-1.5,4.)]*20
records=[]
for seed in range(12):
    rng=np.random.default_rng(4300+seed)
    if seed<8:
        rot=np.linalg.qr(rng.normal(size=(10,10)))[0]
        E=rot@vh[:10]
        E=np.r_[E,-E]
        t=np.zeros(20)
    else:
        rot=np.linalg.qr(rng.normal(size=(20,20)))[0]
        E=rot@vh[:20]
        t=np.full(20,.8)
    x=np.r_[E.ravel(),t]
    res=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
        options={"maxiter":900,"maxcor":30,"ftol":2e-11,"gtol":5e-6,"maxls":30})
    name="multi_%02d"%seed
    np.save("/work/opt_"+name+".npy",res.x)
    records.append((float(res.fun),name,int(res.nit)))
    print(name,res.fun,res.nit,flush=True)
records.sort()
print("ranked weight-objective results",records)
np.savez("/work/multistart_records.npz",
         loss=np.array([r[0] for r in records]),
         names=np.array([r[1] for r in records]))
