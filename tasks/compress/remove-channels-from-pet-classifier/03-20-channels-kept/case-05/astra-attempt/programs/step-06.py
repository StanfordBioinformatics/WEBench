# WHY: Optimize compressed weights using only the verified tensor reconstruction objective.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_compressor import TensorCompressor
tc=TensorCompressor()
bounds=[(None,None)]*2560+[(-2.0,2.0)]*20
starts={"pair":np.load("/work/init_pair.npy")}
_,_,vh=np.linalg.svd(tc.T[1]@tc.D,full_matrices=False)
E=vh[:20].copy()
for j in range(20):
    lin=tc.T[1]@tc.D@E[j]
    quad=tc.T[2]@((tc.D@E[j])**2)
    if lin@quad<0:E[j]*=-1
starts["svd20"]=np.r_[E.ravel(),np.full(20,.8)]
for name,x in starts.items():
    start=time.time()
    print(name,"initial",tc.objective(x)[0],flush=True)
    res=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":700,"maxcor":25,"ftol":1e-11,"gtol":2e-6,"maxls":30})
    np.save("/work/opt_"+name+".npy",res.x)
    info=tc.save(res.x,"/work/candidate_"+name+".npz")
    print(name,"result",res.fun,"iterations",res.nit,"evaluations",res.nfev,
          "seconds",time.time()-start,"status",res.message,flush=True)
    print("loss by tensor order",np.round(info[1],5),"fc1/conv norms",info[2:],flush=True)
    print("thresholds",np.round(res.x[2560:],3),flush=True)
