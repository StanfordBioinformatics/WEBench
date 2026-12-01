# WHY: Refine the weight-only decomposition using the fixed downstream weight metric.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np,sys,time
from scipy.optimize import minimize
text=open("/work/tensor_compress.py").read()
text=text.replace('A=N["F"]*gamma[None,:]',
'''OUT=np.load("/work/output_metric.npz")
L=OUT["L"]; Linv=OUT["Linv"]
A=(L@N["F"])*gamma[None,:]''')
text=text.replace('value,B,V,t,terms=calc(x,True)\n    R=',
                  'value,B,V,t,terms=calc(x,True)\n    B=Linv@B\n    R=')
open("/work/tensor_compress_out.py","w").write(text)
sys.path.insert(0,"/work")
import tensor_compress_out as T
bounds=[(None,None)]*(T.k*T.dim)+[(-.7,1.5)]*T.k
starts=[np.load("/work/best_tensor_x.npy")]+[T.init(s) for s in [10,11,12,13,14]]
best=None
start=time.time()
for i,x in enumerate(starts):
    res=minimize(T.calc,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1500,"ftol":1e-12,"gtol":1e-6,"maxcor":30,"maxls":40})
    np.savez(f"/work/out_opt_{i}.npz",x=res.x,loss=res.fun)
    stats=T.save_candidate(res.x,f"/work/out_{i}.npz")
    print("start",i,"iterations",res.nit,"loss",round(res.fun,6),
          "relative",round(stats["relative"],6),"seconds",round(time.time()-start,1))
    print("terms",np.round(stats["terms"],4),"threshold range",np.round(np.quantile(stats["threshold"],[0,.5,1]),3))
    if best is None or res.fun<best[0]:
        best=(res.fun,i)
        np.save("/work/best_out_x.npy",res.x)
print("Best output-sensitive weight objective",best,"tensor norm",T.const)
print("Stats",T.save_candidate(np.load("/work/best_out_x.npy"),"/work/answer.npz"))
