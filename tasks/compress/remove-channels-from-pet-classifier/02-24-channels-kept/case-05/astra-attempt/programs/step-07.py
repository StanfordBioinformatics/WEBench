# WHY: Search initializations only by the declared weight-tensor objective, never by network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, importlib.util, numpy as np
from scipy.optimize import minimize
spec=importlib.util.spec_from_file_location("tc","/work/tensor_compress.py")
tc=importlib.util.module_from_spec(spec); spec.loader.exec_module(tc)
results=[]
for seed in range(1,17):
    x=tc.initialize(seed)
    r=minimize(tc.calc,x,jac=True,method="L-BFGS-B",
               bounds=[(None,None)]*(tc.k*tc.dim)+[(-.8,1.2)]*tc.k,
               options=dict(maxiter=600,ftol=1e-12,gtol=1e-7,maxls=30,maxcor=15))
    info=tc.save(r.x,"tensor_%d"%seed)
    results.append((float(info["loss"]),seed,r.nit))
print("Initialization results (tensor loss, seed, iterations):")
print(sorted(results))
# All candidates use the same algebraic objective and are retained on disk.
a=np.load("/work/tensor_0_factor.npz")
results.append((float(a["loss"]),0,0))
best=min(results)
print("Best unpooled factorization:",best)
np.save("/work/best_unpooled_seed.npy",np.array(best[1],dtype=int))
for name in ["tensor_%d"%best[1]]:
    a=np.load("/work/"+name+".npz")
    s=np.load("/work/tensor_setup.npz")
    mix=np.linalg.lstsq(s["K"].T,a["conv6_w"].reshape(24,-1).T,rcond=None)[0].T
    print(name,"physical filter norms",np.quantile(np.linalg.norm(a["conv6_w"].reshape(24,-1),axis=1),[0,.25,.5,.75,1]))
    print("Source filter-combination coefficients range:",mix.min(),mix.max())
    print("fc1 bias range:",a["fc1_b"].min(),a["fc1_b"].max())
