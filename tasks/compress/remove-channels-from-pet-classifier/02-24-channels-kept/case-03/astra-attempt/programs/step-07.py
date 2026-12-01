# WHY: Produce refined candidates using an explicitly weight-only objective, with higher tensor orders and a BN-informed metric.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
text=open("/work/tensor_compress.py").read()
text=text.replace('K=sum(metrics[n] for n in ["raw","chain","dc","dcchain"])/4',
'''Kold=sum(metrics[n] for n in ["raw","chain","dc","dcchain"])/4
K=0.5*Kold+0.5*np.load("/work/bn_weight_metric.npz")["K"]''')
text=text.replace('J=F2.T@F2','F2=F2-F2.mean(axis=0,keepdims=True)\nJ=F2.T@F2')
text=text.replace('degree=8','degree=16')
# Discard the old executable driver, keeping reusable weight-algebra functions.
text=text[:text.index('if __name__=="__main__":')]
open("/work/final_factorization.py","w").write(text)
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
import final_factorization as T
import tensor_compress as Old
bounds=[(None,None)]*(24*128)+[(-0.6,0.45)]*24
oldx=np.load("/work/best_tensor_parameters.npy")
_,oldV,oldt,_=Old.objective(oldx,True,True)
oldR=oldV@Old.Ui
warm=oldR@T.U
warm/=np.linalg.norm(warm,axis=1,keepdims=True)
results=[]
for seed in range(24):
    if seed==0:
        x=np.r_[warm.ravel(),oldt]
    else:
        x=np.r_[T.initialize(seed).ravel(),np.full(24,T.t0)]
    ts=time.time()
    opt=minimize(lambda z:T.objective(z,True),x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":900,"ftol":1e-12,"gtol":8e-8,"maxcor":25})
    loss,R=T.export(opt.x,f"/work/refined_{seed}.npz",True)
    np.save(f"/work/refined_{seed}_parameters.npy",opt.x)
    results.append((loss,seed))
    _,_,t,_=T.objective(opt.x,True,True)
    print(seed,round(loss,9),"iters",opt.nit,"threshold range",np.round([t.min(),np.median(t),t.max()],3),
          "seconds",round(time.time()-ts,2))
loss,seed=min(results)
x=np.load(f"/work/refined_{seed}_parameters.npy")
np.save("/work/refined_best_parameters.npy",x)
T.export(x,"/work/answer.npz",True)
loss,V,t,H=T.objective(x,True,True)
R=V@T.Ui
print("selected seed",seed,"weight objective",loss)
print("threshold quantiles",np.percentile(t,[0,10,25,50,75,90,100]))
print("nearest source cosine",np.percentile((T.U@V.T).max(0),[0,25,50,75,100]))
print("source-combination max / norm",np.abs(R).max(),np.linalg.norm(R))
A=np.load("/work/answer.npz")
print("bias adjustment norm/max",np.linalg.norm(A["fc1_b"]-T.D["fc1_b"]),np.max(np.abs(A["fc1_b"]-T.D["fc1_b"])))
for n in A.files:
    print(n,A[n].shape,A[n].dtype,"maxabs",np.abs(A[n]).max())
