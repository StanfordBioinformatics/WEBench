# WHY: Add explicit tensor-trace penalties, still using only products and functions of weights.
from pathlib import Path
p=Path("/work/robust_compress.py").read_text()
p=p.replace("class RobustWeightCompression:", "class TraceRobustWeightCompression:")
p=p.replace("self.weights=np.r_[1.,np.full(self.orders-1,evenweight)]",
            "self.weights=np.r_[1.,np.full(self.orders-1,evenweight)]\n"
            "        self.traceweights=np.array([0.,2.,0.,.5,0.,0.,0.,0.])")
p=p.replace("K+=self.weights[n-1]*np.outer(self.ac[n-1],self.ac[n-1])*R**n",
            "K+=np.outer(self.ac[n-1],self.ac[n-1])*(self.weights[n-1]*R**n+self.traceweights[n-1])")
p=p.replace("kt+=w*ac*P**n; ks+=w*cc*S**n",
            "kt+=ac*(w*P**n+self.traceweights[n-1]); ks+=cc*(w*S**n+self.traceweights[n-1])")
p=p.replace("gc[n-1]=w*(np.sum(gp*self.ac[n-1,:,None]*P**n,axis=0)\n"
            "                           +2*np.sum(gs*cs[n-1,None,:]*S**n,axis=1))",
            "gc[n-1]=(np.sum(gp*self.ac[n-1,:,None]*(w*P**n+self.traceweights[n-1]),axis=0)\n"
            "                           +2*np.sum(gs*cs[n-1,None,:]*(w*S**n+self.traceweights[n-1]),axis=1))")
Path("/work/trace_compress.py").write_text(p)
import numpy as np,sys,time
sys.path.insert(0,"/work")
from trace_compress import TraceRobustWeightCompression
D=np.load("/work/objective.npz"); G=np.load("/work/geometry.npz")
S=np.load("/work/robust_settings.npz")
obj=TraceRobustWeightCompression([G[str(n)] for n in S["names"]],S["probabilities"],
                                D["H"],D["M"],D["t"])
Z=np.load("/work/final_decomposition.npz")
z=obj.pack(Z["Pmix"],Z["t"])
val,grad=obj.evaluate(z)
rng=np.random.default_rng(431)
for j in range(3):
    dr=rng.normal(size=z.shape); dr/=np.linalg.norm(dr); eps=2e-5
    num=(obj.evaluate(z+eps*dr)[0]-obj.evaluate(z-eps*dr)[0])/(2*eps)
    print("trace gradient check",num,grad@dr,"difference",num-grad@dr)
print("Initial trace-robust objective",val)
best=np.inf
for seed in range(6):
    Z=np.load(f"/work/robust_decomposition_{seed}.npz")
    z=obj.pack(Z["Pmix"],Z["t"])
    result=obj.optimize(z,maxiter=1200)
    det=obj.evaluate(result.x,detail=True)
    print("seed",seed,"trace-robust objective",result.fun,"iterations",result.nit)
    np.savez(f"/work/trace_decomposition_{seed}.npz",z=result.x,**det)
    if result.fun<best:
        best=result.fun
        np.savez("/work/selected_decomposition.npz",z=result.x,seed=seed,**det)
Z=np.load("/work/selected_decomposition.npz")
print("Selected",Z["seed"],"objective",Z["objective"])
print("thresholds",np.round(Z["t"],4))
print("bias correction norm",np.linalg.norm(Z["bias"]))
