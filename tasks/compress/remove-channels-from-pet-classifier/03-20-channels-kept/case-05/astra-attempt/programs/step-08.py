# WHY: Add fixed pooling/output weight metrics, then optimize several weight-only starts.
from pathlib import Path
p=Path("/work/tensor_compressor.py").read_text()
p=p.replace("def __init__(self, order=16):","def __init__(self, order=16, task_metric=False):")
p=p.replace('self.F=self.V["fc1_w"].astype(float)',
'''self.Fraw=self.V["fc1_w"].astype(float)
        self.Ginv=np.eye(128)
        self.F=self.Fraw.copy()
        self.pool=np.ones(order)
        if task_metric:
            MM=np.load("/work/objective_metrics.npz")
            self.F=MM["Gsqrt"]@self.Fraw
            self.Ginv=MM["Ginv"]
            self.pool=MM["pool_weights"][:order]''')
p=p.replace('self.coeff=self.M["coeff"][:order+1]',
'''self.lossfact=self.fact*np.r_[1.0,self.pool]
        self.coeff=self.M["coeff"][:order+1]''')
p=p.replace('self.const=sum(self.fact[n]*','self.const=sum(self.lossfact[n]*')
p=p.replace('K=np.diag(tail+self.ridge)','K=np.diag(self.pool[-1]*tail+self.ridge)')
p=p.replace('K+=self.fact[n]*','K+=self.lossfact[n]*')
p=p.replace('H+=self.fact[n]*','H+=self.lossfact[n]*')
p=p.replace('gt=np.diag(BB)*dtail','gt=np.diag(BB)*dtail*self.pool[-1]')
p=p.replace('w=self.fact[n]','w=self.lossfact[n]')
p=p.replace('Rcomb=E@self.Dinv','B=self.Ginv@B\n        Rcomb=E@self.Dinv')
p=p.replace('self.F@self.coeff[0]-B@c[0]','self.Fraw@self.coeff[0]-B@c[0]')
Path("/work/tensor_compressor.py").write_text(p)
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_compressor import TensorCompressor
tc=TensorCompressor(task_metric=True)
bounds=[(None,None)]*2560+[(-1.5,4.0)]*20
_,_,vh=np.linalg.svd(tc.T[1]@tc.D,full_matrices=False)
starts={}
starts["task_pair"]=np.r_[np.r_[vh[:10],-vh[:10]].ravel(),np.zeros(20)]
starts["task_warm"]=np.load("/work/opt_svd20.npy")
rng=np.random.default_rng(951)
rot=np.linalg.qr(rng.normal(size=(10,10)))[0]
E=rot@vh[:10]
starts["task_rotate"]=np.r_[np.r_[E,-E].ravel(),np.zeros(20)]
g=tc.V["bn6_gamma"].astype(float)
t=tc.V["bn6_beta"].astype(float)/g
c,dc,tail,dtail=tc.scalar_coeff(t)
K=np.diag(tc.pool[-1]*tail+tc.ridge)
for n in range(1,tc.N+1):
    K+=tc.lossfact[n]*np.outer(c[n],c[n])*(tc.R**n)
H=(tc.F*g[None,:])@K
KR=K.copy(); HR=H.copy();selected=[]
for j in range(20):
    gain=np.sum(HR**2,axis=0)/np.maximum(np.diag(KR),1e-14)
    gain[selected]=-np.inf
    i=int(np.argmax(gain));selected.append(i)
    v=KR[i].copy();d=KR[i,i];h=HR[:,i].copy()
    HR-=np.outer(h,v)/d
    KR-=np.outer(v,v)/d
starts["task_subset"]=np.r_[tc.D[selected].ravel(),t[selected]]
print("target weighted tensor energy",tc.const,"subset indices",selected,flush=True)
for name,x in starts.items():
    start=time.time()
    res=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
        options={"maxiter":1400,"maxcor":30,"ftol":1e-12,"gtol":2e-6,"maxls":30})
    np.save("/work/opt_"+name+".npy",res.x)
    info=tc.save(res.x,"/work/candidate_"+name+".npz")
    print(name,"loss",res.fun,"relative",res.fun/tc.const,"iterations",res.nit,
          "seconds",time.time()-start,flush=True)
    print("tensor losses",np.round(info[1],4),"fc1/conv norms",info[2:],flush=True)
    print("thresholds",np.round(res.x[2560:],3),flush=True)
