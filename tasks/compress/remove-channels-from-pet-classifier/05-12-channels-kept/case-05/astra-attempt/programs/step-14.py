# WHY: Add exact even-order trace contractions to the weight-tensor objective for scale robustness.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
code=open("/work/bias_opt.py").read()
code=code.replace("class BiasProblem:","class TraceBiasProblem:")
code=code.replace("self.ridge=2e-6",'''self.ridge=2e-6
        self.tau=.5
        self.Ediag=self.E.reshape(8,8,128,128)[np.arange(8),np.arange(8)]
        self.svar=np.einsum("ic,pcd,id->pi",self.U,self.Ediag,self.U)
        self.strace={}
        for degree in [2,4,6]:
            j=degree-1
            self.strace[j]=np.mean(self.svar**(degree//2),axis=0)
            v=self.Target@(self.cs[j]*self.strace[j])
            self.const+=self.tau*np.sum(v*v)''')
code=code.replace("Kcc=(Kcc+Kcc.T)*.5",'''cvar=np.einsum("ic,pcd,id->pi",R,self.Ediag,R)
        ctrace={}
        for degree in [2,4,6]:
            j=degree-1
            ctrace[j]=np.mean(cvar**(degree//2),axis=0)
            a=self.cs[j]*self.strace[j]
            b=cc[j]*ctrace[j]
            db=dc[j]*ctrace[j]
            Ksc+=self.tau*a[:,None]*b[None,:]
            Kcc+=self.tau*b[:,None]*b[None,:]
            tsc+=self.tau*a[:,None]*db[None,:]
            tcc+=self.tau*b[:,None]*db[None,:]
        Kcc=(Kcc+Kcc.T)*.5''')
code=code.replace("g=(g-R*np.sum(g*R,axis=1,keepdims=True))/zn/self.const",'''REdiag=np.matmul(R,self.Ediag)
        for degree in [2,4,6]:
            j=degree-1
            a=self.cs[j]*self.strace[j]
            b=cc[j]*ctrace[j]
            residual=P@b-self.Target@a
            mult=4*self.tau*(degree//2)*cc[j]*(P.T@residual)
            direction=np.mean((cvar**(degree//2-1))[:,:,None]*REdiag,axis=0)
            g+=mult[:,None]*direction
        g=(g-R*np.sum(g*R,axis=1,keepdims=True))/zn/self.const''')
open("/work/trace_opt.py","w").write(code)
from trace_opt import TraceBiasProblem
prob=TraceBiasProblem("/work/tensor_problem_bn.npz")
sol=np.load("/work/bn_svd.npz")
z=np.r_[sol["R"].ravel(),sol["t"]]
f,g=prob.calc(z)
rng=np.random.default_rng(233)
v=rng.normal(size=z.size);v/=np.linalg.norm(v)
ep=1e-5
fd=(prob.calc(z+ep*v)[0]-prob.calc(z-ep*v)[0])/(2*ep)
print("gradient analytic/numerical",g@v,fd)
records=[]
for name in ["12","43","svd"]:
    sol=np.load(f"/work/bn_{name}.npz")
    z=np.r_[sol["R"].ravel(),sol["t"]]
    start=time.time()
    initial=prob.calc(z)[0]
    res=minimize(prob.calc,z,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*1536+[(-1.,4.)]*12,
                 options={"maxiter":1000,"ftol":2e-12,"gtol":5e-8,"maxcor":25,"maxls":35})
    loss,R,t,P,Kcc=prob.calc(res.x,detail=True)
    np.savez(f"/work/trace_{name}.npz",R=R,t=t,P=P,loss=loss,Kcc=Kcc)
    records.append((float(loss),name))
    print(name,"initial",initial,"final",loss,"iterations",res.nit,
          "seconds",round(time.time()-start,1),flush=True)
    print("bias coordinates",np.round(t,3),flush=True)
best=min(records)
open("/work/best_trace_name.txt","w").write(best[1])
print("best by trace-augmented weight objective",best)
