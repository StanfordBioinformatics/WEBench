# WHY: Complete the pooled, regularized weight-tensor factorization without evaluating a network.
from pathlib import Path
code=r'''
import numpy as np
from tensor_compress import TensorDecomposition

class PooledDecomposition(TensorDecomposition):
    def __init__(self):
        super().__init__(setup="/work/tensor_setup_pooled.npz")
        z=np.load("/work/tensor_setup_pooled.npz")
        self.M=z["M"]
        self.local=self.local.copy()
        L=(self.E*self.ct[0][None,:])@self.U
        self.local[0]=np.sum((L@self.M)*L)
        self.const=float(self.rho@self.local)

    def calc(self,x,detail=False):
        X=x[:-16].reshape(16,128); t=x[-16:]
        norm=np.linalg.norm(X,axis=1)
        V=X/norm[:,None]
        cs,ds=self.coefficients(t)
        vv=V@V.T; vu=V@self.U.T
        vvm=(V@self.M)@V.T
        vum=(V@self.M)@self.U.T
        ss=np.zeros((16,16)); st=np.zeros((16,128))
        powers=[]
        for m in range(self.degree):
            pss=vvm if m==0 else vv**(m+1)
            pst=vum if m==0 else vu**(m+1)
            powers.append((pss,pst))
            ss+=self.rho[m]*np.outer(cs[m],cs[m])*pss
            st+=self.rho[m]*np.outer(cs[m],self.ct[m])*pst
        Q=self.E@st.T
        A=np.linalg.solve(ss+self.ridge*np.eye(16),Q.T).T
        loss=self.const-np.sum(A*Q)
        aa=A.T@A; ae=A.T@self.E
        dV=np.zeros_like(V); dt=np.zeros(16); residuals=[]
        for m,(pss,pst) in enumerate(powers):
            r=self.rho[m]
            if m==0:
                dss=r*aa*np.outer(cs[m],cs[m])
                dst=-2*r*ae*np.outer(cs[m],self.ct[m])
                dV+=(2*dss@V+dst@self.U)@self.M
            else:
                dss=r*(m+1)*aa*np.outer(cs[m],cs[m])*(vv**m)
                dst=-2*r*(m+1)*ae*np.outer(cs[m],self.ct[m])*(vu**m)
                dV+=2*dss@V+dst@self.U
            dt+=2*r*ds[m]*((aa*pss)@cs[m]-(ae*pst)@self.ct[m])
            if detail:
                residuals.append(self.local[m]+np.sum(aa*np.outer(cs[m],cs[m])*pss)
                    -2*np.sum(ae*np.outer(cs[m],self.ct[m])*pst))
        dX=(dV-(dV*V).sum(1)[:,None]*V)/norm[:,None]
        grad=np.r_[dX.ravel(),dt]/self.const
        if detail:
            return dict(loss=loss/self.const,V=V,t=t,A=A,
                        residuals=np.array(residuals),norms=norm,
                        gram_eig=np.linalg.eigvalsh(ss))
        return loss/self.const,grad
'''
Path("/work/pooled_compress.py").write_text(code)
import sys, numpy as np, time
sys.path.insert(0,"/work")
from pooled_compress import PooledDecomposition
from scipy.optimize import minimize
obj=PooledDecomposition()
selection=np.load("/work/blend_selection.npz")
names=list(selection["names"][:10])
jobs=[(str(n),np.load(f"/work/{n}_params.npy")) for n in names]
jobs += [(f"fresh_mixed{i}",obj.initial("mixed",i+20)) for i in range(4)]
x=jobs[0][1]
val,grad=obj.calc(x)
rng=np.random.default_rng(312)
for _ in range(3):
    v=rng.normal(size=x.size); v/=np.linalg.norm(v); eps=1e-5
    numeric=(obj.calc(x+eps*v)[0]-obj.calc(x-eps*v)[0])/(2*eps)
    print("Pooled weight-objective gradient check",numeric,float(v@grad))
records=[]
for j,(name,x0) in enumerate(jobs):
    res=minimize(obj.calc,x0,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*2048+[(-2.5,5.)]*16,
                 options=dict(maxiter=1600,ftol=2e-13,gtol=5e-8,maxcor=30))
    tag=f"pooled_{j}"
    d=obj.save(res.x,f"/work/{tag}.npz")
    np.save(f"/work/{tag}_params.npy",res.x)
    records.append((float(d["loss"]),tag,name))
    print(tag,"initialisation",name,"weight residual",round(float(d["loss"]),10),
          "iterations",res.nit,flush=True)
records.sort()
best=records[0][1]
d=obj.calc(np.load(f"/work/{best}_params.npy"),True)
print("Best:",records[:5])
print("Best residuals by tensor order:",d["residuals"])
print("Thresholds:",d["t"])
np.savez("/work/pooled_selection.npz",best=np.array(best),
         names=np.array([r[1] for r in records]),losses=np.array([r[0] for r in records]))
