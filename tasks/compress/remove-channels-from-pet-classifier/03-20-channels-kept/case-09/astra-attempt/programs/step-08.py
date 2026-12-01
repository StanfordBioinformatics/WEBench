# WHY: Refine the factorization using spatially weighted tensor products and their algebraic traces, with selection by weights only.
from pathlib import Path
import sys, numpy as np
sys.path.insert(0,"/work")
code=r'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from tensor_factor import TensorFactor, coeff

class RobustTensorFactor(TensorFactor):
    def __init__(self):
        super().__init__(mix=.5,decay=.5,ridge=1e-4,metric=True)
        self.weights=np.load("/work/spatial_geometry.npz")["weights654"]
        self.terms=[(m,m,float(self.weights[m-1])) for m in range(1,7)]
        self.terms += [(2,0,.25),(3,1,.10),(4,0,.05),(5,1,.025),(6,0,.0125)]
        G=self.Bp.T@self.Bp
        self.term_energies=np.array([np.sum(G*np.outer(self.a[:,m-1],self.a[:,m-1])*self.C**q)
                                     for m,q,w in self.terms])
        self.total=sum(w*e for (m,q,w),e in zip(self.terms,self.term_energies))

    def evaluate(self,x,details=False):
        V,t,r=self.unpack(x)
        at,dat=coeff(t)
        D=self.U@V.T; E=V@V.T
        Q=np.zeros((128,20)); H=np.zeros((20,20))
        dQ=np.zeros_like(Q); dH=np.zeros_like(H)
        tdQ=np.zeros_like(Q); tdH=np.zeros_like(H)
        for m,q,w in self.terms:
            j=m-1
            source=self.a[:,j,None]; target=at[None,:,j]
            Q+=w*source*target*D**q
            H+=w*np.outer(at[:,j],at[:,j])*E**q
            if q:
                dQ+=w*q*source*target*D**(q-1)
                dH+=w*q*np.outer(at[:,j],at[:,j])*E**(q-1)
            tdQ+=w*source*dat[None,:,j]*D**q
            tdH+=w*np.outer(dat[:,j],at[:,j])*E**q
        H.flat[::21]+=self.ridge
        ch=cho_factor(H,lower=True,check_finite=False)
        M=self.Bp@Q
        Bc=cho_solve(ch,M.T,check_finite=False).T
        loss=self.total-np.sum(M*Bc)
        cross=self.Bp.T@Bc; same=Bc.T@Bc
        gV=(-2*cross*dQ).T@self.U+2*(same*dH)@V
        gt=-2*np.sum(cross*tdQ,axis=0)+2*np.sum(same*tdH,axis=1)
        gZ=(gV-V*np.sum(gV*V,axis=1,keepdims=True))/np.maximum(r,1e-12)
        grad=np.r_[gZ.ravel(),gt]/self.total
        if details:
            Bout=cho_solve(ch,(self.B@Q).T,check_finite=False).T
            errors=[]
            for (m,q,w),en in zip(self.terms,self.term_energies):
                j=m-1
                er=en-2*np.sum(cross*np.outer(self.a[:,j],at[:,j])*D**q)
                er+=np.sum(same*np.outer(at[:,j],at[:,j])*E**q)
                errors.append(er)
            self.last_term_errors=np.array(errors)
            return V,t,Bout,np.array(errors[:6]),loss/self.total
        return loss/self.total,grad

    def optimize_from(self,x0,maxiter=1500):
        return minimize(self.evaluate,x0,jac=True,method="L-BFGS-B",
                        bounds=[(None,None)]*2560+[(-1.5,3.)]*20,
                        options={"maxiter":maxiter,"maxls":30,"ftol":2e-12,"gtol":1e-8,"maxcor":15})
'''
Path("/work/robust_factor.py").write_text(code)
exec(compile(code,"robust_factor.py","exec"))
fac=RobustTensorFactor()
x=fac.initial(10)
val,gr=fac.evaluate(x)
rng=np.random.default_rng(19); dr=rng.normal(size=x.size); dr/=np.linalg.norm(dr)
eps=1e-5
fd=(fac.evaluate(x+eps*dr)[0]-fac.evaluate(x-eps*dr)[0])/(2*eps)
print("refined objective gradient check",fd,float(gr@dr))
best=(np.inf,None)
records=[]
for seed in range(16):
    x0=np.load(f"/work/factor_seed{seed}.npz")["x"] if seed<4 else fac.initial(seed)
    res=fac.optimize_from(x0,maxiter=1500)
    np.savez(f"/work/robust_factor{seed}.npz",x=res.x,loss=res.fun)
    report=fac.save(res.x,f"/work/robust{seed}.npz")
    records.append((seed,float(res.fun),int(res.nit)))
    print("seed",seed,"objective",res.fun,"iterations",res.nit,
          "linear residual",report["relative_tensor_residuals"][0],
          "second residual",report["relative_tensor_residuals"][1],
          "threshold range",(report["thresholds"].min(),report["thresholds"].max()))
    if res.fun<best[0]: best=(float(res.fun),seed)
np.savez("/work/robust_selection.npz",records=np.array(records),best_seed=best[1])
print("selected by weight objective",best)
x=np.load(f"/work/robust_factor{best[1]}.npz")["x"]
print("selected report",fac.save(x,"/work/answer.npz"))
print("term errors",fac.last_term_errors)
