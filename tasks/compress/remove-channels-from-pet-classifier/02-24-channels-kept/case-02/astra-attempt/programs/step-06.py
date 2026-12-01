# WHY: Build pooled-convolution and downstream weight metrics, then factorize only parameter tensors.
import numpy as np, time
from pathlib import Path
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
W0=np.load("/work/source_weights.npz"); B=np.load("/work/base.npz")
G=np.load("/work/geometry.npz")
gamma=W0["bn6_gamma"]; beta=W0["bn6_beta"]
K=(B["A"]/gamma[:,None]).reshape(128,128,7)
G5=G["G5"]
metric_norm=np.sqrt(np.einsum("ict,cd,idt->i",K,G5,K,optimize=True))
# Coefficients of mean-pooled, zero-padded convolution along the eight rows.
P=np.zeros((128,128,8))
for output_row in range(8):
    for tap in range(7):
        input_row=output_row+tap-3
        if 0<=input_row<8:
            P[:,:,input_row]+=K[:,:,tap]/8
P/=metric_norm[:,None,None]
Gpool=np.einsum("icr,cd,jdr->ij",P,G5,P,optimize=True)
Gpool*=128/np.trace(Gpool)
Glocal=G["G6"]
Glinear=.25*Glocal+.75*Gpool
ev,U=np.linalg.eigh(Glocal)
Q=U*np.sqrt(np.maximum(ev,1e-12))
E=np.linalg.solve(Q,np.linalg.solve(Q,Glinear).T).T
E=(E+E.T)/2
C=B["C"]-B["C"].mean(axis=0,keepdims=True)
CTC=C.T@C
Out=.5*CTC+.5*np.diag(np.diag(CTC))
Out/=np.trace(Out)/128
L=np.linalg.cholesky(Out).T
S=B["F"]*gamma[None,:]
Sm=L@S
R=np.linalg.solve(Q,K.reshape(128,-1))
rb=np.linalg.solve(Q,(B["b"]-beta)/gamma)
bo=np.linalg.solve(Q,beta/gamma)
np.savez("/work/final_geometry.npz",Q=Q,E=E,L=L,S=S,Sm=Sm,R=R,rb=rb,bo=bo,
         Gpool=Gpool,Glocal=Glocal,Glinear=Glinear)

code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
POWERS=((2,1/3),(4,1/30),(6,1/100))
def evenkernel(x):
    y=np.zeros_like(x); dy=np.zeros_like(x)
    for p,w in POWERS:
        y+=w*x**p; dy+=p*w*x**(p-1)
    return y,dy
class FinalFactorization:
    def __init__(self,Q,S,E,ridge=1e-4):
        self.Q=Q; self.S=S; self.E=E; self.ridge=ridge
        self.QE=Q@E
        self.O=S.T@S
        self.G=Q@Q.T
        self.G1=self.QE@Q.T
        self.const=np.sum(self.O*(self.G1+evenkernel(self.G)[0]))
    def evaluate(self,raw,details=False):
        raw=raw.reshape(24,-1)
        norms=np.linalg.norm(raw,axis=1,keepdims=True)
        V=raw/norms
        VE=V@self.E
        qt=self.Q@V.T; vv=V@V.T
        Kts,dKts=evenkernel(qt); Kss,dKss=evenkernel(vv)
        Kts+=self.QE@V.T; Kss+=VE@V.T
        SK=self.S@Kts
        D=cho_solve(cho_factor(Kss+self.ridge*np.eye(24),lower=True),SK.T).T
        SD=self.S.T@D; DD=D.T@D
        loss=self.const-np.sum(D*SK)
        grad=2*(DD@VE-SD.T@self.QE+(DD*dKss)@V-(SD*dKts).T@self.Q)
        grad=(grad-V*np.sum(grad*V,axis=1,keepdims=True))/norms
        if details:
            errs=[]
            c=np.sum(self.O*self.G1)
            e=c+np.sum(DD*(VE@V.T))-2*np.sum(SD*(self.QE@V.T))
            errs.append((1,float(e),float(e/c)))
            for p,w in POWERS:
                c=np.sum(self.O*self.G**p)
                e=c+np.sum(DD*vv**p)-2*np.sum(SD*qt**p)
                errs.append((p,float(e),float(e/c)))
            return loss,V,D,errs
        return loss/self.const,grad.ravel()/self.const
'''
Path("/work/final_factor.py").write_text(code)
exec(Path("/work/factor.py").read_text())
exec(code)
problem=FinalFactorization(Q,Sm,E)
best=None; start=time.time()
for seed in range(12):
    initial=init_centers(Q,Sm,seed)
    res=minimize(problem.evaluate,initial.ravel(),jac=True,method="L-BFGS-B",
                 options={"maxiter":900,"ftol":1e-12,"gtol":8e-8,"maxcor":30})
    loss,V,D,errs=problem.evaluate(res.x,details=True)
    print("seed",seed,"relative objective",round(loss/problem.const,7),
          "iterations",res.nit,"seconds",round(time.time()-start,2),flush=True)
    if best is None or loss<best[0]:
        best=(loss,V,D,res.x,errs,seed)
print("best seed",best[5],"moment residuals",best[4])
np.savez("/work/final_factor_best.npz",loss=best[0],V=best[1],D=best[2],raw=best[3],seed=best[5])
print("local/pooled Gram correlation",np.corrcoef(Glocal.ravel(),Gpool.ravel())[0,1])
print("linear metric eigenvalue range",np.linalg.eigvalsh(E)[[0,-1]])
