
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
POWERS=((2,1/3),(4,1/30),(6,1/100),(8,1/250),(10,1/500),(12,1/900),(14,1/1400),(16,1/2000))
def evenkernel(x):
    y=np.full_like(x,0.1); dy=np.zeros_like(x)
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
