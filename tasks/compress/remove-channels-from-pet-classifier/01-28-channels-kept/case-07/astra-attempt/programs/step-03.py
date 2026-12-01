# WHY: Define a weight-tensor compression objective and inspect its algebraic energy.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.linalg import eigh
A=np.load("/work/algebra.npz")
F,b,C=A["F"],A["b"],A["C"]
gamma=np.asarray(W["bn6_gamma"],dtype=np.float64)
beta=np.asarray(W["bn6_beta"],dtype=np.float64)
norm=np.linalg.norm(F,axis=1)
R=F/norm[:,None]
G=R@R.T
ev,Q=eigh(G)
U=Q*np.sqrt(np.maximum(ev,1e-12))[None,:]
P=np.linalg.solve(U,F/gamma[:,None])
p=np.linalg.solve(U,(b-beta)/gamma)
degree=12
def coef(t):
    t=np.asarray(t)
    out=[ndtr(t)]
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    for m in range(2,degree+1):
        out.append(phi*eval_hermitenorm(m-2,-t)*np.exp(-0.5*gammaln(m+1)))
    return np.array(out).T
cs=gamma[:,None]*coef(beta/gamma)
energies=[]
for m in range(1,degree+1):
    V=C*cs[:,m-1][None,:]
    H=V@(G**m)@V.T
    energies.append(np.trace(H))
    sv=np.sqrt(np.maximum(np.linalg.eigvalsh(H)[::-1],0))
    print("degree",m,"tensor squared norm",np.trace(H),
          "rank-14 energy",np.sum(sv[:14]**2)/max(np.sum(sv**2),1e-20))
print("total",sum(energies),"higher/linear",sum(energies[1:])/energies[0])
np.savez("/work/tensor_problem.npz",U=U,P=P,p=p,C=C,cs=cs,
         beta=beta,gamma=gamma,fc1_b=np.asarray(W["fc1_b"],dtype=np.float64),
         degree=np.array(degree),source_t=beta/gamma)
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.linalg import cho_factor, cho_solve
class TensorProblem:
    def __init__(self,path="/work/tensor_problem.npz",degree=None):
        a=np.load(path)
        for name in a.files: setattr(self,name,a[name])
        self.degree=int(self.degree) if degree is None else degree
        self.cs=self.cs[:,:self.degree]
        self.G=self.U@self.U.T
        self.V=[self.C*self.cs[:,m][None,:] for m in range(self.degree)]
        self.energy=sum(np.einsum("ij,ij->",v.T@v,self.G**(m+1)) for m,v in enumerate(self.V))
        self.ridge=1e-7
        self.calls=0
    def coeff(self,t,deriv=False):
        phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        a=[ndtr(t)]; da=[phi]
        for m in range(2,self.degree+1):
            fac=np.exp(-.5*gammaln(m+1))
            a.append(phi*eval_hermitenorm(m-2,-t)*fac)
            da.append(phi*eval_hermitenorm(m-1,-t)*fac)
        return np.array(a).T,np.array(da).T
    def evaluate(self,x,k=28,variable_t=False,fixed_t=-.2,gradient=True,details=False):
        d=self.U.shape[1]
        X=x[:k*d].reshape(k,d)
        norms=np.maximum(np.linalg.norm(X,axis=1),1e-12)
        Z=X/norms[:,None]
        t=x[k*d:] if variable_t else np.full(k,fixed_t)
        co,dc=self.coeff(t)
        G=Z@Z.T
        H=self.U@Z.T
        K=np.eye(k)*self.ridge
        B=np.zeros((self.C.shape[0],k))
        for mi in range(self.degree):
            m=mi+1
            K+=np.outer(co[:,mi],co[:,mi])*(G**m)
            B+=(self.V[mi]@(H**m))*co[:,mi][None,:]
        chol=cho_factor(K,lower=True,check_finite=False)
        V=cho_solve(chol,B.T,check_finite=False).T
        loss=self.energy-np.sum(V*B)
        if details:
            return loss,Z,t,V
        if not gradient: return loss/self.energy
        VV=V.T@V
        dZ=np.zeros_like(Z)
        dt=np.zeros(k)
        for mi in range(self.degree):
            m=mi+1
            cross=self.V[mi].T@V
            dZ+=2*m*((VV*np.outer(co[:,mi],co[:,mi])*(G**(m-1)))@Z
                     -(cross*co[:,mi][None,:]*(H**(m-1))).T@self.U)
            if variable_t:
                dt+=2*dc[:,mi]*(np.sum(VV*(G**m)*co[:,mi][None,:],axis=1)
                               -np.sum(cross*(H**m),axis=0))
        dX=(dZ-Z*np.sum(dZ*Z,axis=1)[:,None])/norms[:,None]
        grad=np.r_[dX.ravel(),dt] if variable_t else dX.ravel()
        self.calls+=1
        return loss/self.energy,grad/self.energy
    def save_candidate(self,path,x,variable_t=False,fixed_t=-.2):
        loss,Z,t,V=self.evaluate(x,variable_t=variable_t,fixed_t=fixed_t,details=True)
        phi=lambda q:np.exp(-q*q/2)/np.sqrt(2*np.pi)
        mu=self.gamma*phi(self.source_t)+self.beta*ndtr(self.source_t)
        mu_new=phi(t)+t*ndtr(t)
        bias=self.fc1_b+self.C@mu-V@mu_new
        np.savez(path,conv6_w=np.asarray((Z@self.P).reshape(28,128,7,1),dtype=np.float64),
                 conv6_b=np.asarray(Z@self.p+t,dtype=np.float64),
                 fc1_w=np.asarray(V,dtype=np.float64),fc1_b=np.asarray(bias,dtype=np.float64))
        return loss/self.energy
'''
open("/work/tensor_design.py","w").write(code)
print("Saved weight-only objective and physical filter-coordinate mapping.")
