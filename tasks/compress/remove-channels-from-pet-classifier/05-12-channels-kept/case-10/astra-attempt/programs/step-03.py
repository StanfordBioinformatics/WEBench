# WHY: Build and verify an algebraic weight-tensor compression objective, using only supplied weights.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
from pathlib import Path

code = r'''
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
from scipy.optimize import minimize
from scipy.cluster.vq import kmeans2

def coeff(t, degree):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    vals=[ndtr(t)]
    ders=[phi]
    for l in range(2,degree+1):
        vals.append((-1)**(l-2)*eval_hermitenorm(l-2,t)*phi/np.sqrt(float(math.factorial(l))))
        ders.append((-1)**(l-1)*eval_hermitenorm(l-1,t)*phi/np.sqrt(float(math.factorial(l))))
    return np.array(vals),np.array(ders)

class TensorProblem:
    def __init__(self, dim=48, degree=6, ridge=1e-5, metric_mix=0.25):
        D=np.load("/work/folded.npz")
        S=np.load("/work/source_weights.npz")
        self.A=D["A"]; self.b=D["b"]; self.F=D["F"]; self.f=D["f"]
        self.gamma=np.abs(S["bn6_gamma"]).astype(float)
        self.beta=S["bn6_beta"].astype(float)
        self.norm=np.linalg.norm(self.A,axis=1)
        N=self.A/self.norm[:,None]
        U,sv,Vt=np.linalg.svd(N,full_matrices=False)
        self.U=U[:,:dim]; self.sv=sv[:dim]; self.Vt=Vt[:dim]
        self.N=U[:,:dim]*sv[:dim]
        self.G=N@N.T
        self.degree=degree; self.dim=dim; self.k=12; self.ridge=ridge
        F2=S["fc2_w"].astype(float)
        Q=F2.T@F2
        Q=metric_mix*Q/(np.trace(Q)/128)+(1-metric_mix)*np.eye(128)
        ev,evc=np.linalg.eigh(Q)
        self.Qh=(evc*np.sqrt(ev))@evc.T
        self.Qhi=(evc/np.sqrt(ev))@evc.T
        a,_=coeff(self.beta/self.gamma,degree)
        self.P=np.array([self.Qh@(self.F*(self.gamma*al)[None,:]) for al in a])
        self.constants=np.array([np.sum((P.T@P)*self.G**(l+1)) for l,P in enumerate(self.P)])
        self.total=self.constants.sum()
        self.last=None

    def unpack(self,x):
        B=x[:self.k*self.dim].reshape(self.k,self.dim)
        norms=np.linalg.norm(B,axis=1)
        V=B/norms[:,None]
        t=x[self.k*self.dim:]
        return B,norms,V,t

    def evaluate(self,x,gradient=True,details=False):
        B,norms,V,t=self.unpack(x)
        aa,da=coeff(t,self.degree)
        H=self.N@V.T
        R=V@V.T
        J=self.ridge*np.eye(self.k)
        Z=np.zeros((128,self.k))
        powers=[]
        for l in range(1,self.degree+1):
            Hl=H**l; Rl=R**l; a=aa[l-1]
            powers.append((Hl,Rl))
            J=J+Rl*np.outer(a,a)
            Z=Z+self.P[l-1]@(Hl*a[None,:])
        C=np.linalg.solve(J,Z.T).T
        CtC=C.T@C
        E=self.total-2*np.sum(C*Z)+np.sum(CtC*J)
        gv=np.zeros_like(V); gt=np.zeros_like(t)
        errs=[]
        for l in range(1,self.degree+1):
            a=aa[l-1]; ad=da[l-1]; P=self.P[l-1]
            Hl,Rl=powers[l-1]
            X=P.T@C
            errs.append(self.constants[l-1]-2*np.sum(X*Hl*a[None,:])+np.sum(CtC*Rl*np.outer(a,a)))
            if gradient:
                gv += -2*l*((X*a[None,:])*(H**(l-1))).T@self.N
                gv += 2*l*(CtC*np.outer(a,a)*(R**(l-1)))@V
                ga = -2*np.sum(X*Hl,axis=0)+2*(CtC*Rl)@a
                gt += ga*ad
        if details:
            return E/self.total, np.array(errs), C, V, t, np.linalg.eigvalsh(J)
        gb=(gv-(gv*V).sum(1)[:,None]*V)/norms[:,None]
        return E/self.total, np.r_[gb.ravel(),gt]/self.total

    def init(self,seed):
        rng=np.random.default_rng(seed)
        # Cluster incoming weight directions; randomness is only an optimization initialization.
        N=self.N
        weights=np.linalg.norm(self.Qh@self.F,axis=0)*self.gamma
        centers=[]
        first=rng.choice(128,p=weights/weights.sum())
        centers.append(N[first]/np.linalg.norm(N[first]))
        for j in range(1,self.k):
            sims=N@np.array(centers).T
            dist=np.maximum(1-np.max(sims,axis=1),0)**2*weights
            idx=rng.choice(128,p=dist/dist.sum())
            centers.append(N[idx]/np.linalg.norm(N[idx]))
        centers=np.array(centers)
        for _ in range(80):
            lab=np.argmax(N@centers.T,axis=1)
            new=centers.copy()
            for j in range(self.k):
                ids=lab==j
                if np.any(ids):
                    m=np.sum(N[ids]*weights[ids,None],axis=0)
                    new[j]=m/np.linalg.norm(m)
            if np.max(np.abs(new-centers))<1e-8: break
            centers=new
        return np.r_[centers.ravel(),np.full(self.k,0.35)]

    def candidate(self,x,path):
        err,errs,Cq,V,t,ev=self.evaluate(x,details=True)
        C=self.Qhi@Cq
        L=(V/self.sv[None,:])@self.U.T
        B=(L/self.gamma[None,:])@self.A
        bias=(L/self.gamma[None,:])@(self.b-self.beta)+t
        ts=self.beta/self.gamma
        mus=self.gamma*(np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+ts*ndtr(ts))
        muc=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
        fb=self.f+self.F@mus-C@muc
        np.savez(path,conv6_w=B.reshape(12,128,7,1).astype(np.float64),
                 conv6_b=bias.astype(np.float64),fc1_w=C.astype(np.float64),
                 fc1_b=fb.astype(np.float64))
        return err,errs,ev
'''
Path("/work/tensor_compress.py").write_text(code)
exec(code)
P=TensorProblem()
print("weight-tensor squared norms by degree:", P.constants, "total",P.total)
x=P.init(9)
val,grad=P.evaluate(x)
print("initial relative objective",val)
rng=np.random.default_rng(123)
v=rng.normal(size=x.size); v/=np.linalg.norm(v)
eps=1e-5
fd=(P.evaluate(x+eps*v)[0]-P.evaluate(x-eps*v)[0])/(2*eps)
print("objective gradient check",fd,np.dot(grad,v))
result=minimize(P.evaluate,x,method="L-BFGS-B",jac=True,
                bounds=[(None,None)]*(12*P.dim)+[(-2.5,3.5)]*12,
                options={"maxiter":1000,"ftol":1e-11,"gtol":1e-7,"maxls":40})
print("optimization",result.success,result.message,"iterations",result.nit,"objective",result.fun)
np.savez("/work/tensor_run0.npz",x=result.x,dim=P.dim,degree=P.degree,ridge=P.ridge,metric_mix=.25)
print("candidate weight errors",P.candidate(result.x,"/work/tensor0.npz"))
_,errs,C,V,t,ev=P.evaluate(result.x,details=True)
print("relative errors per degree",errs/P.constants)
print("prototype thresholds",t)
print("outgoing weight norms",np.linalg.norm(C,axis=0))
print("prototype weight Gram eigenvalues",np.linalg.eigvalsh(V@V.T))
