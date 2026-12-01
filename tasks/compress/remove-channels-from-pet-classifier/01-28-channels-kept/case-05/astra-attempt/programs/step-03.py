# WHY: Implement and optimize a weight-tensor decomposition.
# All targets are algebraic tensors of supplied weights, not network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

class WeightDecomposition:
    def __init__(self, degree=12, head_weight=0.5, ridge=1e-5):
        w=np.load("/work/source_weights.npz")
        self.w=w
        self.gamma=w["bn6_gamma"].astype(float)
        self.beta=w["bn6_beta"].astype(float)
        self.t=self.beta/self.gamma
        self.F=w["fc1_w"].astype(float)
        sd=np.sqrt(w["bn6_var"].astype(float)+1e-5)
        self.B=w["conv6_w"].astype(float).reshape(128,-1)/sd[:,None]
        self.b0=(w["conv6_b"]-w["bn6_mean"])/sd
        R=self.B/np.linalg.norm(self.B,axis=1)[:,None]
        e,s,q=np.linalg.svd(R,full_matrices=False)
        self.X=e*s
        self.physical=np.linalg.solve(self.X,self.B)
        self.center=np.linalg.solve(self.X,self.b0)
        self.degree=degree
        self.ridge=ridge
        self.co=self.gamma[None,:]*self.coefficients(self.t)[0]
        fc2=w["fc2_w"].astype(float)
        fc2=fc2-fc2.mean(axis=0,keepdims=True)
        H=fc2.T@fc2
        self.H=((1-head_weight)*np.diag(np.diag(H))+head_weight*H)/np.diag(H).mean()
        self.G=self.F.T@self.H@self.F
        Kss=self.kernel(self.X@self.X.T,self.co,self.co)[0]
        self.total=np.sum(self.G*Kss)
        self.t0=np.average(self.t,weights=np.linalg.norm(self.F,axis=0))
    def coefficients(self,t):
        t=np.asarray(t)
        phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        a=[ndtr(t)]
        da=[phi]
        for p in range(2,self.degree+1):
            fac=np.sqrt(factorial(p))
            a.append(phi*eval_hermitenorm(p-2,-t)/fac)
            da.append(phi*eval_hermitenorm(p-1,-t)/fac)
        return np.array(a),np.array(da)
    def kernel(self,r,a,b):
        # Tensor inner product <u^p,v^p> = <u,v>^p.
        K=np.zeros_like(r)
        D=np.zeros_like(r)
        rp=np.ones_like(r)
        for p in range(1,self.degree+1):
            ab=a[p-1,:,None]*b[p-1,None,:]
            D+=p*ab*rp
            rp=rp*r
            K+=ab*rp
        return K,D
    def evaluate(self,z,free_t=False,return_all=False):
        k=28; d=self.X.shape[1]
        Q=z[:k*d].reshape(k,d)
        norms=np.linalg.norm(Q,axis=1)
        U=Q/norms[:,None]
        t=z[k*d:] if free_t else np.full(k,self.t0)
        a,da=self.coefficients(t)
        ru=self.X@U.T
        rr=U@U.T
        Ksu,Dsu=self.kernel(ru,self.co,a)
        Kuu,Duu=self.kernel(rr,a,a)
        Kreg=Kuu+self.ridge*np.eye(k)
        fac=cho_factor(Kreg,lower=True)
        V=cho_solve(fac,(self.F@Ksu).T).T
        loss=self.total-np.sum(V*(self.H@self.F@Ksu))
        HF=self.H@self.F
        HV=self.H@V
        cross=-2*(HF.T@V)
        same=V.T@HV
        gu=(cross*Dsu).T@self.X+2*(same*Duu)@U
        gq=(gu-np.sum(gu*U,axis=1)[:,None]*U)/norms[:,None]
        grad=gq.ravel()
        if free_t:
            dksu=self.kernel(ru,self.co,da)[0]
            dkuu=self.kernel(rr,da,a)[0]
            gt=np.sum(cross*dksu,axis=0)+2*np.sum(same*dkuu,axis=1)
            grad=np.r_[grad,gt]
        if return_all:
            errs=[]
            for p in range(1,self.degree+1):
                ss=np.outer(self.co[p-1],self.co[p-1])*(self.X@self.X.T)**p
                su=np.outer(self.co[p-1],a[p-1])*ru**p
                uu=np.outer(a[p-1],a[p-1])*rr**p
                errs.append(np.sum(self.G*ss)+2*np.sum((cross/2)*su)+np.sum(same*uu))
            return loss,U,t,V,np.array(errs)
        return loss,grad
    def save(self,z,path,free_t=False):
        loss,U,t,V,errs=self.evaluate(z,free_t,True)
        phi=lambda a:np.exp(-a*a/2)/np.sqrt(2*np.pi)
        c0=self.gamma*(phi(self.t)+self.t*ndtr(self.t))
        d0=phi(t)+t*ndtr(t)
        bias=self.w["fc1_b"].astype(float)+self.F@c0-V@d0
        np.savez(path,conv6_w=(U@self.physical).reshape(28,128,7,1),
                 conv6_b=U@self.center+t,fc1_w=V,fc1_b=bias)
        return loss,errs
    def cluster_start(self,seed):
        rng=np.random.default_rng(seed)
        X=self.X
        weights=np.linalg.norm(self.F,axis=0)**2*self.gamma**2
        ids=[int(np.argmax(weights))] if seed==0 else [int(rng.integers(128))]
        for _ in range(27):
            distance=1-(X@X[ids].T).max(axis=1)
            probabilities=np.maximum(distance,0)*weights
            probabilities[ids]=0
            ids.append(int(rng.choice(128,p=probabilities/probabilities.sum())))
        U=X[ids].copy()
        for _ in range(100):
            assign=np.argmax(X@U.T,axis=1)
            new=U.copy()
            for j in range(28):
                take=(assign==j)
                if np.any(take):
                    new[j]=(weights[take,None]*X[take]).sum(axis=0)
                    new[j]/=np.linalg.norm(new[j])
            if np.max(np.abs(new-U))<1e-10: break
            U=new
        return U.ravel()
    def paired_start(self):
        T=(self.F*self.co[0])@self.X
        e,s,q=np.linalg.svd(T,full_matrices=False)
        return np.concatenate([q[:14],-q[:14]],axis=0).ravel()
'''
open("/work/decompose.py","w").write(code)
exec(code)
m=WeightDecomposition()
z=m.cluster_start(0)
# Check analytic tensor-objective gradients against finite differences.
rng=np.random.default_rng(0)
direction=rng.normal(size=z.size); direction/=np.linalg.norm(direction)
f,g=m.evaluate(z)
eps=1e-5
fd=(m.evaluate(z+eps*direction)[0]-m.evaluate(z-eps*direction)[0])/(2*eps)
print("Tensor-gradient check:",fd,g@direction)
print("Total weighted tensor energy:",m.total,"fixed threshold:",m.t0)
results=[]
for name,z in [("cluster0",m.cluster_start(0)),("cluster1",m.cluster_start(1)),("pairs",m.paired_start())]:
    result=minimize(m.evaluate,z,jac=True,method="L-BFGS-B",
                    options={"maxiter":1400,"ftol":1e-11,"gtol":1e-6,"maxcor":15})
    loss,errs=m.save(result.x,"/work/tensor_"+name+".npz")
    np.save("/work/tensor_"+name+"_z.npy",result.x)
    print(name,"iterations",result.nit,"loss",loss,"per-degree",errs,
          "gradient max",np.max(np.abs(result.jac)),flush=True)
    results.append((loss,name))
best=min(results)[1]
open("/work/best_tensor.txt","w").write(best)
print("Best by weight-tensor error:",best)
'''
'''
