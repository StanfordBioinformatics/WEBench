# WHY: Perform a shared low-rank decomposition of weight-product tensors, using only supplied parameters.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.optimize import nnls
M=np.load("/work/bn_metric.npz")
U,C,S=M["U"],M["C"],M["S"]
n,r=U.shape
k=16
q=0.3
ridge=1e-4
G=U@U.T
CtC=C.T@C
constant=float(np.sum(CtC*(G+q*G*G)))
def unpack(x):
    Z=x[:k*r].reshape(k,r)
    norms=np.linalg.norm(Z,axis=1)
    V=Z/norms[:,None]
    rho=x[k*r:]
    return Z,norms,V,rho
def value_grad(x, details=False):
    Z,norms,V,rho=unpack(x)
    P=U@V.T
    N=V@V.T
    Kxc=P+q*(P*P)*rho[None,:]
    Kcc=N+q*(N*N)*np.outer(rho,rho)+ridge*np.eye(k)
    O=np.linalg.solve(Kcc,(C@Kxc).T).T
    CO=C.T@O
    OO=O.T@O
    value=constant-float(np.sum(O*(C@Kxc)))
    dP=-2*CO*(1+2*q*P*rho[None,:])
    dN=OO*(1+2*q*N*np.outer(rho,rho))
    dV=dP.T@U+2*dN@V
    dZ=(dV-(dV*V).sum(axis=1,keepdims=True)*V)/norms[:,None]
    drho=2*q*((OO*(N*N))@rho-np.sum(CO*(P*P),axis=0))
    grad=np.r_[dZ.ravel(),drho]
    if details:
        errs=[]
        for degree in (1,2):
            factor=rho if degree==2 else np.ones(k)
            Od=O*factor[None,:]
            target=float(np.sum(CtC*(G**degree)))
            err=target+float(np.sum((Od.T@Od)*(N**degree)))-2*float(np.sum((C.T@Od)*(P**degree)))
            errs.append(err/target)
        return value,O,V,rho,errs
    return value/constant,grad/constant
rng=np.random.default_rng(72026)
importance=np.linalg.norm(C,axis=0)**2
best=None
for start in range(8):
    chosen=[int(rng.choice(n,p=importance/importance.sum()))]
    for j in range(1,k):
        ds=np.maximum(0,1-(U@U[chosen].T).max(axis=1))
        pp=importance*ds
        chosen.append(int(rng.choice(n,p=pp/pp.sum())))
    V=U[chosen].copy()
    for it in range(80):
        ids=np.argmax(U@V.T,axis=1)
        old=V.copy()
        for j in range(k):
            ii=np.flatnonzero(ids==j)
            if len(ii):
                V[j]=(importance[ii,None]*U[ii]).sum(axis=0)
                V[j]/=np.linalg.norm(V[j])
        if np.max(np.abs(V-old))<1e-9:
            break
    x=np.r_[V.ravel(),np.full(k,0.55)]
    if start==0:
        val,gr=value_grad(x)
        direction=rng.normal(size=x.size)
        direction/=np.linalg.norm(direction)
        eps=1e-5
        numeric=(value_grad(x+eps*direction)[0]-value_grad(x-eps*direction)[0])/(2*eps)
        print("tensor objective gradient check",numeric,float(gr@direction))
    opt=minimize(value_grad,x,jac=True,method="L-BFGS-B",
        bounds=[(None,None)]*(k*r)+[(0.025,1.5)]*k,
        options={"maxiter":1800,"ftol":2e-12,"gtol":2e-7,"maxls":40,"maxcor":20})
    detail=value_grad(opt.x,True)
    print("start",start,"iterations",opt.nit,"relative objective",detail[0]/constant,
          "tensor residuals",detail[4],"rho range",float(detail[3].min()),float(detail[3].max()),"converged",opt.success)
    if best is None or detail[0]<best[0]:
        best=detail
        np.savez("/work/tensor_factors.npz",O=detail[1],V=detail[2],rho=detail[3],
                 objective=detail[0],constant=constant,residuals=detail[4],q=q,ridge=ridge)
# Check the Gaussian-derived layer5 centering against stored layer6 means, without any input evaluation.
F=np.load("/work/folded.npz")
A,b=F["A"],F["b"]
coverage=np.array([5,6,7,8,7,6,5])/8
T=np.einsum("ict,t->ic",A.reshape(128,128,7),coverage)
mu5=M["mu5"]
target=M["beta"]-b
pred=T@mu5
alpha=float(pred@target/(pred@pred))
print("stored-mean consistency: scale",alpha,
      "relative residual at scale1",np.linalg.norm(pred-target)/np.linalg.norm(target),
      "relative residual at optimal scalar",np.linalg.norm(alpha*pred-target)/np.linalg.norm(target))
print("best parameter-tensor residuals",best[4])
print("best rho",np.round(best[3],5))
