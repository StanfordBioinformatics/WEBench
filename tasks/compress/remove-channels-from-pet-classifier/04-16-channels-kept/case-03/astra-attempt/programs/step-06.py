# WHY: Refine BN-scaled weight tensors and analytically convert their factors into the required four arrays.
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import ndtr
import hashlib
F=np.load("/work/folded.npz")
M=np.load("/work/bn_metric.npz")
T=np.load("/work/tensor_factors.npz")
A,b,B,c=F["A"],F["b"],F["B"],F["c"]
U,S,C=M["U"],M["S"],M["C"]
gamma,beta=M["gamma"],M["beta"]
tau=beta/gamma
p=ndtr(tau)
phi=np.exp(-tau*tau/2)/np.sqrt(2*np.pi)
importance=np.sum(C*C,axis=0)
tau0=float(np.sum(importance*tau)/importance.sum())
p0=float(ndtr(tau0))
phi0=float(np.exp(-tau0*tau0/2)/np.sqrt(2*np.pi))
# BN-derived scalar factors multiply explicit parameter tensors.
C1=C*(p/p0)[None,:]
C2=C*(phi/phi0)[None,:]
k,r=16,U.shape[1]
q=0.3
ridge=1e-4
G=U@U.T
constant=float(np.sum((C1.T@C1)*G)+q*np.sum((C2.T@C2)*G**2))
def calculate(x,details=False):
    Z=x[:k*r].reshape(k,r)
    norm=np.linalg.norm(Z,axis=1)
    V=Z/norm[:,None]
    rho=x[k*r:]
    P=U@V.T
    N=V@V.T
    K=N+q*N*N*np.outer(rho,rho)+ridge*np.eye(k)
    cross=C1@P+q*(C2@(P*P))*rho[None,:]
    O=np.linalg.solve(K,cross.T).T
    value=constant-np.sum(O*cross)
    C1O=C1.T@O
    C2O=C2.T@O
    OO=O.T@O
    dP=-2*(C1O+2*q*C2O*P*rho[None,:])
    dN=OO*(1+2*q*N*np.outer(rho,rho))
    dV=dP.T@U+2*dN@V
    dZ=(dV-(dV*V).sum(axis=1,keepdims=True)*V)/norm[:,None]
    drho=2*q*((OO*N*N)@rho-np.sum(C2O*P*P,axis=0))
    if details:
        errors=[]
        for degree,Cs,fac in [(1,C1,np.ones(k)),(2,C2,rho)]:
            Os=O*fac[None,:]
            total=np.sum((Cs.T@Cs)*G**degree)
            err=total+np.sum((Os.T@Os)*N**degree)-2*np.sum((Cs.T@Os)*P**degree)
            errors.append(float(err/total))
        return O,V,rho,errors,float(value/constant)
    return float(value/constant),np.r_[dZ.ravel(),drho]/constant
x0=np.r_[T["V"].ravel(),T["rho"]]
res=minimize(calculate,x0,jac=True,method="L-BFGS-B",
    bounds=[(None,None)]*(k*r)+[(0.025,1.5)]*k,
    options={"maxiter":1800,"ftol":2e-13,"gtol":1e-8,"maxls":40,"maxcor":20})
O,V,rho,errors,obj=calculate(res.x,True)
# Map the reduced directions back into actual folded convolution weights.
L=np.linalg.solve(U.T,V.T).T/gamma[None,:]
conv_w=(L@A).reshape(16,128,7,1)
ratio0=phi0/p0
def mills(t):
    return np.exp(-0.5*t*t)/np.sqrt(2*np.pi)/ndtr(t)
newtau=np.array([brentq(lambda t:mills(t)-rr*ratio0,-8.,8.) for rr in rho])
newp=ndtr(newtau)
newphi=np.exp(-newtau*newtau/2)/np.sqrt(2*np.pi)
conv_b=L@(b-beta)+newtau
fc_w=np.linalg.solve(S,O)*(p0/newp)[None,:]
source_mean=gamma*phi+beta*p
new_mean=newphi+newtau*newp
fc_b=c+B@source_mean-fc_w@new_mean
answer=dict(conv6_w=np.asarray(conv_w,dtype=np.float64),
            conv6_b=np.asarray(conv_b,dtype=np.float64),
            fc1_w=np.asarray(fc_w,dtype=np.float64),
            fc1_b=np.asarray(fc_b,dtype=np.float64))
for key,val in answer.items():
    assert np.isfinite(val).all() and np.max(np.abs(val))<=1e6
    print(key,val.shape,"range",float(val.min()),float(val.max()),"norm",float(np.linalg.norm(val)))
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_factors.npz",O=O,V=V,rho=rho,L=L,tau0=tau0,newtau=newtau,
         errors=errors,objective=obj,C1=C1,C2=C2)
print("tensor optimizer",res.success,res.nit,"objective",obj,"relative squared tensor errors",errors)
print("source reference threshold",tau0,"new thresholds",np.round(newtau,4))
print("nearest source-direction cosines",np.round((U@V.T).max(axis=0),4))
print("coefficient norms",np.round(np.linalg.norm(L*gamma[None,:],axis=1),4))
print("mean-centering algebra residual",np.max(np.abs((fc_w@new_mean+fc_b)-(B@source_mean+c))))
print("answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
