# WHY: Refine the analytic kernel metric by balancing norms of supplied weight
# tensors. All optimized quantities are functions of weights, not network
# evaluations or generated examples.
import numpy as np
from scipy.optimize import minimize, least_squares
s=np.load("/work/source_arrays.npz")
K=s["conv1_w"].reshape(32,3,15)
coords=np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
centers=np.array([(i,j) for i in range(0,64,2) for j in range(0,64,2)])
loc=centers[:,None,:]+coords[None,:,:]
valid=np.all((loc>=0)&(loc<64),axis=2).astype(float)
coverage=valid.mean(0)
pairs=valid.T@valid/len(valid)
Mcov=pairs-np.outer(coverage,coverage)
Q=np.einsum("ocp,p->oc",K,coverage)
F=np.column_stack((-Q,np.ones(32)))
t0=np.linalg.lstsq(F,s["conv1_b"],rcond=None)[0]
t=least_squares(lambda t:F@t-s["conv1_b"],t0,loss="soft_l1",f_scale=.1).x
mu=t[:3]
border=np.einsum("oci,c,ij,d,odj->o",K,mu,Mcov,mu,K)
delta=coords[:,None,:]-coords[None,:,:]
n=256
f=np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy+(1/128)**2
def unpack(p):
    alpha=p[0]
    std=np.exp([p[1],0.,p[2]])
    rg,rb,partial=np.tanh(p[3:])
    gb=rg*rb+np.sqrt((1-rg*rg)*(1-rb*rb))*partial
    corr=np.array([[1,rg,rb],[rg,1,gb],[rb,gb,1.]])
    C=corr*np.outer(std,std)
    C*=3/np.trace(C)
    return alpha,C
def energy(p):
    alpha,C=unpack(p)
    P=r2**(-alpha); P/=P.mean()
    r=np.fft.ifft2(P).real
    R=r[delta[:,:,0]%n,delta[:,:,1]%n]*pairs
    return np.einsum("oci,cd,ij,odj->o",K,C,R,K)+border
def objective(p):
    q=np.log(energy(p))
    # A weak, explicit regularizer on unequal channel variances.
    return np.var(q)+.0003*((p[1]/.2)**2+(p[2]/.2)**2)
rho=float(np.load("/work/metric_refinement.npz")["rho"])
p0=np.array([1.5,0,0,np.arctanh(rho),np.arctanh(rho),np.arctanh(rho/(1+rho))])
bounds=[(1.,1.8),(-.25,.25),(-.25,.25),
        (np.arctanh(.7),np.arctanh(.995)),
        (np.arctanh(.7),np.arctanh(.995)),(-1.5,1.5)]
fit=minimize(objective,p0,bounds=bounds,method="L-BFGS-B",
             options={"ftol":1e-13,"gtol":1e-8,"maxiter":1000})
alpha,C=unpack(fit.x)
print("Weight-only refinement success:",fit.success)
print("Padding-aware reference RGB centre:",.5+.25*mu)
print("Spectral exponent parameter:",alpha)
print("RGB kernel metric:\n",C)
print("Metric eigenvalues:",np.linalg.eigvalsh(C))
print("Log-energy dispersion:",np.var(np.log(energy(fit.x))))
print("Weighted kernel norms:",np.round(np.sqrt(energy(fit.x)),3))
np.savez("/work/final_metric.npz",alpha=alpha,C=C,mu=mu,
         coverage=coverage,Mcov=Mcov,parameters=fit.x)
