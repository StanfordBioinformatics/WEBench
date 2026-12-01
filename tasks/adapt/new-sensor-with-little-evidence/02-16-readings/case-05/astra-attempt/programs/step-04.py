# WHY: Solve the sensor moment equations with a bounded Gaussian moment likelihood; no network outputs or activations are used.
import numpy as np
from scipy.optimize import minimize
s=np.load("/work/source_arrays.npz"); st=np.load("/work/statistics.npz")
pairs=s["planes"].astype(int)
order=pairs.ravel()
C=st["C"][np.ix_(order,order)]
S=st["S"][np.ix_(order,order)]
mu=s["mu"][order]; m=st["m"][order]; K=np.linalg.inv(C)
n=16
limits=np.r_[np.full(6,4*np.pi/9),np.full(6,.4),np.full(12,1.5)]

def calc(q,grad=True):
    theta=q[:6]; lg=q[6:12]; beta=q[12:]
    c=np.cos(theta)*np.exp(-lg); sn=np.sin(theta)*np.exp(-lg)
    T=np.zeros((12,12))
    for b in range(6):
        i=2*b
        T[i:i+2,i:i+2]=[[c[b],sn[b]],[-sn[b],c[b]]]
    v=m-beta; u=T@v-mu
    Q=T@S@T.T; Ku=K@u
    val=2*n*lg.sum()+.5*((n-1)*np.sum(K*Q)+n*u@Ku)
    G=(n-1)*K@T@S+n*np.outer(Ku,v)
    dq=np.zeros(24)
    for b in range(6):
        i=2*b; block=T[i:i+2,i:i+2]
        dt=np.array([block[1],-block[0]])
        dq[b]=np.sum(G[i:i+2,i:i+2]*dt)
        dq[6+b]=2*n-np.sum(G[i:i+2,i:i+2]*block)
    dq[12:]=-n*T.T@Ku
    return val,dq

pair=np.load("/work/pair_estimates.npz")
q0=np.r_[pair["theta"],pair["logg"],(st["m"]-pair["A"]@s["mu"])[order]]
q0=np.clip(q0,-limits+.001,limits-.001)
g=calc(q0)[1]; eps=1e-6
gn=np.array([(calc(q0+eps*np.eye(24)[i])[0]-calc(q0-eps*np.eye(24)[i])[0])/(2*eps) for i in range(24)])
print("statistical objective gradient max error",np.max(np.abs(g-gn)))
r=minimize(calc,q0,jac=True,bounds=list(zip(-limits,limits)),method="L-BFGS-B",
           options={"ftol":1e-13,"gtol":1e-7,"maxiter":2000})
np.set_printoptions(precision=6,suppress=True)
print("success",r.success,r.message,"objective",r.fun)
print("joint MAP theta degrees",r.x[:6]*180/np.pi)
print("joint MAP gains",np.exp(r.x[6:12]))
beta=np.empty(12);beta[order]=r.x[12:]
print("joint MAP beta",beta)
np.savez("/work/moment_model.npz",C=C,S=S,K=K,mu=mu,m=m,order=order,limits=limits,qmap=r.x,q0=q0)
