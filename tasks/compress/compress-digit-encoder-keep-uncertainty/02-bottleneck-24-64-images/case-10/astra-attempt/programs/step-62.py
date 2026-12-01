# WHY: Construct a rank-24 candidate with a weight-only quadratic objective using analytic local-KL upper-bound head weights.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source_arrays.npz")
jm=np.load("/work/joint_metric.npz")
W0,b,M,L=s["W"],s["b"],s["M"],s["L"]
m,Sigma=jm["mean"],jm["Sigma"]
S=Sigma+np.outer(m,m)
head_ratio=8*np.exp(-6.)
G=M.T@M+head_ratio*(L.T@L)
B=W0@Sigma@W0.T
sd=np.sqrt(np.diag(B)); alpha=(W0@m+b)/sd
rho=np.clip(B/sd[:,None]/sd[None,:],-.999999,.999999)
np.fill_diagonal(rho,0.)
p=ndtr(alpha); phi=np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
ai,aj=alpha[:,None],alpha[None,:]
P=np.outer(p,p)
nodes,weights=leggauss(64)
for node,weight in zip(nodes,weights):
    r=rho*(node+1)/2
    den=1-r*r
    P+=(rho*weight/2)*np.exp(-(ai*ai-2*r*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
np.fill_diagonal(P,p)
den=1-rho*rho
joint=np.exp(-(ai*ai-2*rho*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
A=phi[:,None]*ndtr((aj-rho*ai)/np.sqrt(den))
Hii=-ai*A-rho*joint; Hij=joint.copy()
np.fill_diagonal(A,phi/2)
np.fill_diagonal(Hii,-alpha*phi/2)
np.fill_diagonal(Hij,0.)
R=G*P+.02*np.diag(np.diag(G))
GA=G*A; GAA=GA.T; GHii=G*Hii; GHij=G*Hij
crows=(W0@Sigma)/sd[:,None]
def op(E):
    F=E@crows.T; fd=np.diag(F); u=E@m
    out=R@E@S
    out+=(np.sum(GA*F.T,axis=1)+GAA@fd)[:,None]*m
    out+=(GA@u+np.sum(GHii*F.T,axis=1)+GHij@fd)[:,None]*crows
    out+=GAA@(u[:,None]*crows)
    out+=(GHii.T*fd[None,:]+GHij*F.T)@crows
    return out
def roots(T):
    ev,Q=np.linalg.eigh((T+T.T)/2)
    return (Q*np.sqrt(ev))@Q.T,(Q/np.sqrt(ev))@Q.T
Rh,Ri=roots(R); Sh,Si=roots(S)
A0,z,B0=np.linalg.svd(Rh@W0@Sh,full_matrices=False)
A0=A0[:,:24]*np.sqrt(z[:24]); B0=np.sqrt(z[:24,None])*B0[:24]
split=128*24
theta0=np.r_[A0.ravel(),B0.ravel()]
def raw(theta):
    AA=theta[:split].reshape(128,24); BB=theta[split:].reshape(24,64)
    E=Ri@AA@BB@Si-W0; QE=op(E)
    transformed=2*Ri.T@QE@Si.T
    return float(np.sum(E*QE)),np.r_[(transformed@BB.T).ravel(),(AA.T@transformed).ravel()]
scale=raw(theta0)[0]
def objective(theta):
    val,grad=raw(theta)
    return val/scale,grad/scale
result=minimize(objective,theta0,jac=True,method="L-BFGS-B",
                options=dict(maxiter=700,maxcor=30,ftol=1e-12,gtol=1e-7,maxls=40))
AA=result.x[:split].reshape(128,24); BB=result.x[split:].reshape(24,64)
U=Ri@AA; V=BB@Si
np.savez("/work/geometry_kl.npz",U=U.astype(np.float64),V=V.astype(np.float64))
print("analytic head ratio",head_ratio)
print("initial/final quadratic objective",scale,raw(result.x)[0])
print("iterations/status",result.nit,result.message)
for name in ["spatial_balanced","geometry_spatial","geometry_joint","geometry_kl"]:
    f=np.load("/work/"+name+".npz"); E=f["U"]@f["V"]-W0
    print(name,"KL-weighted quadratic matrix residual",np.sum(E*op(E)))
indices=np.array([0,9,18,27,36,45,54,63])
np.save("/work/final_eval8.npy",s["X_cal"][indices])
np.save("/work/final_eval8_indices.npy",indices)
