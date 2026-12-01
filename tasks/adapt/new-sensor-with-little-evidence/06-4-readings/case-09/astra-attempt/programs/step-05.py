# WHY: Derive an affine source-reading estimator from posterior sensor moments, without fitting or executing the classifier.
import numpy as np
D=np.load("/work/statistics.npz")
F=np.load("/work/source_arrays.npz")
H=np.load("/work/posterior_draws.npz")
mu,C,planes=D["mu"],D["C"],D["planes"]
theta,logs,beta,w=H["theta"],H["logs"],H["beta"],H["weight"]
a=np.exp(logs)*np.cos(theta); b=np.exp(logs)*np.sin(theta)
coeff=np.concatenate((a,b),axis=1)
Ec=w@coeff
M=coeff.T@(w[:,None]*coeff)
EA=np.zeros((12,12)); EV=np.zeros((12,12))
q=beta.copy(); J=np.array([[0.,-1.],[1.,0.]])
for k,ij in enumerate(planes):
    EA[np.ix_(ij,ij)]=Ec[k]*np.eye(2)+Ec[k+6]*J
    q[:,ij[0]]+=a[:,k]*mu[ij[0]]-b[:,k]*mu[ij[1]]
    q[:,ij[1]]+=b[:,k]*mu[ij[0]]+a[:,k]*mu[ij[1]]
    for l,kl in enumerate(planes):
        c=C[np.ix_(ij,kl)]
        EV[np.ix_(ij,kl)]=(M[k,l]*c + M[k+6,l]*(J@c)
                           +M[k,l+6]*(c@J.T)+M[k+6,l+6]*(J@c@J.T))
newmu=w@q
q0=q-newmu
mean_uncertainty=q0.T@(w[:,None]*q0)
V=EV+mean_uncertainty
B=np.linalg.solve(V,EA@C).T
residual=C-B@EA@C
residual=(residual+residual.T)/2
P=F["P"]
R=P@residual@P.T
first_variance=np.einsum("ij,jk,ik->i",F["W1"],R,F["W1"])
alpha=1/np.sqrt(1+np.pi*first_variance/2)

np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("posterior new-sensor population mean",newmu)
print("posterior mean A block parameters (angle,gain)")
for k,ij in enumerate(planes):
    pneg=w@(theta[:,k]<0)
    print(k,np.arctan2(Ec[k+6],Ec[k]),np.hypot(Ec[k+6],Ec[k]),
          "P(angle<0)",pneg)
print("whitened conditional residual eigenvalues",np.linalg.eigvalsh(R))
print("whitened conditional residual trace",np.trace(R))
print("first-layer uncertainty variances",first_variance)
print("analytic tanh uncertainty scaling",alpha)

base={k:np.array(F[k],dtype=np.float64) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
base["mu"]=newmu
base["P"]=P@B
np.savez("/work/affine_conditional_mean.npz",**base)
smooth={k:v.copy() for k,v in base.items()}
smooth["W1"]*=alpha[:,None]
smooth["b1"]*=alpha
np.savez("/work/affine_smoothed.npz",**smooth)
plugin={k:np.array(F[k],dtype=np.float64) for k in base}
plugin["mu"]=newmu
plugin["P"]=P@np.linalg.inv(EA)
np.savez("/work/mean_sensor_inverse.npz",**plugin)
np.savez("/work/calibration_moments.npz",EA=EA,newmu=newmu,V=V,B=B,
         residual=residual,R=R,alpha=alpha,mean_uncertainty=mean_uncertainty)
