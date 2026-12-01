# WHY: Derive an affine reference and diagonal weight metric solely from stored weights and BN parameters.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
d=np.load("/work/folded.npz")
A,b,F,f=[d[k] for k in ["A","b","F","f"]]
g5=np.abs(np.asarray(W["bn5_gamma"],dtype=np.float64))
t5=np.asarray(W["bn5_beta"],dtype=np.float64)/g5
phi5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=g5*(phi5+t5*ndtr(t5))
v5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*phi5)-m5*m5
g6=np.abs(np.asarray(W["bn6_gamma"],dtype=np.float64))
beta=np.asarray(W["bn6_beta"],dtype=np.float64)
p=np.array([5,6,7,8,7,6,5],dtype=np.float64)/8
q0=(m5[:,None]*p[None,:]).ravel()
v0=(v5[:,None]*p[None,:]+m5[:,None]**2*p[None,:]*(1-p[None,:])).ravel()
# A reference vector determined by the affine BN identity A q + b = beta.
D=np.sqrt(v0)
AD=A*D
rhs=beta-b-A@q0
delta=AD.T@np.linalg.solve(AD@AD.T+1e-10*np.eye(128),rhs)
q=q0+D*delta
print("reference relative correction",np.linalg.norm(q-q0)/np.linalg.norm(q0))
print("reference range",q.min(),q.max(),"identity residual",np.linalg.norm(A@q+b-beta))
Q=(A*A)*v0[None,:]/g6[:,None]**2
print("prior variance ratios",np.quantile(Q.sum(axis=1),[0,.1,.5,.9,1]))
# Positive diagonal metric: regularized least squares between weight squares and BN scale squares.
reg=0.02
def obj(v):
    e=Q@v-1
    dv=v-1
    return (np.dot(e,e)/128+reg*np.dot(dv,dv)/896,
            2*Q.T@e/128+2*reg*dv/896)
r=minimize(obj,np.ones(896),jac=True,method="L-BFGS-B",
           bounds=[(0.05,20)]*896,options={"maxiter":1000,"ftol":1e-13,"gtol":1e-9})
metric=v0*r.x
print("metric fit",r.success,r.fun,"multiplier quantiles",np.quantile(r.x,[0,.1,.5,.9,1]))
print("fitted variance ratios",np.quantile((A*A)@metric/g6**2,[0,.1,.5,.9,1]))
print("metric-weighted product spectrum")
sv=np.linalg.svd((F*ndtr(beta/g6))@(A*np.sqrt(metric)),compute_uv=False)
print(sv[:32])
print("energy",[(k,float(np.sum(sv[:k]**2)/np.sum(sv**2))) for k in [8,10,12,14,16]])
np.savez("/work/metric.npz",mean=q,variance=metric,gamma=g6,beta=beta,
         prior_mean=q0,prior_variance=v0)
