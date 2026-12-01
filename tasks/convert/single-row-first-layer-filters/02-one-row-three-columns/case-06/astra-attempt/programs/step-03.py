# WHY: Calibrate a low-dimensional spatial/channel metric using only folded
# kernel norms. The objective contains no inputs, outputs, or activations.
import numpy as np
from scipy.optimize import least_squares
w=np.asarray(W["conv1_w"],float).reshape(32,-1)
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)
def metric(t):
    L,p,rho,amp=np.exp(t[0]),t[1],t[2],np.exp(t[3])
    S=np.exp(-(dist/L)**p)
    C=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    return amp*np.kron(C,S)
def residual(t):
    Q=metric(t)
    return np.log(np.einsum("oi,ij,oj->o",w,Q,w))
bounds=([np.log(1),.5,.5,np.log(.1)],[np.log(100),2.,.995,np.log(5)])
sol=least_squares(residual,[np.log(12),1.3,.9,0],bounds=bounds,
                  ftol=1e-12,xtol=1e-12,gtol=1e-12)
t=sol.x
print("metric fit: L, exponent, channel correlation, amplitude",
      np.exp(t[0]),t[1],t[2],np.exp(t[3]))
print("log norm standard deviation",np.std(residual(t))/2)
print("source quadratic norms",np.round(np.exp(residual(t)/2),3))
print("spatial correlation by distance 1, sqrt(2), 2, sqrt(5)",
      np.exp(-(np.array([1,2**.5,2,5**.5])/np.exp(t[0]))**t[1]))
idx=np.array([6,7,8])
S=np.exp(-(dist/np.exp(t[0]))**t[1])
St=S[np.ix_(idx,idx)]
# Projection with each RGB kernel's spatial sum preserved exactly.
# For every old tap, find its minimum-error representation on the target taps.
P=np.linalg.solve(St,S[idx,:])
v=np.linalg.solve(St,np.ones(3))
P+=v[:,None]*(1-P.sum(0))[None,:]/v.sum()
wp=np.einsum("ocp,tp->oct",w.reshape(32,3,15),P).reshape(32,9)
C=t[2]*np.ones((3,3))+(1-t[2])*np.eye(3)
Qt=np.exp(t[3])*np.kron(C,St)
es=np.einsum("oi,ij,oj->o",w,metric(t),w)
ep=np.einsum("oi,ij,oj->o",wp,Qt,wp)
print("norm retention of sum-constrained projection",np.round(np.sqrt(ep/es),3))
print("spatial projection matrix",np.round(P,3))
np.savez("/work/metric_analysis.npz",parameters=t,projection=P,
         source_norm2=es,projected_norm2=ep)
