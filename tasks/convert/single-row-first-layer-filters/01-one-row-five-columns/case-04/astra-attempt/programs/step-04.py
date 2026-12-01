# WHY: Infer a compact stationary covariance model from folded-kernel quadratic norms only.
# No network is run, and no examples or activation targets enter this optimization.
import numpy as np
from scipy.optimize import least_squares
w = np.asarray(W["conv1_w"])
N = 128
freq = (np.arange(N)-N//2)*(2*np.pi/N)
fy,fx = np.meshgrid(freq,freq,indexing="ij")
r2 = (fx*fx+fy*fy).ravel()
lags = [(dy,dx) for dy in range(3) for dx in range(5)]
cosines = np.array([(np.cos(dy*fy)*np.cos(dx*fx)).ravel() for dy,dx in lags])
p = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy = np.abs(p[:,None,0]-p[None,:,0])
dx = np.abs(p[:,None,1]-p[None,:,1])
lookup = dy*5+dx
ww=w.reshape(32,3,15)
auto_lum=np.einsum("op,oq->opq",ww.sum(axis=1),ww.sum(axis=1))
auto_ind=np.einsum("ocp,ocq->opq",ww,ww)
qlum=np.array([auto_lum[:,lookup==j].sum(axis=1) for j in range(15)]).T
qind=np.array([auto_ind[:,lookup==j].sum(axis=1) for j in range(15)]).T
def calc(t):
    alpha, blur, rho, logamp=t
    s=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
    cv=cosines@s/s.sum()
    q=(rho*(qlum@cv)+(1-rho)*(qind@cv))*np.exp(logamp)
    return q,cv
def residual(t):
    q,_=calc(t)
    # Common unit quadratic norm models approximately equal folded BN scales.
    return np.log(np.maximum(q,1e-12))
fit=least_squares(residual,[2.5,0.6,0.9,0.0],
                  bounds=([1.5,0.0,0.65,-3.0],[4.0,1.5,0.995,3.0]),
                  max_nfev=300,ftol=1e-11,xtol=1e-11,gtol=1e-11)
q,cv=calc(fit.x)
C=cv[lookup]
rho=fit.x[2]
color=np.exp(fit.x[3])*(rho*np.ones((3,3))+(1-rho)*np.eye(3))
idx=np.arange(5,10)
P=np.linalg.solve(C[np.ix_(idx,idx)],C[idx,:]).T
wp=np.einsum("ocp,pq->ocq",ww,P)
qp=np.einsum("ocp,cd,pq,odq->o",wp,color,C[np.ix_(idx,idx)],wp)
importance=np.sqrt(np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3)))
print("Fit alpha, blur, RGB correlation, variance:",fit.x[:3],np.exp(fit.x[3]))
print("Log-quadratic-norm residual RMS:",np.sqrt(np.mean(residual(fit.x)**2)))
print("Neighbor correlations:",C[7,8],C[7,9])
print("Kernel RMS:",np.round(np.sqrt(q),3))
print("Projected/source RMS:",np.round(np.sqrt(qp/q),3))
print("Kernel RMS vs conv2-channel-norm correlation:",np.corrcoef(np.sqrt(q),importance)[0,1])
print("Off-row projection:\n",np.round(P[:5],4))
np.savez("/work/weight_prior.npz",spatial=C,color=color,projection=P,
         params=fit.x,source_quadratics=q,projected_quadratics=qp)
