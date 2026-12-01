# WHY: Build a bounded statistical model of the sensor transform using only supplied means/covariances.
import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.stats import skew, kurtosis
D = np.load("/work/source_data.npz")
T = np.load("/work/stats.npz")
E = np.load("/work/covariance_estimate.npz")
code = r'''
import numpy as np
D = np.load("/work/source_data.npz")
T = np.load("/work/stats.npz")
C, S, m = T["C"], T["S"], T["mean"]
mu = D["mu"]
pairs = D["planes"].astype(int)
order = pairs.ravel()
Ci = np.linalg.inv(C)[np.ix_(order,order)]
Sp = S[np.ix_(order,order)]
mp, mup = m[order], mu[order]
n = len(D["deploy_x"])
lim = 4*np.pi/9
lo = np.r_[np.full(6,-lim),np.full(6,-.4),np.full(12,-1.5)]
hi = -lo

def transform(p):
    A = np.zeros((12,12))
    for b,ij in enumerate(pairs):
        c,s = np.cos(p[b]), np.sin(p[b])
        A[np.ix_(ij,ij)] = np.exp(p[6+b])*np.array([[c,-s],[s,c]])
    return A

def potential(p, grad=True):
    c,s = np.cos(p[:6]),np.sin(p[:6])
    g = np.exp(-p[6:12])
    B = np.zeros((12,12))
    j = 2*np.arange(6)
    B[j,j] = g*c
    B[j,j+1] = g*s
    B[j+1,j] = -g*s
    B[j+1,j+1] = g*c
    M = B@Sp@B.T
    v = B@(mp-p[12:][order])
    q = v-mup
    cq = Ci@q
    f = .5*n*(4*p[6:12].sum() + np.sum(Ci*M) + q@cq)
    if not grad:
        return f
    H = M@Ci
    # Jv = [-v_second, v_first].
    gg = np.empty(24)
    gg[:6] = -n*(H[j,j+1]-H[j+1,j] - v[j+1]*cq[j] + v[j]*cq[j+1])
    gg[6:12] = n*(2-H[j,j]-H[j+1,j+1]-v[j]*cq[j]-v[j+1]*cq[j+1])
    gb = -n*(B.T@cq)
    gg[12+order] = gb
    return f,gg
'''
open("/work/sensor_model.py","w").write(code)
exec(code)
p0 = np.r_[E["params"],np.clip(E["beta"],-1.5,1.5)]
print("gradient finite-difference error",check_grad(lambda p:potential(p)[0],lambda p:potential(p)[1],p0))
r = minimize(potential,p0,jac=True,method="L-BFGS-B",bounds=list(zip(lo,hi)),
             options={"ftol":1e-14,"gtol":1e-8,"maxiter":2000})
np.set_printoptions(precision=7,suppress=True,linewidth=160)
print("joint MAP",r.fun,r.success)
print("theta",r.x[:6])
print("loggain",r.x[6:12])
print("beta",r.x[12:])
A=transform(r.x)
delta=np.linalg.solve(A,T["mean"]-r.x[12:])-D["mu"]
print("source-whitened mean residual",D["P"]@delta)
# Approximate local curvature, based on the moment likelihood only.
eps=1e-5
H=np.column_stack([(potential(r.x+eps*np.eye(24)[j])[1]-potential(r.x-eps*np.eye(24)[j])[1])/(2*eps) for j in range(24)])
H=(H+H.T)/2
print("Hessian eigenvalue range",np.linalg.eigvalsh(H)[[0,-1]])
print("unconstrained local standard errors",np.sqrt(np.diag(np.linalg.inv(H))))
X=D["deploy_x"]-T["mean"]
V,U=np.linalg.eigh(T["S"])
Z=X@U/np.sqrt(V)
print("deployment covariance-principal skew",skew(Z,axis=0,bias=False))
print("deployment covariance-principal excess kurtosis",kurtosis(Z,axis=0,bias=False))
np.savez("/work/joint_map.npz",params=r.x,A=A,H=H,fun=r.fun)
