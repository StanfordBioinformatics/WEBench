# WHY: Estimate the bounded pairwise map solely from source/deployment covariance summaries; no network is evaluated.
import numpy as np
from scipy.optimize import minimize
from pathlib import Path
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
planes = D["planes"].astype(int)
lim = 4*np.pi/9
q0 = np.zeros(12)
for b, inds in enumerate(planes):
    cb, sb = C[np.ix_(inds,inds)], S[np.ix_(inds,inds)]
    ec, vc = np.linalg.eigh(cb)
    es, vs = np.linalg.eigh(sb)
    t = np.arctan2(vs[1,-1],vs[0,-1])-np.arctan2(vc[1,-1],vc[0,-1])
    t = (t+np.pi/2)%np.pi-np.pi/2
    q0[b] = np.clip(t,-lim,lim)
    r = np.array([[np.cos(q0[b]),-np.sin(q0[b])],[np.sin(q0[b]),np.cos(q0[b])]])
    q0[6+b] = np.clip(.5*np.log(np.trace(np.linalg.solve(cb,r.T@sb@r))/2),-.4,.4)
    print("pair", b, inds, "eigenvalues", ec, es, "initial angle/gain", q0[b], np.exp(q0[6+b]))

code = r'''
import numpy as np
from scipy.optimize._numdiff import approx_derivative
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
mu = D["mu"]
planes = D["planes"].astype(int)
n = D["deploy_x"].shape[0]
nu = n-1
lim = 4*np.pi/9
bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
def amap(q):
    A = np.zeros((12,12))
    for b,inds in enumerate(planes):
        t,g = q[b],np.exp(q[6+b])
        A[np.ix_(inds,inds)] = g*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return A
def objective(q, grad=True):
    A = amap(q)
    V = A @ C @ A.T
    iv = np.linalg.inv(V)
    sign, ld = np.linalg.slogdet(V)
    f = .5*nu*(ld+np.trace(iv@S))
    if not grad:
        return f
    G = .5*nu*(iv-iv@S@iv)
    J = np.array([[0.,-1.],[1.,0.]])
    dg = np.empty(12)
    for b, inds in enumerate(planes):
        E = np.zeros((12,12))
        E[np.ix_(inds,inds)] = J
        dV = E@V + V@E.T
        dg[b] = np.sum(G*dV)
        E[np.ix_(inds,inds)] = np.eye(2)
        dV = E@V + V@E.T
        dg[6+b] = np.sum(G*dV)
    return f,dg
def hessian(q):
    H = approx_derivative(lambda a:objective(a)[1],q,method="3-point")
    return (H+H.T)/2
'''
Path("/work/moment_model.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import moment_model as mm
fit = minimize(mm.objective, q0, jac=True, bounds=mm.bounds, method="L-BFGS-B",
               options={"ftol":1e-14,"gtol":1e-9,"maxiter":500})
q = fit.x
A = mm.amap(q)
H = mm.hessian(q)
Q = np.linalg.inv(H)
beta = m - A@D["mu"]
np.set_printoptions(precision=6,suppress=True,linewidth=150)
print("covariance solution:", fit.success, fit.message, "objective",fit.fun)
print("angles radians:",q[:6])
print("angles degrees:",np.degrees(q[:6]))
print("gains:",np.exp(q[6:]))
print("implied offset:",beta)
print("local angle s.d.:",np.sqrt(np.diag(Q)[:6]))
print("local log-gain s.d.:",np.sqrt(np.diag(Q)[6:]))
print("offset mean s.e.:",np.sqrt(np.diag(A@C@A.T)/64))
print("Hessian eigenvalues:",np.linalg.eigvalsh(H))
np.savez("/work/covariance_solution.npz", q=q, A=A, beta=beta, H=H, Q=Q, q0=q0)
