# WHY: Define and differentiate the bounded Gaussian moment likelihood for the
# unknown sensor parameters. This calculation never evaluates a network.
import numpy as np
from scipy.optimize import minimize

code = r'''
import numpy as np
s = np.load("/work/statistics.npz")
order = s["planes"].astype(int).ravel()
C = s["C"][np.ix_(order,order)]
S = s["S"][np.ix_(order,order)]
mu = s["mu"][order]
m = s["m"][order]
n = int(s["n"])
J = np.linalg.inv(C)
lo = np.r_[np.full(6,-4*np.pi/9),np.full(6,-.4),np.full(12,-1.5)]
hi = -lo
rows = np.arange(0,12,2)

def matrices(q):
    q = np.atleast_2d(q)
    t, l = q[:,:6], q[:,6:12]
    c, ss = np.cos(t)*np.exp(-l), np.sin(t)*np.exp(-l)
    B = np.zeros((len(q),12,12))
    B[:,rows,rows] = c
    B[:,rows,rows+1] = ss
    B[:,rows+1,rows] = -ss
    B[:,rows+1,rows+1] = c
    return B

def value_grad(q):
    q = np.atleast_2d(q)
    B = matrices(q)
    u = m-q[:,12:]
    v = np.einsum("bij,bj->bi",B,u)-mu
    Jv = v@J
    JBS = J@B@S
    val = (2*n*q[:,6:12].sum(axis=1)
           +(n-1)/2*np.sum(B*JBS,axis=(1,2))
           +n/2*np.sum(v*Jv,axis=1))
    G = (n-1)*JBS+n*Jv[:,:,None]*u[:,None,:]
    blocksG = G.reshape(-1,6,2,6,2)[:,np.arange(6),:,np.arange(6),:]
    blocksB = B.reshape(-1,6,2,6,2)[:,np.arange(6),:,np.arange(6),:]
    dtheta = np.stack((blocksB[:,:,1,:],-blocksB[:,:,0,:]),axis=2)
    grad = np.empty_like(q)
    grad[:,:6] = np.sum(blocksG*dtheta,axis=(2,3))
    grad[:,6:12] = 2*n-np.sum(blocksG*blocksB,axis=(2,3))
    grad[:,12:] = -n*np.einsum("bij,bi->bj",B,Jv)
    return val, grad

def forward(q):
    q = np.atleast_2d(q)
    t, l = q[:,:6], q[:,6:12]
    c, ss = np.cos(t)*np.exp(l), np.sin(t)*np.exp(l)
    A = np.zeros((len(q),12,12))
    A[:,rows,rows] = c
    A[:,rows,rows+1] = -ss
    A[:,rows+1,rows] = ss
    A[:,rows+1,rows+1] = c
    return A
'''
open("/work/sensor_model.py","w").write(code)
import sys
sys.path.insert(0,"/work")
import sensor_model as sm

f = np.load("/work/covariance_fit.npz")
q0 = np.r_[f["p"],np.clip(f["beta"][sm.order],-1.49,1.49)]
val,g = sm.value_grad(q0)
eps = 1e-6
gn = np.array([(sm.value_grad(q0+np.eye(24)[j]*eps)[0][0]-
                sm.value_grad(q0-np.eye(24)[j]*eps)[0][0])/(2*eps)
               for j in range(24)])
print("gradient finite-difference maximum error:",np.max(np.abs(gn-g[0])))

def fg(q):
    v,g = sm.value_grad(q)
    return v[0],g[0]
fit = minimize(fg,q0,jac=True,method="L-BFGS-B",bounds=list(zip(sm.lo,sm.hi)),
               options={"ftol":1e-13,"gtol":1e-7,"maxiter":1500})
q = fit.x
print("joint bounded likelihood optimization:",fit.success,fit.message)
print("angles(deg):",np.degrees(q[:6]))
print("gains:",np.exp(q[6:12]))
beta = np.empty(12)
beta[sm.order] = q[12:]
print("offsets:",beta)
A = sm.forward(q)[0]
mean = A@sm.mu+q[12:]
mean_original_order = np.empty(12)
mean_original_order[sm.order] = mean
print("bounded model deployment mean:",mean_original_order)
H = np.column_stack([(fg(q+np.eye(24)[j]*1e-5)[1]-
                      fg(q-np.eye(24)[j]*1e-5)[1])/(2e-5)
                     for j in range(24)])
H = (H+H.T)/2
print("Hessian minimum eigenvalue:",np.linalg.eigvalsh(H)[0])
V = np.linalg.inv(H)
print("local joint SD:",np.sqrt(np.diag(V)))
np.savez("/work/joint_fit.npz",q=q,V=V,H=H)
