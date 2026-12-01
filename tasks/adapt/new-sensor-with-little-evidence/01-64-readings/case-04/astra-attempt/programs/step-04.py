# WHY: Repair block indexing and validate the sensor-likelihood derivatives.
from pathlib import Path
p = Path("/work/sensor_model.py")
code = p.read_text()
code = code.replace(
    'G.reshape(-1,6,2,6,2)[:,np.arange(6),:,np.arange(6),:]',
    'np.stack([G[:,2*b:2*b+2,2*b:2*b+2] for b in range(6)],axis=1)')
code = code.replace(
    'B.reshape(-1,6,2,6,2)[:,np.arange(6),:,np.arange(6),:]',
    'np.stack([B[:,2*b:2*b+2,2*b:2*b+2] for b in range(6)],axis=1)')
p.write_text(code)

import numpy as np
from scipy.optimize import minimize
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
