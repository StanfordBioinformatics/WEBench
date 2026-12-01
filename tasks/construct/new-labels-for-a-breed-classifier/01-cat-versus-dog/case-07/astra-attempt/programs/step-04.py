# WHY: Check sensitivity of the weight-only convex-mixture design to nonnegative weight geometry and incoming-weight energy.
# No weight row is used as a network input, and no activations, outputs, or behavioral scores are computed.
import numpy as np
from scipy.optimize import minimize
z = np.load("/work/head_weights.npz")
A,b,F,fb = (z[k] for k in ("A","b","F","fb"))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
C = A-A.mean(axis=0)
p0 = np.r_[np.full(6,1/6), np.full(14,1/14)]
s = np.r_[np.ones(6), -np.ones(14)]
q0=s*p0
v0=q0@A
E=np.zeros((2,20)); E[0,:6]=1; E[1,6:]=1
cons={"type":"eq","fun":lambda p:E@p-1,"jac":lambda p:E}
relevance=np.maximum(np.sum(F*F,axis=1)-1/3, 0)
relevance /= relevance.mean()
geometries={
    "centered":C,
    "incoming_energy_weighted":C*np.sqrt(relevance)[None,:],
    "positive_centered":np.maximum(C,0),
    "positive_original":np.maximum(A,0),
}
vectors=[]
for name,M in geometries.items():
    M=M-M.mean(axis=0)
    B=s[:,None]*M
    G=B@B.T
    lam=np.median(np.linalg.eigvalsh(M@M.T)[1:])
    R=G+lam*np.eye(20)
    res=minimize(lambda p:.5*p@R@p,p0,jac=lambda p:R@p,
                 constraints=cons,bounds=[(0,None)]*20,method="SLSQP",
                 options={"ftol":1e-13,"maxiter":1000})
    assert res.success
    q=s*res.x
    v=q@A
    vectors.append(v/np.linalg.norm(v))
    print(name, "lambda",lam)
    print("coefficients",q)
    print("cosine to uniform",v@v0/(np.linalg.norm(v)*np.linalg.norm(v0)))
    print("bias",q@b,"sum",v.sum())
print("direction cosine matrix in listed geometry order:\n",np.array(vectors)@np.array(vectors).T)
for name,M in [("positive original", np.maximum(A,0)),("positive centered",np.maximum(C,0))]:
    v=q0@M
    print(name,"direct aggregation cosine to uniform",v@v0/(np.linalg.norm(v)*np.linalg.norm(v0)),
          "sum",v.sum(),"norm",np.linalg.norm(v))
print("low incoming-energy feature indices:",np.flatnonzero(relevance<.3))
