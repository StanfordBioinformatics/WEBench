# WHY: Refine the weight-derived covariance, compute the population-optimal weighted rank-12 approximation, and write the submission tensors.
import sys
sys.path.insert(0,"/work")
import numpy as np
from moment_model import MomentModel
model=MomentModel(order=192)
saved=np.load("/work/recovered_moments.npz")
p=saved["p"].copy()
for k in range(4):
    res,J=model.equations(p)
    step=np.linalg.lstsq(J,-res,rcond=1e-12)[0]
    if np.linalg.eigvalsh(model.whitened_sigma(p+step))[0]<=0:
        raise RuntimeError("Unexpected non-positive covariance refinement")
    p+=step
C=model.covariance(p)
d=model.d
scale=d["g2"]/np.sqrt(d["v2"])
M=scale[:,None]*d["W2"]
Cy=M@C@M.T
Cy=(Cy+Cy.T)/2
e,Q=np.linalg.eigh(Cy)
ix=np.argsort(e)[::-1]
e,Q=e[ix],Q[:,ix]
r=int(d["rank"][0])
P=Q[:,:r]
U=P/scale[:,None]
V=P.T@M
b=d["m2"]-U@(V@model.mean)
np.savez("/work/answer.npz",U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),b=np.asarray(b,dtype=np.float64))
np.savez("/work/recovered_moments.npz",p=p,Sigma=model.sigma(p),
         hidden_mean=model.mean,hidden_cov=C,residual=model.equations(p,False))
model384=MomentModel(order=384)
C384=model384.covariance(p)
print("Final relative v2 discrepancy:",np.max(np.abs(model.equations(p,False))))
print("192/384 covariance quadrature discrepancy:",np.max(np.abs(C-C384)))
print("First-layer variance relative discrepancy:",
      np.max(np.abs(np.einsum("ia,ab,ib->i",model.B,model.sigma(p),model.B)-1)))
print("Sigma minimum eigenvalue:",np.linalg.eigvalsh(model.sigma(p))[0])
print("Hidden covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Output covariance eigenvalues:",e[:48])
print("Total output variance:",np.trace(Cy),"normalization reference:",np.sum(d["g2"]**2))
print("Analytic population relative squared error:",np.sum(e[r:])/np.trace(Cy))
print("Gate:",d["gate"][0])
print("Maximum absolute entries:",{k:float(np.max(np.abs(x))) for k,x in [("U",U),("V",V),("b",b)]})
print("Output population mean preservation:",np.max(np.abs(scale*(U@(V@model.mean)+b-d["m2"]))))
