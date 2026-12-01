# WHY: Verify analytic moment integration, then apply weighted PCA to the
# analytically derived output covariance. This is a weights-only decomposition.
import sys
sys.path.insert(0,"/work")
import numpy as np
from moments import MomentEquations
w = np.load("/work/source_weights.npz")
sol = np.load("/work/law_solution.npz")
t = sol["t"]
m96 = MomentEquations(96)
m256 = MomentEquations(256)
C96 = m96.hidden_covariance(t)
C = m256.hidden_covariance(t)
f256,_ = m256.evaluate(t)
print("96 vs 256 quadrature max covariance difference:", np.max(np.abs(C96-C)))
print("256-node normalization residual RMS/max:",
      np.sqrt(np.mean(f256*f256)), np.max(np.abs(f256)))
print("Hidden covariance eigenvalues:", np.linalg.eigvalsh(C))
scale = w["g2"]/np.sqrt(w["v2"])
A2 = scale[:,None]*w["W2"]
Cy = A2@C@A2.T
Cy = (Cy+Cy.T)/2
lam,Q = np.linalg.eigh(Cy)
ix = np.argsort(lam)[::-1]
lam,Q = lam[ix],Q[:,ix]
r = int(w["rank"][0])
P = Q[:,:r]
U = P/scale[:,None]
V = P.T@A2
mh = m256.mh
b = w["m2"]-U@(V@mh)
np.savez("/work/answer.npz",
         U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),
         b=np.asarray(b,dtype=np.float64))
R = A2-scale[:,None]*(U@V)
risk = np.trace(R@C@R.T)
total = np.trace(Cy)
print("Output covariance spectrum:", lam[:48])
print("Population total centered output energy:",total)
print("Sum g2 squared:",np.sum(w["g2"]**2))
print("Population squared error:",risk)
print("Population relative squared error:",risk/total)
print("Gate:",float(w["gate"][0]))
print("Mean preservation max residual:",
      np.max(np.abs(U@(V@mh)+b-(w["W2"]@mh+w["b2"]))))
print("Factor magnitude maxima:",*[np.max(np.abs(a)) for a in (U,V,b)])
print("Product rank:",np.linalg.matrix_rank(U@V))
np.savez("/work/analytic_diagnostics.npz",C=C,Cy=Cy,Sigma=sol["Sigma"],
         mh=mh,eigenvalues=lam,population_error=risk/total)
