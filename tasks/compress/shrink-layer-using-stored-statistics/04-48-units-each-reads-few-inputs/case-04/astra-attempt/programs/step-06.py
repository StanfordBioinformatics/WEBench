# WHY: Validate analytic integration accuracy and construct the optimal rank-12 linear compression for the recovered population covariance.
import numpy as np, sys
sys.path.insert(0,"/work")
from gaussian_moments import GaussianMoments
d = dict(np.load("/work/source_weights.npz"))
setup = np.load("/work/moment_setup.npz")
law = np.load("/work/recovered_law.npz")
Hs = []
for order in (96,192,384):
    gm = GaussianMoments(d, setup["S0"], order=order)
    H = gm.covariance(law["Sigma"])
    Hs.append(H)
    vpred = np.einsum("ij,jk,ik->i", d["W2"], H, d["W2"])
    print("quadrature order",order,"max relative v2 discrepancy",np.max(np.abs(vpred/d["v2"]-1)))
print("covariance changes, 96->192 and 192->384:",
      np.max(np.abs(Hs[1]-Hs[0])), np.max(np.abs(Hs[2]-Hs[1])))
H = Hs[-1]
scale = d["g2"]/np.sqrt(d["v2"])
A = scale[:,None]*d["W2"]
C = A@H@A.T
C = (C+C.T)/2
eig, P = np.linalg.eigh(C)
ix = np.argsort(eig)[::-1]
eig, P = eig[ix], P[:,ix]
r = int(d["rank"][0])
Pr = P[:,:r]
U = Pr/scale[:,None]
V = Pr.T@A
b = d["m2"]-U@(V@law["mh"])
np.savez("/work/answer.npz", U=U.astype(np.float64), V=V.astype(np.float64), b=b.astype(np.float64))
err = (A-scale[:,None]*(U@V))
expected_numerator = np.trace(err@H@err.T)
expected_denominator = np.sum(d["g2"]**2)
print("output covariance leading eigenvalues:", eig[:24])
print("population relative squared error:",expected_numerator/expected_denominator)
print("gate:",d["gate"][0])
print("population denominator and covariance trace:",expected_denominator,np.trace(C))
print("mean preservation residual:",np.max(np.abs(U@(V@law["mh"])+b-d["m2"])))
print("factor max absolute entries:",*[np.max(np.abs(q)) for q in (U,V,b)])
np.savez("/work/compression_analysis.npz", H=H, C=C, eigenvalues=eig,
         expected_error=expected_numerator/expected_denominator)
