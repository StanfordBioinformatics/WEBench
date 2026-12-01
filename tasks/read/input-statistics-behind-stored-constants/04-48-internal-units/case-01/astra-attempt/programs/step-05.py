# WHY: Independently verify the recovered law using closed-form truncated Gaussian moments, then save the required tensors.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
import sys
sys.path.insert(0, "/work")
from law_equations import Equations, gaussian_relu_cov

sol = np.load("/work/moment_solution.npz")
mu = np.asarray(sol["mu"], dtype=np.float64)
Sigma = np.asarray((sol["Sigma"] + sol["Sigma"].T)/2, dtype=np.float64)
A, B = W["W1"], W["W2"]

mean_z1 = A @ mu + W["b1"]
cov_z1 = A @ Sigma @ A.T
var_z1 = np.diag(cov_z1)
offset = W["be1"] + W["g1"]*(mean_z1-W["m1"])/np.sqrt(W["v1"])
sd = np.abs(W["g1"])*np.sqrt(var_z1/W["v1"])
a = offset/sd
phi = np.exp(-a*a/2)/np.sqrt(2*np.pi)
eh = sd*(phi+a*ndtr(a))
vh = sd*sd*((1+a*a)*ndtr(a)+a*phi)-eh*eh
rho = cov_z1 / np.sqrt(var_z1[:, None]*var_z1[None, :])
rho *= np.sign(W["g1"])[:, None]*np.sign(W["g1"])[None, :]
C = np.diag(vh)

def normalized_product_moment(a, b, r):
    pa = np.exp(-a*a/2)/np.sqrt(2*np.pi)
    pb = np.exp(-b*b/2)/np.sqrt(2*np.pi)
    if r > 1-1e-13:
        lo, hi = min(a, b), max(a, b)
        return (1+a*b)*ndtr(lo) + hi*np.exp(-lo*lo/2)/np.sqrt(2*np.pi)
    if r < -1+1e-13:
        if a+b <= 0:
            return 0.0
        return (a*b-1)*(ndtr(b)-ndtr(-a)) + b*pa + a*pb
    def density_angle(t):
        z = np.sin(t)
        return np.exp(-((a-b)**2/(4*(1-z))+(a+b)**2/(4*(1+z))))/(2*np.pi)
    P = ndtr(a)*ndtr(b) + quad(density_angle, 0, np.arcsin(r),
                              epsabs=1e-13, epsrel=1e-13, limit=300)[0]
    root = np.sqrt(1-r*r)
    boundary = root*np.exp(-(a*a+b*b-2*r*a*b)/(2*(1-r*r)))/(2*np.pi)
    return ((a*b+r)*P + a*pb*ndtr((a-r*b)/root)
            + b*pa*ndtr((b-r*a)/root) + boundary)

for i in range(48):
    for j in range(i):
        second = sd[i]*sd[j]*normalized_product_moment(a[i], a[j], float(np.clip(rho[i, j], -1, 1)))
        C[i, j] = C[j, i] = second-eh[i]*eh[j]

mean_z2 = B @ eh + W["b2"]
var_z2 = np.einsum("ij,jk,ik->i", B, C, B)
for name, calc in [("m1", mean_z1), ("v1", var_z1), ("m2", mean_z2), ("v2", var_z2)]:
    error = calc-W[name]
    print(name, "max absolute residual:", np.max(np.abs(error)),
          "max relative residual:", np.max(np.abs(error)/np.maximum(np.abs(W[name]), 1e-15)))

eq = Equations()
f, J = eq.residual_jacobian(sol["x"], n=192)
c96, _ = gaussian_relu_cov(eq.R @ sol["x"], eq.a, eq.b, n=96)
c192, _ = gaussian_relu_cov(eq.R @ sol["x"], eq.a, eq.b, n=192)
print("96-vs-192-point covariance quadrature max difference:", np.max(np.abs(c96-c192)))
print("Final moment Jacobian minimum singular value:", np.linalg.svd(J, compute_uv=False)[-1])
print("Minimum Sigma eigenvalue:", np.linalg.eigvalsh(Sigma).min())
print("Symmetry error:", np.max(np.abs(Sigma-Sigma.T)))
assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.isfinite(mu).all() and np.isfinite(Sigma).all()
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) <= 1e6
assert np.linalg.eigvalsh(Sigma).min() > 0
assert np.max(np.abs(var_z2-W["v2"])) < 1e-10
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz with keys mu, Sigma.")
