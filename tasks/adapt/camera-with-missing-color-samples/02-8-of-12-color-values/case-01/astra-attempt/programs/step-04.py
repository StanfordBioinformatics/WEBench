# WHY: Analyze uncertainty and conditioning of the weights-only moment
# inversion, without evaluating a network on any input.
import numpy as np
from scipy.optimize import least_squares
z = np.load("/work/weight_moments.npz")
A, v, modes = z["A"], z["v"], z["modes"]
theta = np.linalg.lstsq(A,v,rcond=None)[0]
sigma = np.linalg.norm(A@theta-v) / np.sqrt(len(v)-len(theta))
se = sigma*np.sqrt(np.diag(np.linalg.inv(A.T@A))).reshape(4,6)
print("Moment residual RMS estimate:", sigma)
print("Covariance coefficient standard-error estimates:\n", se)

pairs = [(i,j) for i in range(3) for j in range(i,3)]
def pack(M):
    return np.array([M[i,j] for i,j in pairs])
# A separable reference estimates only one spatial scale per Haar mode.
p0 = np.r_[pack(modes[0]),
           [np.trace(M)/np.trace(modes[0]) for M in modes[1:]]]
def sep_theta(p):
    return np.concatenate([p[:6]] + [p[:6]*s for s in p[6:]])
r = least_squares(lambda p: A@sep_theta(p)-v, p0,
                  xtol=1e-13, ftol=1e-13, gtol=1e-13)
C0 = np.zeros((3,3))
for t,(i,j) in enumerate(pairs):
    C0[i,j] = C0[j,i] = r.x[t]
sep_modes = np.stack([C0] + [s*C0 for s in r.x[6:]])
print("Separable spatial scales:", np.r_[1.,r.x[6:]])
print("Separable moment residual:",
      np.linalg.norm(A@sep_theta(r.x)-v)/np.linalg.norm(v))
for i,M in enumerate(sep_modes):
    print("Separable mode",i,"eigenvalues:",np.linalg.eigvalsh(M))

R = np.asarray(W["cam_resp"])
M = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s] = R[a,b,k,c]
active = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
M = M[active]
H = z["H"]
def assemble(cm):
    return np.einsum("mcd,ms,mt->csdt",cm,H,H).reshape(12,12)
S = assemble(sep_modes)
Q = M@S@M.T
L = np.linalg.solve(Q,M@S).T
E = S-L@M@S
K = np.asarray(W["conv1_w"]).reshape(96,12)
ev = np.einsum("oi,ij,oj->o", K,E,K)
ratios = ev / np.asarray(W["bn1_var"])
print("Camera observation covariance condition:", np.linalg.cond(Q))
print("Reference conditional variance / source BN variance quantiles:",
      np.quantile(ratios,[0,.25,.5,.75,.9,1]))
print("Reference reconstruction operator norm:",np.linalg.norm(L,2))
print("Exact measurement-consistency residual:",
      np.max(np.abs(M@L-np.eye(8))))
np.savez("/work/covariance_reference.npz", sep_modes=sep_modes,
         sigma=sigma,se=se, M=M, active=active)
