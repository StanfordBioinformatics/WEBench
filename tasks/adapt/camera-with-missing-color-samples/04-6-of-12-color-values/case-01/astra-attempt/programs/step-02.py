# WHY: Recover local first and second moments algebraically from supplied weight arrays;
# no image, network output, or hidden activation is evaluated.
import numpy as np
from scipy.linalg import hadamard

S = dict(np.load("/work/source_arrays.npz"))
K = S["conv1_w"].reshape(96,12)
m, v = S["bn1_mean"], S["bn1_var"]
np.set_printoptions(precision=6, suppress=True, linewidth=150)

# Local stationarity gives one mean per RGB channel.
M = K.reshape(96,3,4).sum(axis=2)
mu = np.linalg.lstsq(M, m, rcond=None)[0]
print("Standardized RGB mean:", mu, "RGB mean:", (mu+2)/4)
print("Mean residual RMS:", np.sqrt(np.mean((M@mu-m)**2)), "mean RMS:", np.sqrt(np.mean(m*m)))

# Orthogonal 2x2 spatial modes, independently for each RGB channel.
H = hadamard(4)/2
T = np.kron(np.eye(3), H)
F = (K@T.T).reshape(96,3,4)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
def mode_system(groups):
    cols = []
    for modes in groups:
        for i,j in pairs:
            cols.append(sum(F[:,i,t]*F[:,j,t] for t in modes)*(1 if i==j else 2))
    return np.array(cols).T

diagnostics = {}
for label, groups in [("isotropic", [[0],[1,2],[3]]), ("axis", [[0],[1],[2],[3]])]:
    A = mode_system(groups)
    c = np.linalg.lstsq(A, v, rcond=None)[0]
    blocks = []
    for g in range(len(groups)):
        C = np.zeros((3,3))
        for t,(i,j) in enumerate(pairs):
            C[i,j] = C[j,i] = c[6*g+t]
        blocks.append(C)
    print("\n",label,"coefficient condition:",np.linalg.cond(A))
    print("Variance residual RMS:",np.sqrt(np.mean((A@c-v)**2)),
          "relative:",np.linalg.norm(A@c-v)/np.linalg.norm(v))
    for modes,C in zip(groups,blocks):
        print("Modes",modes,"\n",C,"\neigenvalues:",np.linalg.eigvalsh(C))
    diagnostics[label] = (groups, blocks)

# Unconstrained covariance inversion is inspected only for conditioning and consistency.
pairs12 = [(i,j) for i in range(12) for j in range(i,12)]
Afull = np.array([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs12]).T
cf = np.linalg.lstsq(Afull, v, rcond=None)[0]
Cf = np.zeros((12,12))
for c,(i,j) in zip(cf,pairs12):
    Cf[i,j] = Cf[j,i] = c
print("\nFull system condition:",np.linalg.cond(Afull))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(Cf))
print("Full residual relative:",np.linalg.norm(Afull@cf-v)/np.linalg.norm(v))

# Inspect the exact six-dimensional locally constant-chromaticity camera model.
R=S["cam_resp"]
Bfull=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                Bfull[k*4+2*a+b,c*4+2*a+b]=R[a,b,k,c]
active=np.flatnonzero(np.linalg.norm(Bfull,axis=1)>0)
B=Bfull[active]
U=np.zeros((12,6))
for c in range(3):
    U[c*4:(c+1)*4,c]=.5
for t in range(1,4):
    U[:,2+t]=np.tile(H[t]/np.sqrt(3),3)
print("\nActive camera rows:",active)
print("Achromatic-detail subspace singular values:",np.linalg.svd(B@U,compute_uv=False))
print("Achromatic-detail condition:",np.linalg.cond(B@U))

out = dict(K=K, mu=np.repeat(mu,4), T=T, B=B, Bfull=Bfull, active=active)
for name,(groups,blocks) in diagnostics.items():
    Q=np.zeros((12,12))
    for modes,C in zip(groups,blocks):
        for t in modes:
            ix=np.array([t,4+t,8+t])
            Q[np.ix_(ix,ix)]=C
    out["C_"+name]=T.T@Q@T
np.savez("/work/moment_analysis.npz", **out)
