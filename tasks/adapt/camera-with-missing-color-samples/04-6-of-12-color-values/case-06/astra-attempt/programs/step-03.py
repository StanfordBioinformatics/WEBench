# WHY: Recover input moments algebraically from weight tensors and stored BN statistics.
# No network is evaluated and no input examples are generated.
import numpy as np
from scipy.optimize import least_squares
S = dict(np.load("/work/source_arrays.npz"))
V = S["conv1_w"].reshape(96,3,4)
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
T = np.einsum("ocs,ms->omc",V,H)
pairs = [(c,d) for c in range(3) for d in range(c,3)]
A = np.stack([T[:,m,c]*T[:,m,d]*(1 if c==d else 2)
              for m in range(4) for c,d in pairs],axis=1)
b = S["bn1_var"]
def blocks(u):
    B=np.zeros((4,3,3))
    for m in range(4):
        for j,(c,d) in enumerate(pairs):
            B[m,c,d]=B[m,d,c]=u[m*6+j]
    return B
np.set_printoptions(precision=6,suppress=True)
for kind,scale in [("absolute",np.ones(96)),("relative",b+0.01),
                   ("sqrt",np.sqrt(b+0.01))]:
    coef=np.linalg.lstsq(A/scale[:,None],b/scale,rcond=None)[0]
    B=blocks(coef)
    print("\n",kind,"rank",np.linalg.matrix_rank(A/scale[:,None]),
          "relative RMS",np.sqrt(np.mean(((A@coef-b)/(b+0.01))**2)))
    for m in range(4):
        print("mode",m,"covariance\n",B[m],"eigenvalues",np.linalg.eigvalsh(B[m]))
D=V.sum(axis=2)
mu=np.linalg.lstsq(D,S["bn1_mean"],rcond=None)[0]
print("\nstationary standardized RGB mean",mu)
print("mean-equation RMS",np.sqrt(np.mean((D@mu-S["bn1_mean"])**2)))
print("mean-equation max error",np.max(np.abs(D@mu-S["bn1_mean"])))
np.savez("/work/moment_equations.npz",A=A,b=b,H=H,T=T,mu=mu)
