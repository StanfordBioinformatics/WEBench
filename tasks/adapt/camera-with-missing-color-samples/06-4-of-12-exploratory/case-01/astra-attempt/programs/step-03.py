# WHY: Decompose supplied first-layer weight/BN arrays into a stationary patch covariance.
# This evaluates no network on any input and uses no examples or EXECUTE results.
import numpy as np
S = np.load("/work/source_arrays.npz")
C = S["conv1_w"].reshape(96,12)
mean = S["bn1_mean"]
var = S["bn1_var"]
Cs = S["conv1_w"].sum(axis=(2,3))
mu, *_ = np.linalg.lstsq(Cs, mean, rcond=None)
print("Inferred standardized RGB mean:",mu, "unstandardized:", .25*mu+.5)
print("BN mean equation relative residual:", np.linalg.norm(Cs@mu-mean)/np.linalg.norm(mean))
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
T = np.kron(np.eye(3), H)
F = C @ T.T
pairs = [(a,b) for a in range(3) for b in range(a,3)]
def decompose(groups):
    bases=[]
    for group in groups:
        for a,b in pairs:
            B=np.zeros((12,12))
            for k in group:
                B[4*a+k,4*b+k]=1
                B[4*b+k,4*a+k]=1
            bases.append(T.T@B@T)
    B=np.array(bases)
    design=np.einsum("oi,kij,oj->ok",C,B,C)
    coef=np.linalg.lstsq(design,var,rcond=None)[0]
    cov=np.einsum("k,kij->ij",coef,B)
    residual=design@coef-var
    modes=T@cov@T.T
    print("Groups:",groups,"design condition:",np.linalg.cond(design))
    print("Relative variance residual:",np.linalg.norm(residual)/np.linalg.norm(var))
    print("Absolute residual RMS/max:",np.sqrt(np.mean(residual**2)),np.max(abs(residual)))
    for k in range(4):
        idx=np.arange(3)*4+k
        block=modes[np.ix_(idx,idx)]
        print("mode",k,"covariance:\n",block,"\neigenvalues:",np.linalg.eigvalsh(block))
    return cov
np.set_printoptions(precision=6,suppress=True,linewidth=140)
cov_iso=decompose([[0],[1,2],[3]])
cov_aniso=decompose([[0],[1],[2],[3]])
np.savez("/work/patch_stats.npz",mu=mu,cov_iso=cov_iso,cov_aniso=cov_aniso,T=T)
