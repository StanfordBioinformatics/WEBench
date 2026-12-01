# WHY: Infer local input covariance from algebraic relations among conv1 weights and stored BN statistics; no images or network execution.
import numpy as np
from scipy.optimize import least_squares
Z = np.load("/work/source_arrays.npz")
K = Z["conv1_w"].reshape(96,3,4)
H = np.array([[1,1,1,1],[-1,1,-1,1],[-1,-1,1,1],[1,-1,-1,1]],dtype=float)/2
F = np.einsum("ocs,ms->ocm",K,H)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
X = np.stack([F[:,i,m]*F[:,j,m]*(1 if i==j else 2)
              for m in range(4) for i,j in pairs],axis=1)
v = Z["bn1_var"]
def unpack(t):
    C = np.zeros((4,3,3))
    for m in range(4):
        for k,(i,j) in enumerate(pairs):
            C[m,i,j] = C[m,j,i] = t[m*6+k]
    return C
np.set_printoptions(precision=6,suppress=True,linewidth=160)
fits={}
for method,scale in [("absolute",np.ones(96)),("relative",v),("mixed",np.sqrt(v))]:
    t = np.linalg.lstsq(X/scale[:,None],v/scale,rcond=None)[0]
    C=unpack(t)
    pred=X@t
    print("\n",method,"covariance modes [DC, horizontal, vertical, diagonal]:\n",C)
    print("mode eigenvalues:",np.linalg.eigvalsh(C))
    print("relative residual rms, median absolute, maximum:",np.sqrt(np.mean(((pred-v)/v)**2)),np.median(abs((pred-v)/v)),np.max(abs((pred-v)/v)))
    print("absolute residual rms:",np.sqrt(np.mean((pred-v)**2)))
    fits[method]=C
print("\nmean estimates")
B=K.reshape(96,12)
M=K.sum(axis=2)
for method,scale in [("absolute",np.ones(96)),("variance",np.sqrt(v))]:
    mu=np.linalg.lstsq(M/scale[:,None],Z["bn1_mean"]/scale,rcond=None)[0]
    mu12=np.linalg.lstsq(B/scale[:,None],Z["bn1_mean"]/scale,rcond=None)[0]
    print(method,"stationary mean",mu,"rmse",np.sqrt(np.mean((M@mu-Z["bn1_mean"])**2)))
    print("unrestricted mean",mu12.reshape(3,4),"rmse",np.sqrt(np.mean((B@mu12-Z["bn1_mean"])**2)))
np.savez("/work/covariance_analysis.npz", H=H, **fits)
