# WHY: Analyze weight-only moment equations and their conditioning.
# No images, network outputs, or activations are computed.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=6, suppress=True, linewidth=160)
C = np.asarray(W["conv1_w"]).reshape(96,12)
v = np.asarray(W["bn1_var"])
m = np.asarray(W["bn1_mean"])
mu, *_ = np.linalg.lstsq(C,m,rcond=None)
print("First-layer matrix singular values:", np.linalg.svd(C,compute_uv=False))
print("Recovered mean [RGB,site]:\n",mu.reshape(3,4))
print("Mean-equation relative residual:",np.linalg.norm(C@mu-m)/np.linalg.norm(m))
pairs=[(i,j) for i in range(12) for j in range(i,12)]
A=np.array([C[:,i]*C[:,j]*(1 if i==j else 2) for i,j in pairs]).T
s=np.linalg.svd(A,compute_uv=False)
coef,*_=np.linalg.lstsq(A,v,rcond=None)
S=np.zeros((12,12))
for (i,j),z in zip(pairs,coef):
    S[i,j]=S[j,i]=z
print("Moment equation condition:",s[0]/s[-1])
print("Covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Variance-equation relative residual:",np.linalg.norm(A@coef-v)/np.linalg.norm(v))
print("Recovered covariance:\n",S)
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
T=np.kron(np.eye(3),H)
SH=T@S@T.T
print("Covariance diagonal in spatial Haar basis [RGB x DC,H,V,HV]:\n",np.diag(SH).reshape(3,4))
print("BN variance percentiles:",np.percentile(v,[0,10,25,50,75,90,100]))
np.savez("/work/moment_analysis.npz",C=C,mean=mu,cov=S,H=H)
