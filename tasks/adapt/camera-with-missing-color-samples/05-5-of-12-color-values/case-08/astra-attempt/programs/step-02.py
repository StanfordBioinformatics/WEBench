# WHY: Recover patch moments from supplied weights and BN statistics only.
# These calculations do not use images, outputs, or network activations.
import numpy as np
D = np.load("/work/source_arrays.npz")
A = D["conv1_w"].reshape(96,12)
v = D["bn1_var"]
mu_full, *_ = np.linalg.lstsq(A, D["bn1_mean"], rcond=None)
Adc = A.reshape(96,3,4).sum(axis=2)
mu_color, *_ = np.linalg.lstsq(Adc, D["bn1_mean"], rcond=None)
print("Unrestricted patch mean:\n", mu_full.reshape(3,4))
print("Spatially constant color mean:", mu_color)
print("Mean residual RMS, full/constant:",
      np.sqrt(np.mean((A@mu_full-D["bn1_mean"])**2)),
      np.sqrt(np.mean((Adc@mu_color-D["bn1_mean"])**2)))

ij = [(i,j) for i in range(12) for j in range(i,12)]
K = np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in ij],axis=1)
s = np.linalg.svd(K,compute_uv=False)
coef, *_ = np.linalg.lstsq(K,v,rcond=None)
Cov = np.zeros((12,12))
for c,(i,j) in zip(coef,ij):
    Cov[i,j] = Cov[j,i] = c
print("Full moment system condition:", s[0]/s[-1])
print("Full covariance eigenvalues:",np.linalg.eigvalsh(Cov))
print("Full relative RMS residual:",np.sqrt(np.mean(((np.einsum("oi,ij,oj->o",A,Cov,A)-v)/v)**2)))

U = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float).T/2
B = np.einsum("ocs,sm->ocm",A.reshape(96,3,4),U)
pairs=[(c,d) for c in range(3) for d in range(c,3)]
Khaar = np.stack([B[:,c,m]*B[:,d,m]*(1 if c==d else 2)
                 for m in range(4) for c,d in pairs],axis=1)
all_cov=[]
for exponent in [0.0,0.5,1.0]:
    scale=v**(-exponent)
    coef,*_=np.linalg.lstsq(Khaar*scale[:,None],v*scale,rcond=None)
    Cs=np.zeros((4,3,3))
    for val,(m,c,d) in zip(coef,[(m,c,d) for m in range(4) for c,d in pairs]):
        Cs[m,c,d]=Cs[m,d,c]=val
    pred=Khaar@coef
    print("\nHaar model, weighting exponent",exponent)
    print("Relative residual RMS:", np.sqrt(np.mean(((pred-v)/v)**2)))
    print("Covariance blocks:\n",Cs)
    print("Block eigenvalues:\n",np.linalg.eigvalsh(Cs))
    all_cov.append(Cs)
np.savez("/work/moment_analysis.npz", U=U, B=B, Khaar=Khaar,
         mu_color=mu_color, mu_full=mu_full, cov_full=Cov,
         cov_haar=np.stack(all_cov))
