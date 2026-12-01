# WHY: Recover patch moments from weight tensors and stored BN statistics only.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=160)
A = W["conv1_w"].reshape(96,12)
v = W["bn1_var"]
m = W["bn1_mean"]

# Unrestricted covariance, as a diagnostic of identifiability and statistical noise.
ii, jj = np.triu_indices(12)
D = A[:,ii]*A[:,jj]*(1+(ii!=jj))
s = np.linalg.lstsq(D, v, rcond=None)[0]
S = np.zeros((12,12)); S[ii,jj]=s; S[jj,ii]=s
print("Unrestricted covariance eigenvalues:", np.linalg.eigvalsh(S))
print("Unrestricted variance residual RMS:", np.sqrt(np.mean((D@s-v)**2)))
mu = np.linalg.lstsq(A, m, rcond=None)[0]
print("Unrestricted means [RGB, four sites]:\n",mu.reshape(3,4))
print("Mean residual RMS:",np.sqrt(np.mean((A@mu-m)**2)))

# Spatially stationary, reflection-symmetric patch covariance:
# four orthonormal spatial modes, with one 3x3 colour covariance per mode.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
F = np.einsum("ncs,qs->nqc", A.reshape(96,3,4), H)
ci,cj = np.triu_indices(3)
Ds = np.concatenate([F[:,q,ci]*F[:,q,cj]*(1+(ci!=cj)) for q in range(4)],axis=1)
sv = np.linalg.lstsq(Ds,v,rcond=None)[0].reshape(4,6)
modes=np.zeros((4,3,3))
modes[:,ci,cj]=sv; modes[:,cj,ci]=sv
print("Structured RMS residual:",np.sqrt(np.mean((Ds@sv.ravel()-v)**2)))
print("Structured relative RMS:", np.sqrt(np.mean(((Ds@sv.ravel()-v)/np.maximum(v,0.02))**2)))
for q in range(4):
    print("Mode", q, "covariance:\n",modes[q],"\neigenvalues:",np.linalg.eigvalsh(modes[q]))
B = A.reshape(96,3,4).sum(axis=2)
mu_c=np.linalg.lstsq(B,m,rcond=None)[0]
print("Stationary RGB means in standardized space:",mu_c)
print("Stationary mean residual RMS:", np.sqrt(np.mean((B@mu_c-m)**2)))
print("Variance design singular values:",np.linalg.svd(Ds,compute_uv=False))
np.savez("/work/moment_diagnostics.npz",A=A,D=Ds,modes=modes,H=H,mu=mu_c,S_unrestricted=S)
