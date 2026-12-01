# WHY: Solve weight-only moment equations using conv1 and stored BN1 statistics.
# These are parameter calculations, not network evaluations or fitting to examples.
import numpy as np
S = np.load("/work/source_arrays.npz")
A = S["conv1_w"].reshape(96,12)
m, v = S["bn1_mean"], S["bn1_var"]
mu = np.linalg.lstsq(A, m, rcond=None)[0]
B = A.reshape(96,3,4).sum(axis=2)
mu_color = np.linalg.lstsq(B, m, rcond=None)[0]
print("Full mean (RGB x sites):\n", mu.reshape(3,4))
print("Shared RGB mean:", mu_color)
print("Mean residual RMS, full/shared:",
      np.sqrt(np.mean((A@mu-m)**2)),
      np.sqrt(np.mean((B@mu_color-m)**2)))

pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
coef = np.linalg.lstsq(D,v,rcond=None)[0]
Sigma = np.zeros((12,12))
for t,(i,j) in zip(coef,pairs):
    Sigma[i,j] = Sigma[j,i] = t
print("Full covariance eigenvalues:",np.linalg.eigvalsh(Sigma))
print("Full moment residual RMS:",np.sqrt(np.mean((D@coef-v)**2)))
print("Full covariance:\n",np.round(Sigma,4))

H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
U = np.kron(np.eye(3),H)
Ah = A@U.T
bases, names = [], []
for mode in range(4):
    for c in range(3):
        for d in range(c,3):
            E = np.zeros((12,12))
            E[4*c+mode,4*d+mode] = 1
            E[4*d+mode,4*c+mode] = 1
            bases.append(U.T@E@U)
            names.append((mode,c,d))
F = np.stack([np.einsum("oi,ij,oj->o",A,E,A) for E in bases],axis=1)
q = np.linalg.lstsq(F,v,rcond=None)[0]
Sigma_sym = np.einsum("k,kij->ij",q,np.asarray(bases))
res=F@q-v
print("Reflection-symmetric moment residual RMS:",np.sqrt(np.mean(res**2)))
print("Relative residual quantiles:",np.quantile(np.abs(res)/(v+0.01),[.5,.9,1]))
for k in range(4):
    Ck = (U@Sigma_sym@U.T)[k::4,k::4]
    print("Spatial mode", k, "covariance:\n",Ck)
    print("eigenvalues:",np.linalg.eigvalsh(Ck))
np.savez("/work/moment_analysis.npz",mu=mu,mu_color=mu_color,
         Sigma_full=Sigma,Sigma_sym=Sigma_sym,H=H,U=U,
         bases=np.asarray(bases),design=F,coef=q)
