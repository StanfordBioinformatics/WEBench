# WHY: Recover patch-moment summaries algebraically from supplied weight arrays.
# This uses only conv1 weights and stored BN statistics; no images or network evaluations.
import numpy as np
from scipy.linalg import hadamard
S = np.load('/work/source_arrays.npz')
C = S['conv1_w'].reshape(96,12)
m, v = S['bn1_mean'], S['bn1_var']
np.set_printoptions(precision=6, suppress=True, linewidth=160)
mu_full, *_ = np.linalg.lstsq(C, m, rcond=None)
B = np.kron(np.eye(3), np.ones((4,1)))
mu_color, *_ = np.linalg.lstsq(C@B, m, rcond=None)
print("mean per color", mu_color, "full patch means", mu_full.reshape(3,4))
print("mean residual RMS full / color", np.sqrt(np.mean((C@mu_full-m)**2)),
      np.sqrt(np.mean((C@B@mu_color-m)**2)))
pairs = [(i,j) for i in range(12) for j in range(i,12)]
A = np.stack([C[:,i]*C[:,j]*(1 if i==j else 2) for i,j in pairs], axis=1)
coef, *_ = np.linalg.lstsq(A,v,rcond=None)
Q = np.zeros((12,12))
for (i,j), val in zip(pairs,coef):
    Q[i,j]=Q[j,i]=val
print("full covariance eigenvalues", np.linalg.eigvalsh(Q))
print("full covariance diagonal", np.diag(Q).reshape(3,4))
print("full covariance LS residual RMS", np.sqrt(np.mean((A@coef-v)**2)), "design condition", np.linalg.cond(A))
H = hadamard(4).astype(float)/2
T = np.kron(np.eye(3),H)
Ct = C@T.T
cpairs = [(i,j) for i in range(3) for j in range(i,3)]
bases=[]
for mode in range(4):
    for i,j in cpairs:
        M=np.zeros((12,12))
        M[4*i+mode,4*j+mode]=1
        M[4*j+mode,4*i+mode]=1
        bases.append(T.T@M@T)
bases=np.stack(bases)
D=np.einsum('oi,kij,oj->ok',C,bases,C)
for power in [0,0.5,1]:
    weights = (v+0.01)**(-power)
    q, *_ = np.linalg.lstsq(D*weights[:,None],v*weights,rcond=None)
    Qs=np.einsum('k,kij->ij',q,bases)
    Qt=T@Qs@T.T
    print("\nstructured fit weighting power", power,
          "absolute RMS",np.sqrt(np.mean((D@q-v)**2)),
          "relative RMS",np.sqrt(np.mean(((D@q-v)/(v+0.01))**2)))
    for mode in range(4):
        M=Qt[np.ix_([mode,mode+4,mode+8],[mode,mode+4,mode+8])]
        print("mode",mode, "color covariance\n",M,"eigenvalues",np.linalg.eigvalsh(M))
np.savez('/work/moment_algebra.npz', bases=bases, design=D, mean=B@mu_color,
         full_cov=Q, transform=T)
