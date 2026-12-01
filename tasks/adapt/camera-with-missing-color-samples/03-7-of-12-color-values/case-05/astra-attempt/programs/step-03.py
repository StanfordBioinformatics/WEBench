# WHY: Solve weight-only moment equations to estimate a 2x2 RGB covariance.
# No images are generated and no network is evaluated.
import numpy as np
D = np.load("/work/source_arrays.npz")
w = D["conv1_w"].reshape(96,12)
v = D["bn1_var"]
m = D["bn1_mean"]
np.set_printoptions(precision=6, suppress=True, linewidth=150)

mu_full = np.linalg.lstsq(w, m, rcond=None)[0]
s = D["conv1_w"].sum(axis=(2,3))
mu_rgb = np.linalg.lstsq(s, m, rcond=None)[0]
print("Mean, unrestricted [colour,site]:\n", mu_full.reshape(3,4))
print("Stationary RGB mean:", mu_rgb, "unstandardised:", .5+.25*mu_rgb)
print("Mean RMS residual: full / stationary",
      np.sqrt(np.mean((w@mu_full-m)**2)),
      np.sqrt(np.mean((s@mu_rgb-m)**2)))

pairs = [(i,j) for i in range(12) for j in range(i,12)]
B = []
for i,j in pairs:
    M = np.zeros((12,12))
    M[i,j] = M[j,i] = 1.
    B.append(M)
B = np.asarray(B)
A = np.einsum("oi,kij,oj->ok", w, B, w)
coef = np.linalg.lstsq(A,v,rcond=None)[0]
C_full = np.einsum("k,kij->ij",coef,B)
print("Full covariance residual RMS:",np.sqrt(np.mean((A@coef-v)**2)))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(C_full))
print("Full covariance design condition:",np.linalg.cond(A))

# Reflection-symmetric stationary covariance: independent 2x2 spatial Walsh modes,
# each with a full symmetric 3x3 colour covariance.
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
Bs=[]
for mode in range(4):
    for c in range(3):
        for d in range(c,3):
            T=np.zeros((3,3)); T[c,d]=T[d,c]=1
            Bs.append(np.kron(T,np.outer(H[mode],H[mode])))
Bs=np.asarray(Bs)
As=np.einsum("oi,kij,oj->ok",w,Bs,w)
cs=np.linalg.lstsq(As,v,rcond=None)[0]
C_sym=np.einsum("k,kij->ij",cs,Bs)
print("Symmetric covariance residual RMS:",np.sqrt(np.mean((As@cs-v)**2)))
print("Symmetric design condition:",np.linalg.cond(As))
print("Symmetric covariance eigenvalues:",np.linalg.eigvalsh(C_sym))
for mode in range(4):
    T=np.kron(np.eye(3),H[mode][None,:])
    cm=T@C_sym@T.T
    print("Mode",mode,"covariance:\n",cm,"\neigenvalues:",np.linalg.eigvalsh(cm))
print("BN variances RMS:",np.sqrt(np.mean(v*v)))
np.savez("/work/moment_analysis.npz", mu_full=mu_full, mu_rgb=mu_rgb,
         C_full=C_full, C_sym=C_sym, H=H, Bs=Bs, As=As, cs=cs)
