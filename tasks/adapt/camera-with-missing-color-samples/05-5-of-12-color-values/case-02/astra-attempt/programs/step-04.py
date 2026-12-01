# WHY: Solve a PSD-constrained covariance problem using only supplied weight tensors,
# then quantify the linear camera reconstruction's covariance error.
import numpy as np
from scipy.linalg import block_diag
S = np.load("/work/source_weights.npz")
K = S["conv1_w"].reshape(96,12)
v = S["bn1_var"]
H = np.load("/work/moments_relative.npz")["H"]
Q = np.einsum("ocp,fp->ofc", K.reshape(96,3,4), H)
pairs = [(a,b) for a in range(3) for b in range(a,3)]

# Orthonormal coordinates for the four symmetric 3x3 covariance blocks.
D = np.stack([Q[:,f,a]*Q[:,f,b]*(1 if a==b else np.sqrt(2))
              for f in range(4) for a,b in pairs],axis=1)
def unpack(t):
    B = np.zeros((4,3,3))
    for f in range(4):
        for j,(a,b) in enumerate(pairs):
            B[f,a,b] = B[f,b,a] = t[6*f+j]/(1 if a==b else np.sqrt(2))
    return B
def pack(B):
    return np.array([B[f,a,b]*(1 if a==b else np.sqrt(2))
                     for f in range(4) for a,b in pairs])
def project(t):
    B = unpack(t)
    e,U = np.linalg.eigh(B)
    return pack((U*np.maximum(e,1e-6)[:,None,:])@U.transpose(0,2,1))
wt = 1/np.maximum(v,.01)
Dw = D*wt[:,None]
vw = v*wt
G = Dw.T@Dw
b = Dw.T@vw
L = np.linalg.eigvalsh(G)[-1]
x = project(np.linalg.lstsq(Dw,vw,rcond=None)[0])
y = x.copy()
alpha = 1.
for it in range(50000):
    xn = project(y-(G@y-b)/L)
    an = (1+np.sqrt(1+4*alpha**2))/2
    y = xn + (alpha-1)/an*(xn-x)
    step = np.linalg.norm(xn-x)
    x,alpha = xn,an
    if it>1000 and step<1e-12:
        break
B = unpack(x)
print("PSD covariance iterations:", it+1)
print("Relative BN variance equation RMS:",
      np.sqrt(np.mean(((D@x-v)/v)**2)))
print("Spatial covariance eigenvalues:\n",np.linalg.eigvalsh(B))

# Map frequency-major RGB components into color-major spatial coordinates.
T = np.zeros((12,12))
for f in range(4):
    for c in range(3):
        T[3*f+c,4*c:4*c+4] = H[f]
C = T.T@block_diag(*B)@T
mu_rgb = np.load("/work/moments_relative.npz")["mu"]
mu = np.repeat(mu_rgb,4)

R=S["cam_resp"]
M=np.zeros((12,12))
for a in range(2):
    for bb in range(2):
        for k in range(3):
            for c in range(3):
                M[k*4+a*2+bb,c*4+a*2+bb]=R[a,bb,k,c]
active = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
O=M[active]
A5 = np.linalg.solve(O@C@O.T, O@C).T
A=np.zeros((12,12))
A[:,active]=A5
Ce = C-A@M@C
Ce=(Ce+Ce.T)/2
vo = np.einsum("oi,ij,oj->o",K,C,K)
ve = np.einsum("oi,ij,oj->o",K,Ce,K)
print("Camera observation covariance condition:",np.linalg.cond(O@C@O.T))
print("Relative unrecoverable conv1 variance quantiles:",
      np.quantile(ve/vo,[0,.1,.25,.5,.75,.9,1]))
print("Aggregate unrecoverable conv1 variance:",ve.sum()/vo.sum())
print("BN-standardized mean residual variance:",np.mean(ve/(v+1e-5)))
print("Reconstruction weight range:",A.min(),A.max())

# Diagnostic only: unrestricted covariance recovery from the same weight equations.
pf=[(a,b) for a in range(12) for b in range(a,12)]
Df=np.stack([K[:,a]*K[:,b]*(1 if a==b else 2) for a,b in pf],axis=1)
tf=np.linalg.lstsq(Df*wt[:,None],v*wt,rcond=None)[0]
Cf=np.zeros((12,12))
for t,(a,b) in zip(tf,pf):
    Cf[a,b]=Cf[b,a]=t
print("Unrestricted covariance eigenvalues:",np.linalg.eigvalsh(Cf))
print("Unrestricted relative equation RMS:",
      np.sqrt(np.mean(((Df@tf-v)/v)**2)))
print("Unrestricted weighted equation condition:",np.linalg.cond(Df*wt[:,None]))
np.savez("/work/reconstruction.npz", covariance=C, mean=mu, camera=M,
         reconstruction=A, error_covariance=Ce, blocks=B)
