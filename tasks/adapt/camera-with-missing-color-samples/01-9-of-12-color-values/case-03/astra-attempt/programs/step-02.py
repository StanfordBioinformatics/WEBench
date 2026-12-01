# WHY: Use only supplied weight tensors to infer local RGB-patch moment structure for an analytic camera inverse.
import numpy as np

D = np.load("/work/source_arrays.npz")
V = D["conv1_w"].reshape(96,12)
m = D["bn1_mean"]
v = D["bn1_var"]
mu = np.linalg.lstsq(V, m, rcond=None)[0]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
A = np.stack([V[:,i]*V[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
s = np.linalg.lstsq(A,v,rcond=None)[0]
S = np.zeros((12,12))
for value,(i,j) in zip(s,pairs):
    S[i,j] = S[j,i] = value

np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("Mean implied by weight arrays (RGB x 4 sites):\n",mu.reshape(3,4))
print("Mean equation relative residual:",np.linalg.norm(V@mu-m)/np.linalg.norm(m))
print("Variance equation condition:",np.linalg.cond(A))
print("Variance equation relative residual:",np.linalg.norm(A@s-v)/np.linalg.norm(v))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Covariance:\n",S)

# Spatial Walsh modes diagonalise a stationary, reflection-symmetric 2x2 covariance.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
P = np.kron(np.eye(3),H)
Sm = P@S@P.T
print("Covariances for DC, horizontal, vertical, diagonal modes:")
for q in range(4):
    ix = np.arange(3)*4+q
    B = Sm[np.ix_(ix,ix)]
    print(q, "\n",B, "\neigenvalues",np.linalg.eigvalsh(B))

# Solve the same tensor equations with reflection-stationary covariance structure (24 parameters).
bases = []
labels = []
for q in range(4):
    for c in range(3):
        for d in range(c,3):
            B = np.zeros((12,12))
            B[4*c+q,4*d+q] = B[4*d+q,4*c+q] = 1
            bases.append(P.T@B@P)
            labels.append((q,c,d))
A24 = np.stack([np.einsum("oi,ij,oj->o",V,B,V) for B in bases],axis=1)
s24 = np.linalg.lstsq(A24,v,rcond=None)[0]
S24 = sum(x*B for x,B in zip(s24,bases))
S24m = P@S24@P.T
print("Structured equation condition:",np.linalg.cond(A24))
print("Structured variance relative residual:",np.linalg.norm(A24@s24-v)/np.linalg.norm(v))
print("Structured covariance eigenvalues:",np.linalg.eigvalsh(S24))
for q in range(4):
    ix = np.arange(3)*4+q
    B = S24m[np.ix_(ix,ix)]
    print("structured mode",q,"\n",B,"\neigenvalues",np.linalg.eigvalsh(B))

np.savez("/work/moment_analysis.npz", mu=mu, covariance_full=S,
         covariance_structured=S24, V=V, P=P)
