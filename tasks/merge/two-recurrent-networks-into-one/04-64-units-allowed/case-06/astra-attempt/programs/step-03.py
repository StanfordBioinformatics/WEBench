# WHY: Derive linearized filter matrices and weight-only Gramians to assess compressibility; no input sequence is evaluated.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
w=np.load("/work/sources.npz")
parts=[]
for p in ("A","B"):
    s=np.load("/work/structure_"+p+".npz")
    l,k,r,z,d,M=[s[n] for n in ("const","core","r","z","d","M")]
    wi,wh,V=[w[p+"_"+n] for n in ("W_ih","W_hh","V")]
    B=(1-z[l])[:,None]*wi[128+l]
    b=(1-z[l])*d[l]
    C=np.vstack([wh[g*64+k][:,l] for g in range(3)]+[V[:,l]])
    print(p, "M eig",np.round(np.linalg.eigvals(M),6))
    print(p,"B singular",np.linalg.svd(B,compute_uv=False),"b norm",np.linalg.norm(b))
    parts.append((M,np.column_stack([B,b]),C))
M=block_diag(*[v[0] for v in parts])
B=np.vstack([v[1] for v in parts])
C=block_diag(*[v[2] for v in parts])
P=solve_discrete_lyapunov(M,B@B.T)
Q=solve_discrete_lyapunov(M.T,C.T@C)
ep,up=np.linalg.eigh((P+P.T)/2)
eq,uq=np.linalg.eigh((Q+Q.T)/2)
Rp=up*np.sqrt(np.maximum(ep,0))
Rq=uq*np.sqrt(np.maximum(eq,0))
U,hsv,Vh=np.linalg.svd(Rq.T@Rp,full_matrices=False)
print("joint controllability eigenvalues",ep[::-1])
print("joint Hankel singular values",hsv)
for n in (25,30,32,33,34,35,36,40,50):
    print("rank",n,"hsv tail sum",np.sum(hsv[n:]))
print("Gramian residual",np.linalg.norm(M@P@M.T+B@B.T-P)/np.linalg.norm(P))
np.savez("/work/joint_linear.npz",M=M,B=B,C=C,P=P,Q=Q,Rp=Rp,Rq=Rq,U=U,hsv=hsv,Vh=Vh)
