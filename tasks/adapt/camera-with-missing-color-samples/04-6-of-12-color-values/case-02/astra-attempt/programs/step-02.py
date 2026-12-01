# WHY: Recover local mean/covariance estimates from algebraic relationships
# between supplied conv1 weights and BN1 statistics; inspect identifiability.
import numpy as np
from scipy.linalg import block_diag
S=np.load("/work/source_arrays.npz")
K=S["conv1_w"].reshape(96,12)
m=S["bn1_mean"]; v=S["bn1_var"]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
mu,_,_,sm=np.linalg.lstsq(K,m,rcond=None)
print("mean estimate [RGB,site]:\n",mu.reshape(3,4))
print("mean relative residual:",np.linalg.norm(K@mu-m)/np.linalg.norm(m))
print("mean design condition:",sm[0]/sm[-1])

def symmetric_basis(n):
    out=[]
    for i in range(n):
        for j in range(i,n):
            b=np.zeros((n,n))
            b[i,j]=b[j,i]=1.
            out.append(b)
    return np.asarray(out)
def solve_cov(basis,label):
    D=np.einsum("ni,kij,nj->nk",K,basis,K)
    a,_,_,s=np.linalg.lstsq(D,v,rcond=None)
    cov=np.einsum("k,kij->ij",a,basis)
    err=D@a-v
    print("\n",label, "condition",s[0]/s[-1],"relative residual",np.linalg.norm(err)/np.linalg.norm(v))
    print("eigenvalues:",np.linalg.eigvalsh(cov))
    print("diagonal:",np.diag(cov))
    print("residual max/rms:",abs(err).max(),np.sqrt(np.mean(err**2)))
    return cov,D,a

full,Dfull,afull=solve_cov(symmetric_basis(12),"full covariance")
# Orthonormal 2x2 spatial DC, horizontal, vertical and diagonal modes.
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
B3=symmetric_basis(3)
B24=np.asarray([np.kron(b,np.outer(h,h)) for h in H for b in B3])
cov24,D24,a24=solve_cov(B24,"spatially stationary, reflection-symmetric")
B18=np.asarray([np.kron(b,sp) for sp in [np.outer(H[0],H[0]),
             np.outer(H[1],H[1])+np.outer(H[2],H[2]),np.outer(H[3],H[3])] for b in B3])
cov18,D18,a18=solve_cov(B18,"rotation/reflection-symmetric")
print("\nStructured covariance colour blocks per spatial mode:")
for label,cov in [("24",cov24),("18",cov18)]:
    print(label)
    for h in H:
        L=np.kron(np.eye(3),h.reshape(1,4))
        M=L@cov@L.T
        print(M, "eig",np.linalg.eigvalsh(M))
# Mean constant across sites.
J=np.kron(np.eye(3),np.ones((4,1)))
muc=np.linalg.lstsq(K@J,m,rcond=None)[0]
print("\nstationary mean:",muc,"relative residual",np.linalg.norm(K@J@muc-m)/np.linalg.norm(m))
# Save only derived weight statistics, not activations or examples.
np.savez("/work/patch_statistics.npz",mu=mu,mu_stationary=J@muc,
         cov_full=full,cov24=cov24,cov18=cov18,H=H)
