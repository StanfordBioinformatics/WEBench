# WHY: Analyze candidate affine matrices and Lipschitz bounds using weights and permitted input moments only.
import numpy as np
z=np.load('/work/source_arrays.npz'); p=np.load('/work/moments.npz')
M,b,A=[z[k] for k in ['src_W','src_b','src_A']]
mu,cov=p['mean'],p['cov']
T=np.column_stack([M,b]); norms=np.linalg.norm(T,axis=1)
U=T/norms[:,None]; B=A*norms
G=U@U.T
positive=[17,18,19,22,33,48,57,69,97,106,112,117]
negsets=[[13,116,10,44],[13,116,10,44,90,126],[13,116,10,44,90,126,20,26]]
keeps=[[],[18,97],[18,97,33,117]]
lam,Q=np.linalg.eigh(cov)
root=(Q*np.sqrt(np.maximum(lam,0)))@Q.T
for off,keep in zip(negsets,keeps):
    on=[i for i in positive if i not in keep]
    L=.5*(A@M)+.5*A[:,on]@M[on]-.5*A[:,off]@M[off]
    print("off",off,"keep",keep)
    print("affine singular values",np.linalg.svd(L,compute_uv=False))
    print("covariance-weighted affine singular values",np.linalg.svd(L@root,compute_uv=False))
S=np.empty((129,129))
S[:128,:128]=cov+np.outer(mu,mu); S[:128,128]=mu; S[128,:128]=mu; S[128,128]=1
print("Pair bounds (Euclidean 12-logit norm, then divided by sqrt(12)):")
total=0
for i in range(128):
    for j in range(i+1,128):
        if G[i,j]>.998 and B[:,i]@B[:,j]<0:
            du=U[i]-U[j]
            bd=.5*(np.linalg.norm(B[:,i]+B[:,j])*np.sqrt(U[j]@S@U[j])
                   +np.linalg.norm(B[:,i])*np.sqrt(du@S@du))
            total+=bd
            print(i,j,bd,bd/np.sqrt(12))
print("Sum of cancellation bounds /sqrt(12):",total/np.sqrt(12))
