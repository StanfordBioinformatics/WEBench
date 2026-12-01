# WHY: Inspect paired input/output weights for cancellation and bound approximation costs from weights and moments.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; H=np.c_[S,b]
mu=M["mu"]; cov=M["cov"]
n=np.linalg.norm(H,axis=1); U=H/n[:,None]
nc,lab=connected_components(np.abs(U@U.T)>.999,directed=False)
print("pair: input cosine, output cosine, abs-coefficient norm, individual sum, residual bound")
for k in range(nc):
    g=np.flatnonzero(lab==k)
    if len(g)==1: continue
    i,j=g
    orient=np.sign(U[i]@U[j])
    R=(U[i]+orient*U[j])/2
    coeff=A[:,g]*n[g][None,:]/2
    residual=H[g]-np.array([n[i],orient*n[j]])[:,None]*R
    rmean=residual[:,:128]@mu+residual[:,128]
    rvar=np.einsum("ij,jk,ik->i",residual[:,:128],cov,residual[:,:128])
    rmsbound=np.sum(np.linalg.norm(A[:,g],axis=0)*np.sqrt(rmean**2+rvar))/2/np.sqrt(12)
    ca=coeff.sum(axis=1)
    print(g.tolist(),round(float(U[i]@U[j]),8),
          round(float(A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j])),8),
          round(float(np.linalg.norm(ca)),6),round(float(np.linalg.norm(coeff,axis=0).sum()),6),
          round(float(rmsbound),7))
print("positive-group biases and weight sign stats")
for i in [6,43,51,68,73,74,84,96,111,116,117,120,1,9,40,88]:
    print(i,"b",b[i],"positive weight fraction",np.mean(S[i]>=0),
          "sumW",S[i].sum(),"largest",np.max(np.abs(S[i])))
print("A singular values", np.linalg.svd(A,compute_uv=False))
