# WHY: Solve the known diagonal covariance blocks from v1 and prepare a normalized basis for the remaining cross-block correlations.
import numpy as np
w=W["W1"]; v=W["v1"]; d=w.shape[1]
groups=[[0,4,7],[2,8,10],[5,6,11],[1],[3],[9]]
S0=np.zeros((d,d)); L=np.zeros_like(S0)
for gr in groups:
    sel=np.any(w[:,gr]!=0,axis=1)
    wg=w[sel][:,gr]/np.sqrt(v[sel])[:,None]
    mat=(wg[:,:,None]*wg[:,None,:]).reshape(len(wg),-1)
    s=np.linalg.lstsq(mat,np.ones(len(wg)),rcond=1e-12)[0].reshape(len(gr),len(gr))
    s=(s+s.T)/2
    S0[np.ix_(gr,gr)]=s
    L[np.ix_(gr,gr)]=np.linalg.cholesky(s)
    print(gr,len(wg),"eig",np.linalg.eigvalsh(s),"max relative v1 discrepancy",abs(np.diag(wg@s@wg.T)-1).max())
N=(w@L)*(np.sign(W["g1"])/np.sqrt(v))[:,None]
pairs=np.array([(i,j) for k,gr in enumerate(groups) for g2 in groups[k+1:] for i in gr for j in g2])
np.savez("/work/basis.npz",N=N,pairs=pairs,L=L)
w2=W["W2"]
print("nonzero entries per row of W2",np.count_nonzero(w2,axis=1))
print("W2 singular",np.linalg.svd(w2,compute_uv=False))
