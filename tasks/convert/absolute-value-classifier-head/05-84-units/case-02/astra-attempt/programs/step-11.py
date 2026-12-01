# WHY: Rank possible merges using only second-moment-weighted tensors of weights.
import numpy as np
D=np.load('/work/source_arrays.npz'); Q=np.load('/work/input_stats.npz')
B=np.load('/work/algebraic_base.npz')
V,d,C,ids=B['V'],B['d'],B['C'],list(B['ids'])
mu,cov=Q['mu'],Q['cov']
w,E=np.linalg.eigh(cov); R=(E*np.sqrt(w))@E.T
K=np.c_[V@R,V@mu+d]
nk=np.linalg.norm(K,axis=1)
results=[]
for i in range(len(V)):
    for j in range(i+1,len(V)):
        cosine=K[i]@K[j]/nk[i]/nk[j]
        if abs(cosine)<.65: continue
        sign=np.sign(cosine)
        M=np.outer(C[:,i],K[i])+np.outer(C[:,j],sign*K[j])
        sv=np.linalg.svd(M,compute_uv=False)
        residual=np.linalg.norm(sv[1:])
        bound=min(np.linalg.norm(C[:,i])*nk[i],np.linalg.norm(C[:,j])*nk[j])*np.sqrt(2-2*abs(cosine))
        results.append((residual,bound,ids[i],ids[j],cosine))
print('tensor residual, Lipschitz merge bound, pair, input cosine')
for row in sorted(results)[:40]:
    print(row)
