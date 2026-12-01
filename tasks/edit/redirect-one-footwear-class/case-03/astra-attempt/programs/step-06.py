# WHY: Quantify candidate detector geometry and carrier properties before defining weight-only edits.
import numpy as np
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
S=np.array([14,102,22,13,9,66,59])
K=np.array([122,97,38,16,43])
w=C[5]-C[7]
G=np.c_[B,d['b2']]
print("S weights",list(zip(S,np.round(w[S],3))),"sum",w[S].sum())
print("normalized W2 correlations, S then K")
J=np.r_[S,K]
N=B[J]/np.linalg.norm(B[J],axis=1)[:,None]
print(J)
print(np.round(N@N.T,2))
s=np.average(G[S],axis=0,weights=w[S])
k=np.average(G[K],axis=0,weights=w[K])
print("aggregate cos",np.dot(s[:-1],k[:-1])/np.linalg.norm(s[:-1])/np.linalg.norm(k[:-1]))
print("S positive weights total",np.maximum(s[:-1],0).sum(),"negative total",-np.minimum(s[:-1],0).sum())
for j in [88,121,5,94,58]:
    print('carrier',j,'d7-5',C[7,j]-C[5,j],'W2norm',np.linalg.norm(B[j]),
          'max full output',C[:,j].argmax(),'output norm',np.linalg.norm(C[:,j]))
# Spatial profile for each aggregate, presented only as a weight composition.
for name,g in [('S',s),('K',k),('S_minus_half_K',s-.5*k)]:
    q=(g[:-1]@A).reshape(7,4,7,4).mean((1,3))
    print(name,np.round(100*q).astype(int),sep='\n')
np.savez('/work/design_basis.npz',S=S,K=K,contrast=w,G=G,s=s,k=k)
