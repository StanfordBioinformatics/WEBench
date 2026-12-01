# WHY: Identify box-stable units and near-proportional weight rows using weights and data summaries only.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load('/work/source_arrays.npz')
W0,b,A=z['src_W'],z['src_b'],z['src_A']
lo,hi=z['box_lo'],z['box_hi']
T=np.c_[W0,b]; r=np.linalg.norm(T,axis=1); U=T/r[:,None]; B=A*r
lower=np.maximum(W0,0)@lo+np.minimum(W0,0)@hi+b
upper=np.maximum(W0,0)@hi+np.minimum(W0,0)@lo+b
print('Always positive:',np.where(lower>=0)[0])
print('Always negative:',np.where(upper<=0)[0])
print('Bound ranges:',lower.min(),lower.max(),upper.min(),upper.max())
S=U@U.T
for th in [.9999,.999,.995,.99,.98,.95]:
    n,lab=connected_components(np.abs(S)>th,directed=False)
    print('threshold',th,'components',n,'sizes',sorted(np.bincount(lab),reverse=True)[:30])
print('Pairs with |cos|>.97:')
for i in range(128):
    for j in range(i):
        if abs(S[i,j])>.97:
            ac=np.dot(B[:,i],B[:,j])/(np.linalg.norm(B[:,i])*np.linalg.norm(B[:,j]))
            print(i,j,'cos',round(S[i,j],8),'outcos',round(ac,7),
                  'row norms',round(r[i],4),round(r[j],4),
                  'out norms',round(np.linalg.norm(B[:,i]),4),round(np.linalg.norm(B[:,j]),4))
X=z['calibration']
mu=X.mean(axis=0); cov=np.cov(X,rowvar=False,bias=True)
moment1=W0@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',W0,cov,W0))
print('Unit summary: id, lower, upper, preactivation mean/sd, bias, scaled output norm')
for i in range(128):
    print(i,*[round(v,5) for v in [lower[i],upper[i],moment1[i]/max(sd[i],1e-15),b[i],np.linalg.norm(B[:,i])]])
np.savez('/work/analysis_arrays.npz',T=T,r=r,U=U,B=B,lower=lower,upper=upper,mu=mu,cov=cov)
