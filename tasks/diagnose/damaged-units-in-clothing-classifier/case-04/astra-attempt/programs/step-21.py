# WHY: Test static path-weight descriptors derived solely from W2, b2, and W3.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit,ndtr
from itertools import combinations
z=np.load("/work/source_weights.npz");A=z["W1"];B=z["W2"];C=z["W3"]-z["W3"].mean(axis=0,keepdims=True)
bads=list(combinations(range(12),3)); goods=np.array([[j for j in range(12) if j not in b] for b in bads])
ii,jj=np.triu_indices(9,1);left=goods[:,ii];right=goods[:,jj]
known=bads.index((0,5,6))
Gs={}
for sy,sx in [(0,0),(1,1),(0,2),(2,2)]:
    X=gaussian_filter(A.reshape(12,28,28),(0,sy,sx)).reshape(12,-1)
    X-=X.mean(axis=1,keepdims=True)
    G=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
    g=G[left,right];g-=g.mean(axis=1,keepdims=True);g/=np.linalg.norm(g,axis=1,keepdims=True)
    Gs[(sy,sx)]=g
imb=B.sum(axis=1)/np.linalg.norm(B,axis=1)
bb=z["b2"]/np.linalg.norm(B,axis=1)
records=[];kernels={}
for beta in [-2,-1,0,.25,.5,1,2,4,8]:
 for bias_scale in [0,1,3]:
  for shift in [-1,0,1]:
   w=ndtr(beta*imb+bias_scale*bb+shift)
   for alpha in [1,2,4]:
    F=(C@(w[:,None]*(np.maximum(B,0)+alpha*np.minimum(B,0)))).T
    K=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
    h=K[left,right];h-=h.mean(axis=1,keepdims=True);h/=np.linalg.norm(h,axis=1,keepdims=True)
    for spatial,g in Gs.items():
     corr=(g*h).sum(axis=1);t=int(corr.argmax())
     records.append((float(corr[t]),bads[t],beta,bias_scale,shift,alpha,spatial,float(corr[known])))
records.sort(reverse=True)
print("Best static path descriptors:")
for r in records[:30]:print(r)
print("Best conditional on 0,5,6:")
for r in sorted(records,key=lambda r:r[-1],reverse=True)[:20]:print(r)
import pickle
with open("/work/static_path_search.pkl","wb") as f:pickle.dump(records,f)
