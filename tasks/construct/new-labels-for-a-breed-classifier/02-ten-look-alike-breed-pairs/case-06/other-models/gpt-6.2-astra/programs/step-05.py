# WHY: Measure channel couplings in the folded conv6 filters and in fc1/fc2 weight products.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
V=W['conv6_w'][:,:,:,0]; M=W['fc1_w']; A=W['fc2_w']; ac=A-A.mean(0); q=W['attn_q']
def unit(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-20)
X=np.array([np.linalg.norm(V.reshape(128,-1),axis=1),V.sum(axis=(1,2)),W['conv6_b'],np.linalg.norm(M,axis=0),M.sum(0),q])
print("conv6 row norm, sum, bias; fc1 col norm,sum; q : corr\n",np.corrcoef(X))
p=np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
for name,Q in [('fc1',np.eye(128)),('conv6',unit(V.reshape(128,-1))),('conv6 sum over space',unit(V.sum(2))),('fc1 itself',unit(M.T))]:
    F=M@Q
    RR=np.linalg.svd(F,compute_uv=False)
    print(name,'53/95% col(M) energy rank',np.searchsorted((RR**2).cumsum()/sum(RR**2),[.53,.95])+1,'self-Gram spectrum',RR[:10])
    B=ac@F;r=np.linalg.norm(B,axis=1)
    d=(B[p[:,0]]-B[p[:,1]])/2
    print('correlation row sum w/norm^2, bias with rowsum, bias w/norm^2',np.corrcoef([ac.sum(1),r*r,W['fc2_b']])[np.triu_indices(3,1)])
    print('pair separation vs rms row length',np.linalg.norm(d,axis=1)/np.mean(r*r)**.5)
print('M row mean coupled to q', np.corrcoef(M@q,M.sum(1)))
print('attn q quantiles',np.percentile(q,np.arange(11)*10))
