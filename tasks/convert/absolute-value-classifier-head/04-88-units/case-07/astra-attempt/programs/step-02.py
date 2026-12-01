# WHY: Identify near-collinear weight groups and summarize affine signs from domain bounds and data moments, without evaluating per-vector activations.
import numpy as np
from scipy.sparse.csgraph import connected_components
S=np.load('/work/source_arrays.npz'); T=np.load('/work/stats.npz')
w,b,a,c=[S[k] for k in ('src_W','src_b','src_A','src_c')]
lo,hi=S['box_lo'],S['box_hi']; mu,cov=T['mu'],T['cov']
z=np.c_[w,b]; norms=np.linalg.norm(z,axis=1)
G=(z/norms[:,None])@(z/norms[:,None]).T
ng,lab=connected_components(abs(G)>.999,directed=False)
groups=[np.flatnonzero(lab==i) for i in range(ng)]
print('group count',ng,'sizes',np.bincount([len(g) for g in groups]))
print('non-singleton groups')
for g in groups:
    if len(g)>1:
        ref=z[g[0]]/norms[g[0]]
        coeff=z[g]@ref
        folded=a[:,g]*abs(coeff)[None,:]
        ratio=np.linalg.norm(folded.sum(axis=1))/np.sum(np.linalg.norm(folded,axis=0))
        print(g.tolist(),'signed scale',np.round(coeff,5),'folded cancellation ratio',round(ratio,6))
means=w@mu+b
std=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',w,cov,w),0))
lower=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
upper=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
print('unit mean/sd and domain bounds, sorted by absolute mean/sd')
for i in np.argsort(-abs(means)/std):
    print('%3d group%3d  b%8.4f norm%7.4f outnorm%7.4f mean%8.4f sd%7.4f zscore%7.2f box[%8.3f,%8.3f]' %
          (i,lab[i],b[i],norms[i],np.linalg.norm(a[:,i]),means[i],std[i],means[i]/std[i],lower[i],upper[i]))
np.savez('/work/geometry.npz',labels=lab,means=means,std=std,lower=lower,upper=upper)
