# WHY: Inspect weight structure and certified box bounds, without running a network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", [(k, np.shape(v)) for k,v in W.items()])
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
mid=(lo+hi)/2; rad=(hi-lo)/2
lower=S@mid+b-np.abs(S)@rad
upper=S@mid+b+np.abs(S)@rad
print("Ranges of weights:", [(k,float(np.min(W[k])),float(np.max(W[k]))) for k in ["src_W","src_b","src_A","src_c"]])
print("Box bounds:", float(lo.min()),float(lo.max()),float(hi.min()),float(hi.max()))
print("Stable positive:", np.flatnonzero(lower>=0))
print("Stable negative:", np.flatnonzero(upper<=0))
print("Output column norm quantiles:", np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
H=np.column_stack([S,b])
norms=np.linalg.norm(H,axis=1)
U=H/np.maximum(norms[:,None],1e-300)
dist=np.sqrt(np.maximum(0,2-2*np.abs(U@U.T)))
np.fill_diagonal(dist,np.inf)
nearest=np.argmin(dist,axis=1)
print("Nearest signed row-distance quantiles:",np.quantile(dist.min(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Close signed pairs:",[(i,int(nearest[i]),float(dist[i,nearest[i]])) for i in range(128) if nearest[i]>i and dist[i,nearest[i]]<.15])
print("S singular values:",np.linalg.svd(S,compute_uv=False))
print("A singular values:",np.linalg.svd(A,compute_uv=False))
np.savez("/work/inspection.npz",lower=lower,upper=upper,nearest=nearest,distance=dist)
