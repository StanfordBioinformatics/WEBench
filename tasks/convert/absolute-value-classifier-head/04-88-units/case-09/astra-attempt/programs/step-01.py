# WHY: Inspect weights, row similarities, and global input-box bounds; no network evaluation.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("keys", list(W.keys()))
S=np.array(W["src_W"]); b=np.array(W["src_b"]); A=np.array(W["src_A"]); c=np.array(W["src_c"])
lo=np.array(W["box_lo"]); hi=np.array(W["box_hi"])
cal=np.array(W["calibration"])
np.savez("/work/source_arrays.npz", S=S,b=b,A=A,c=c,lo=lo,hi=hi)
np.savez("/work/stats.npz", mean=cal.mean(0),cov=np.cov(cal,rowvar=False))
T=np.c_[S,b]; norms=np.linalg.norm(T,axis=1); U=T/norms[:,None]
sim=U@U.T; np.fill_diagonal(sim,-np.inf)
an=np.linalg.norm(A,axis=0)
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box ranges",lo.min(),lo.max(),hi.min(),hi.max())
print("input mean norm/std range",np.linalg.norm(cal.mean(0)),cal.std(0).min(),cal.std(0).max())
print("W row norm",np.percentile(norms,[0,10,25,50,75,90,100]))
print("A column norm",np.percentile(an,[0,10,25,50,75,90,100]))
print("A singular values",np.linalg.svd(A,compute_uv=False))
print("AW singular values",np.linalg.svd(A@S,compute_uv=False))
print("box stable active",np.where(lower>=0)[0],"inactive",np.where(upper<=0)[0])
print("nearest rows (i,j,cos,norm,A-norm,lower,upper):")
for i in range(128):
    j=int(np.argmax(sim[i]))
    print(i,j,round(sim[i,j],8),round(norms[i],5),round(an[i],5),round(lower[i],3),round(upper[i],3))
