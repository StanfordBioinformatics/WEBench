# WHY: Inspect weights, proportional-unit geometry, and interval bounds using weights and the input box only.
import numpy as np
from scipy.spatial.distance import cdist
print("arrays", [(k, np.shape(v)) for k,v in W.items()])
B=np.c_[W["src_W"],W["src_b"]]
A=W["src_A"]
norm=np.linalg.norm(B,axis=1)
U=B/norm[:,None]
D=cdist(U,U)
np.fill_diagonal(D,np.inf)
near=np.argmin(D,axis=1)
lo,hi=W["box_lo"],W["box_hi"]
L=np.maximum(W["src_W"],0)@lo+np.minimum(W["src_W"],0)@hi+W["src_b"]
H=np.maximum(W["src_W"],0)@hi+np.minimum(W["src_W"],0)@lo+W["src_b"]
print("tensor ranges",[(k,float(np.min(W[k])),float(np.max(W[k]))) for k in ["src_W","src_b","src_A","src_c","box_lo","box_hi"]])
print("nearest input directions: unit,neighbor,distance,aug-norm,out-norm,lo,hi")
for i in np.argsort(D[np.arange(128),near]):
    print(i,near[i],*["%.7g"%x for x in [D[i,near[i]],norm[i],np.linalg.norm(A[:,i]),L[i],H[i]]])
np.savez("/work/weight_analysis.npz",B=B,U=U,norm=norm,D=D,L=L,H=H)
