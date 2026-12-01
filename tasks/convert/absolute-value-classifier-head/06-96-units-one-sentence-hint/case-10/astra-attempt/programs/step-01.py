# WHY: Inspect weight structure and certify hidden-unit signs using box interval bounds; no network is evaluated.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
for k in ["src_W","src_b","src_A","src_c","box_lo","box_hi"]:
    x=np.asarray(W[k])
    print(k,x.shape,"range",float(x.min()),float(x.max()),"norm",float(np.linalg.norm(x)))
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box signs active/inactive/crossing",np.sum(lb>=0),np.sum(ub<=0),np.sum((lb<0)&(ub>0)))
print("lower range",lb.min(),lb.max(),"upper range",ub.min(),ub.max())
print("W singular values",np.linalg.svd(S,compute_uv=False))
print("A singular values",np.linalg.svd(A,compute_uv=False))
B=np.c_[S,b]
norm=np.linalg.norm(B,axis=1)
Bn=B/norm[:,None]
corr=Bn@Bn.T
np.fill_diagonal(corr,0)
best=np.max(np.abs(corr),axis=1)
print("augmented row norm quantiles",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("nearest abs cosine quantiles",np.quantile(best,[0,.1,.25,.5,.75,.9,1]))
print("nearest pairs")
for i in range(128):
    j=np.argmax(np.abs(corr[i]))
    if i<j:
        print(i,int(j),float(corr[i,j]),float(norm[i]),float(norm[j]),float(np.linalg.norm(A[:,i])),float(np.linalg.norm(A[:,j])))
np.savez("/work/source_arrays.npz",S=S,b=b,A=A,c=c,lo=lo,hi=hi)
