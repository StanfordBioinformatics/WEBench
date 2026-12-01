# WHY: Inspect weight-only structure and rigorous interval bounds for possible algebraic compression.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W), list(W.keys()))
S={k:np.asarray(W[k],dtype=np.float64) for k in ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]}
np.savez("/work/source_arrays.npz",**S)
w,b,a=S["src_W"],S["src_b"],S["src_A"]
T=np.column_stack([w,b])
tn=np.linalg.norm(T,axis=1); an=np.linalg.norm(a,axis=0)
lo=np.maximum(w,0)@S["box_lo"]+np.minimum(w,0)@S["box_hi"]+b
hi=np.maximum(w,0)@S["box_hi"]+np.minimum(w,0)@S["box_lo"]+b
U=T/tn[:,None]; cos=U@U.T
np.fill_diagonal(cos,0)
best=np.argmax(np.abs(cos),axis=1)
print("box ranges:", np.min(S["box_lo"]),np.max(S["box_lo"]),np.min(S["box_hi"]),np.max(S["box_hi"]))
print("fixed positive",np.where(lo>=0)[0],"fixed negative",np.where(hi<=0)[0])
print("index | row norm | out norm | interval | nearest row | cosine")
for i in range(128):
 print(i,round(tn[i],5),round(an[i],5),np.round([lo[i],hi[i]],4),best[i],round(cos[i,best[i]],8))
print("SVD W",np.linalg.svd(w,compute_uv=False))
print("SVD A",np.linalg.svd(a,compute_uv=False))
print("SVD A W",np.linalg.svd(a@w,compute_uv=False))
