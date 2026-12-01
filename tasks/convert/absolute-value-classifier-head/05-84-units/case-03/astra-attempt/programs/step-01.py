# WHY: Inspect supplied array metadata and weight geometry; compute exact interval bounds over the full input box.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
S=np.array(W["src_W"]); b=np.array(W["src_b"]); A=np.array(W["src_A"]); c=np.array(W["src_c"])
lo=np.array(W["box_lo"]); hi=np.array(W["box_hi"])
for k in W:
    z=np.asarray(W[k])
    print(k, z.shape, z.dtype, "range",float(np.min(z)),float(np.max(z)))
T=np.column_stack([S,b])
norm=np.linalg.norm(T,axis=1)
U=T/norm[:,None]
sim=U@U.T
np.fill_diagonal(sim,0)
nearest=np.max(abs(sim),axis=1)
l=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
u=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box stable positive",np.where(l>=0)[0], "negative",np.where(u<=0)[0])
print("input norm percentiles",np.percentile(norm,[0,10,25,50,75,90,100]))
print("effective output norm percentiles",np.percentile(np.linalg.norm(A,axis=0)*norm,[0,10,25,50,75,90,100]))
print("nearest absolute cosine percentiles",np.percentile(nearest,[0,10,25,50,75,90,100]))
pairs=sorted([(abs(sim[i,j]),sim[i,j],i,j) for i in range(128) for j in range(i)],reverse=True)
print("top 90 alignment pairs:")
for v,s,i,j in pairs[:90]:
    print(i,j,round(s,9),"effective output norms",round(np.linalg.norm(A[:,i])*norm[i],5),round(np.linalg.norm(A[:,j])*norm[j],5))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz",S=S,b=b,A=A,c=c,lo=lo,hi=hi)
