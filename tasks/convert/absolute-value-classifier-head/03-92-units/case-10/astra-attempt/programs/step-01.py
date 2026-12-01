# WHY: Inspect supplied weights, proportional hidden directions, and global box bounds without evaluating the network.
import numpy as np
import os
os.makedirs('/work', exist_ok=True)
print("keys", list(W.keys()))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
X=np.asarray(W["calibration"])
np.savez('/work/source_arrays.npz', S=S,b=b,A=A,c=c,lo=lo,hi=hi)
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez('/work/statistics.npz',mu=mu,cov=cov)
np.save('/work/calibration.npy',X)
U=np.column_stack((S,b))
r=np.linalg.norm(U,axis=1)
Un=U/r[:,None]
sim=Un@Un.T
np.fill_diagonal(sim,0)
nn=np.argmax(np.abs(sim),axis=1)
interval_lo=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
interval_hi=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box ranges",lo.min(),lo.max(),hi.min(),hi.max())
print("input norms quantiles", np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("A norms quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("stable positive",np.where(interval_lo>=0)[0], "stable negative",np.where(interval_hi<=0)[0])
print("nearest abs-cos quantiles",np.quantile(np.abs(sim[np.arange(128),nn]),[0,.1,.25,.5,.75,.9,1]))
pairs=sorted([(abs(sim[i,j]),sim[i,j],i,j) for i in range(128) for j in range(i)],reverse=True)
print("top pairs")
for z in pairs[:85]: print(z)
print("cov eigenvalues",np.linalg.eigvalsh(cov)[::8])
