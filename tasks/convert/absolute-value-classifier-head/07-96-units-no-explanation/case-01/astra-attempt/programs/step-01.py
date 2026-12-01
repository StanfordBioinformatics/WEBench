# WHY: Inspect weight structure and certify activation signs over the full input box.
import numpy as np
print("keys", list(W.keys()))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
mid=(lo+hi)/2; rad=(hi-lo)/2
center=S@mid+b; radius=np.abs(S)@rad
lower=center-radius; upper=center+radius
active=lower>=0; inactive=upper<=0; cross=~(active|inactive)
print("shapes",S.shape,A.shape)
print("box lo/hi ranges",lo.min(),lo.max(),hi.min(),hi.max())
print("certified active/inactive/cross",active.sum(),inactive.sum(),cross.sum())
print("row norm quantiles",np.quantile(np.linalg.norm(S,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("output column norm quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
H=np.column_stack((S,b)); Hn=H/np.linalg.norm(H,axis=1)[:,None]
sim=np.abs(Hn@Hn.T); np.fill_diagonal(sim,0)
print("nearest augmented-row cosine quantiles",np.quantile(sim.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("rows index: lower upper Wnorm Anorm nearest")
for i in range(128):
    print(i, *(float(x) for x in (lower[i],upper[i],np.linalg.norm(S[i]),np.linalg.norm(A[:,i]),sim[i].max())), int(np.argmax(sim[i])))
np.savez("/work/source_arrays.npz",**{k:np.asarray(v) for k,v in W.items()})
