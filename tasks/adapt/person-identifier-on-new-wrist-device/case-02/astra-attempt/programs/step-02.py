# WHY: Measure dropout-related input statistics and temporal weight structure; no network is evaluated.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source_copy.npz')
x=np.load('/work/fewshot_x.npy')
h=np.rint(15*x[:,:48]+70).astype(int)
s=np.expm1(3*x[:,48:])
u,c=np.unique(h[:,1:],return_counts=True)
v=int(u[c.argmax()])
cnt={int(a):int(b) for a,b in zip(u,c)}
background=np.mean([cnt.get(v+j,0) for j in [-3,-2,-1,1,2,3]])
p=(cnt[v]-background)/(h[:,1:].size-background)
print("modal fill",v,"count",cnt[v],"neighbor mean count",background,"excess-mass dropout estimate",p)
print("first-bin HR quantiles",np.quantile(h[:,0],[0,.1,.25,.5,.75,.9,1]))
print("non-modal HR quantiles",np.quantile(h[h!=v],[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]))
print("non-modal HR mean/std",h[h!=v].mean(),h[h!=v].std())
print("HR histogram 45..105",[(t,int((h==t).sum())) for t in range(45,106)])
for lag in [1,2,3,4,6,8,12,16,24]:
    valid=(h[:,lag:]!=v)&(h[:,:-lag]!=v)
    d=(h[:,lag:]-h[:,:-lag])[valid]
    print("lag",lag,"valid count",len(d),"difference variance",np.var(d))
print("per-position modal rates",np.round(np.mean(h==v,axis=0),2))
for label, a in [('HR',z['W1'][:,:48]),('step',z['W1'][:,48:])]:
    f=dct(a,type=2,axis=1,norm='ortho')
    e=np.square(f).sum(0)
    print(label,"column norms mean/std",np.linalg.norm(a,axis=0).mean(),np.linalg.norm(a,axis=0).std())
    print(label,"DCT cumulative energy",[(k,float(e[:k].sum()/e.sum())) for k in [1,2,3,4,6,8,12,16,24,48]])
    print(label,"constant-direction sums quantiles",np.quantile(a.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print(label,"constant-direction sum norm",np.linalg.norm(a.sum(1)))
for k in ['W1','W2','W3']:
    sv=np.linalg.svd(z[k],compute_uv=False)
    print(k,"leading singular values",sv[:16])
print("bias correlations with channel sums:",
np.corrcoef(np.stack([z['b1'],z['W1'][:,:48].sum(1),z['W1'][:,48:].sum(1)])))
np.savez('/work/device_statistics.npz',fill_bpm=float(v),dropout_probability=float(p))
