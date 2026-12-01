# WHY: Recover default-initialization tensors and measure learned-weight traces after subtracting them.
import numpy as np
seed=202595848
r=np.random.RandomState(seed).randint(0,2**32,size=54456,dtype=np.uint32)
u=(r&np.uint32(0xffffff)).astype(float)/2**24
pos=0;init={};delta={}
L=W["lost_units"].astype(int);K=np.setdiff1d(np.arange(16),L)
for name in ["W1","b1","W2","b2","W3","b3","W4","b4"]:
    shape=W[name].shape;n=int(np.prod(shape))
    fan={"W1":96,"b1":96,"W2":320,"b2":320,"W3":16,"b3":16,"W4":320,"b4":320}[name]
    bound=np.float32(1/np.sqrt(fan))
    init[name]=((u[pos:pos+n]*float(np.float32(2*bound))-float(bound)).astype(np.float32)).reshape(shape).astype(float)
    pos+=n;delta[name]=W[name]-init[name]
    mask=np.ones(shape,bool)
    if name in ["W2","b2"]:mask[L]=False
    a=W[name][mask];b=init[name][mask]
    print(name,"initial corr",np.corrcoef(a,b)[0,1],"delta rms",np.sqrt(np.mean((a-b)**2)),
          "exact unchanged fraction",np.mean(a==b))
np.savez("/work/initialization.npz",seed=seed,**init)
np.savez("/work/deltas.npz",**delta)
def corr(a,b):return np.corrcoef(np.ravel(a),np.ravel(b))[0,1]
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
a0=init["W1"];b0=init["W2"];c0=init["W3"]
da=delta["W1"];db=delta["W2"];dc=delta["W3"]
ii=np.triu_indices(len(K),1);jj=np.triu_indices(320,1)
for cn,c in [("C",C),("dC",dc),("DC",D@C),("DdC",D@dc)]:
    print("B gram against",cn,corr((B[K]@B[K].T)[ii],(c[:,K].T@c[:,K])[ii]))
for an,g in [("AA",A@A.T),("dAdA",da@da.T),("gramdiff",A@A.T-a0@a0.T),
             ("dAb",np.c_[da,delta["b1"]]@np.c_[da,delta["b1"]].T)]:
    print("B column gram against",an,corr((B[K].T@B[K])[jj],g[jj]))
print("row initial/final correlations",[(int(j),corr(B[j],b0[j])) for j in K])
print("W2 initialization projection coefficient",np.sum(B[K]*b0[K])/np.sum(b0[K]**2))
print("dA singular values",np.linalg.svd(da,compute_uv=False)[:20])
print("dC singular values",np.linalg.svd(dc,compute_uv=False))
