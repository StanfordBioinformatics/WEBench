# WHY: Test robustness of class-update coefficients using weight-only directions and bootstrap resampling of weight coordinates.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
Vc=V-V.mean(0)
X=np.column_stack([Vc.T,np.ones(128)])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
cb=np.asarray(W["conv6_b"]); q=np.asarray(W["attn_q"])
directions={
    "ones":np.ones(128),
    "conv6 filter L2":np.linalg.norm(C,axis=1),
    "conv6 filter L1":np.abs(C).sum(1),
    "conv6 abs bias":np.abs(cb),
    "conv6 bias":cb,
    "abs attention":np.abs(q),
}
for name,d in directions.items():
    d=d/(np.linalg.norm(d)+1e-12)*np.sqrt(128)
    y=A@d/128
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name, "coefficients",co[:12])
print("conv6 norm quantiles:",np.quantile(np.linalg.norm(C,axis=1),[0,.1,.5,.9,1]))
print("conv6 bias quantiles:",np.quantile(cb,[0,.1,.5,.9,1]))
print("attention:",q)
# Bootstrap only head-weight coordinates, not inputs, outputs, or activations.
rng=np.random.default_rng(99051)
B=[]
for _ in range(2000):
    ix=rng.integers(0,128,size=128)
    B.append(np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0][:12])
B=np.asarray(B)
print("class coefficient bootstrap 5%,50%,95%:")
print(np.quantile(B,[.05,.5,.95],axis=0).T)
for g,t in [([0,1,3,10],1),([2,4,7,9],9),([5,6,8,11],8)]:
    src=[j for j in g if j!=t]
    print("group",g,"source mean coefficient CI:",np.quantile(B[:,src].mean(1),[.025,.5,.975]),
          "target coefficient CI:",np.quantile(B[:,t],[.025,.5,.975]))
D=np.linalg.lstsq(X,A,rcond=None)[0][:12]
print("Per-class coefficient across incoming channels: 10,50,90%:")
print(np.quantile(D,[.1,.5,.9],axis=1).T)
print("Per-class negative incoming coefficient fraction:",(D<0).mean(1))
