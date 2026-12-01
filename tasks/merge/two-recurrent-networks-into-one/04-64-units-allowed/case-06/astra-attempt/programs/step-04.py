# WHY: Construct a merged GRU from a weight-derived controllable subspace and generate inputs solely for later EXECUTE validation.
import numpy as np
from pathlib import Path
w=np.load("/work/sources.npz")
j=np.load("/work/joint_linear.npz")
ev,U=np.linalg.eigh((j["P"]+j["P"].T)/2)
U=U[:,np.argsort(ev)[::-1][:16]]
M,B=j["M"],j["B"]
scale=1e-3
Mr=U.T@M@U
Br=U.T@B
print("subspace invariance relative residual",np.linalg.norm(M@U-U@Mr)/np.linalg.norm(M@U))
print("input projection relative residual",np.linalg.norm(B-U@Br)/np.linalg.norm(B))
print("reduced spectral radius",np.max(np.abs(np.linalg.eigvals(Mr))))
H=64
out=dict(W_ih=np.zeros((192,8)),W_hh=np.zeros((192,64)),
         b_ih=np.zeros(192),b_hh=np.zeros(192),V=np.zeros((8,64)),c=np.r_[w["A_c"],w["B_c"]])
# Shared filter occupies units 0:16; r=1 and z=0 to floating-point precision.
out["b_ih"][:16]=40.
out["b_ih"][64:80]=-40.
out["W_ih"][128:144]=scale*Br[:,:8]
out["b_ih"][128:144]=scale*Br[:,8]
out["W_hh"][128:144,:16]=Mr
linstart=0
corestart=16
for p,outputstart in (("A",0),("B",4)):
    s=np.load("/work/structure_"+p+".npz")
    l,k=s["const"],s["core"]
    R=U[linstart:linstart+len(l)]/scale
    q=np.arange(corestart,corestart+len(k))
    for g in range(3):
        srcrows=g*64+k
        dstrows=g*64+q
        out["W_ih"][dstrows]=w[p+"_W_ih"][srcrows]
        out["b_ih"][dstrows]=w[p+"_b_ih"][srcrows]
        out["b_hh"][dstrows]=w[p+"_b_hh"][srcrows]
        out["W_hh"][np.ix_(dstrows,np.arange(16))]=w[p+"_W_hh"][srcrows][:,l]@R
        out["W_hh"][np.ix_(dstrows,q)]=w[p+"_W_hh"][srcrows][:,k]
    out["V"][outputstart:outputstart+4,:16]=w[p+"_V"][:,l]@R
    out["V"][np.ix_(np.arange(outputstart,outputstart+4),q)]=w[p+"_V"][:,k]
    corestart+=len(k)
    linstart+=len(l)
np.savez("/work/linear16.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/reduction16.npz",U=U,Mr=Mr,Br=Br,scale=scale)
print("active units",corestart,"max parameter",max(np.max(np.abs(a)) for a in out.values()))

# Input generation is independent of all networks and weights.
rng=np.random.default_rng(381753)
X=np.zeros((120,256,8),dtype=np.float64)
amps=np.r_[np.arange(-64,-31),np.arange(32,65)]
for s in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[s,t:min(t+length,256),ch]=rng.integers(-64,65)/64.
            t+=length
    for ch in (3,4,5):
        a=int(rng.integers(16,65))
        X[s,:,ch]=rng.integers(-a,a+1,size=256)/64.
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=rng.choice(amps)/64.
            sign=rng.choice([1.,-1.,0.],p=[.5,.25,.25])
            X[s,t:min(t+length,256),6]=a
            X[s,t:min(t+length,256),7]=sign*a
            t+=length
        else:
            t+=1
np.save("/work/inputs_all.npy",X)
for i in range(24):
    np.save(f"/work/inputs_{i:02d}.npy",X[i*5:(i+1)*5])
