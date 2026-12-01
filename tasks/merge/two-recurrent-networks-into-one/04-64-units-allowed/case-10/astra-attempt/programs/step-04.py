# WHY: Construct a shared-subspace merge analytically and generate inputs for EXECUTE-only validation.
import numpy as np
from pathlib import Path
d=np.load("/work/joint_linear.npz")
M,U,P=d["M"],d["U"],d["P"]
ev,vec=np.linalg.eigh(P)
Q=vec[:,-15:]
Mr=Q.T@M@Q
Ur=Q.T@U
print("subspace invariance residual",np.linalg.norm(M@Q-Q@Mr))
print("input residual",np.linalg.norm(U-Q@Ur))
np.savez("/work/shared_basis.npz",Q=Q,Mr=Mr,Ur=Ur)
H=64; scale=1e-3
out={"W_ih":np.zeros((3*H,8)), "W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H),"b_hh":np.zeros(3*H),
     "V":np.zeros((8,H)), "c":np.r_[W["A_c"],W["B_c"]].copy()}
# Shared near-linear state occupies coordinates 0:15.
out["b_ih"][:15]=40.
out["b_ih"][H:H+15]=-40.
out["W_ih"][2*H:2*H+15]=scale*Ur[:,:8]
out["b_ih"][2*H:2*H+15]=scale*Ur[:,8]
out["W_hh"][2*H:2*H+15,:15]=Mr
for j,p in enumerate(["A","B"]):
    b=np.load("/work/"+p+"_blocks.npz"); lin,nl=b["lin"],b["nl"]
    q=Q[49*j:49*(j+1)]
    ni=np.arange(15+15*j,30+15*j)
    for g in range(3):
        rows=g*H+ni; sr=g*64+nl
        out["W_ih"][rows]=W[p+"_W_ih"][sr]
        out["b_ih"][rows]=W[p+"_b_ih"][sr]
        out["b_hh"][rows]=W[p+"_b_hh"][sr]
        out["W_hh"][np.ix_(rows,np.arange(15))]=W[p+"_W_hh"][np.ix_(sr,lin)]@q/scale
        out["W_hh"][np.ix_(rows,ni)]=W[p+"_W_hh"][np.ix_(sr,nl)]
    out["V"][j*4:j*4+4,:15]=W[p+"_V"][:,lin]@q/scale
    out["V"][np.ix_(np.arange(4*j,4*j+4),ni)]=W[p+"_V"][:,nl]
np.savez("/work/linear_merge.npz",**out)
np.savez("/work/answer.npz",**out)
print("max parameter",max(np.max(np.abs(a)) for a in out.values()))
# Generate only inputs; no network evaluation occurs in this block.
rng=np.random.default_rng(923581)
x=np.zeros((128,256,8))
pulsevals=np.r_[np.arange(-64,-31),np.arange(32,65)]
for s in range(len(x)):
    for c in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            x[s,t:min(256,t+length),c]=rng.integers(-64,65)/64
            t+=length
    for c in range(3,6):
        a=int(rng.integers(16,65))
        x[s,:,c]=rng.integers(-a,a+1,256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4)); a=rng.choice(pulsevals)/64
            mult=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[s,t:min(t+length,256),6]=a
            x[s,t:min(t+length,256),7]=mult*a
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",x)
for k in range(0,128,5):
    np.save(f"/work/input_{k:03d}.npy",x[k:k+5])
print("Saved candidate and validation inputs.")
