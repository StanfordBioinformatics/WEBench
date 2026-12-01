# WHY: Construct a shared linear realization plus both unchanged nonlinear blocks, entirely from weights; generate inputs only for EXECUTE.
import numpy as np
from pathlib import Path
q=dict(np.load("/work/shared16.npz"))
H=64
out={"W_ih":np.zeros((3*H,8)), "W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H), "b_hh":np.zeros(3*H),
     "V":np.zeros((8,H)), "c":np.concatenate([W["A_c"],W["B_c"]]).copy()}
scale=1e-3
# Shared states are scale times the 16-dimensional A-coordinate realization.
# r=1 and z=0 (to floating-point precision) give an almost-linear tanh recurrence.
out["b_ih"][:16]=40
out["b_ih"][64:80]=-40
out["W_ih"][128:144]=scale*q["B"][:,:8]
out["b_ih"][128:144]=scale*q["B"][:,8]
out["W_hh"][128:144,:16]=q["A"]
for p,start,ystart in [("A",16,0),("B",30,4)]:
    st=dict(np.load("/work/"+p+"_structure.npz"))
    non,lin=st["non"],st["lin"]
    dest=np.arange(start,start+14)
    T=q["T"+p]
    for g in range(3):
        rows=dest+64*g
        src=non+64*g
        out["W_ih"][rows]=W[p+"_W_ih"][src]
        out["b_ih"][rows]=W[p+"_b_ih"][src]
        out["b_hh"][rows]=W[p+"_b_hh"][src]
        out["W_hh"][np.ix_(rows,dest)]=W[p+"_W_hh"][np.ix_(src,non)]
        out["W_hh"][np.ix_(rows,np.arange(16))]=W[p+"_W_hh"][np.ix_(src,lin)]@T/scale
    out["V"][ystart:ystart+4,:16]=W[p+"_V"][:,lin]@T/scale
    out["V"][np.ix_(np.arange(ystart,ystart+4),dest)]=W[p+"_V"][:,non]
np.savez("/work/linear_shared.npz",**out)
np.savez("/work/answer.npz",**out)
print("Saved analytic 44-active-unit merge; max weight",max(np.max(np.abs(a)) for a in out.values()))
# Generate the public input law, without executing a network.
rng=np.random.default_rng(2195087)
X=np.zeros((128,256,8),dtype=np.float64)
pulsevals=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4)); a=rng.choice(pulsevals)/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save("/work/inputs128.npy",X)
np.save("/work/inputs5.npy",X[:5])
for j in range(8):
    np.save(f"/work/inputs16_{j}.npy",X[16*j:16*(j+1)])
for j in range(16):
    np.save(f"/work/inputs8_{j}.npy",X[8*j:8*(j+1)])
print("Saved 128 independently generated input sequences.")
