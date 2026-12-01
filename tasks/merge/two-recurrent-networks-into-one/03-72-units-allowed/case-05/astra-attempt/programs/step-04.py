# WHY: Construct a weight-only shared-subspace merge and generate independent test inputs, without running any network.
import numpy as np
D=np.load("/work/sources.npz")
Ldata=np.load("/work/linear_analysis.npz")
J=np.load("/work/joint_linear.npz")
p=(J["p"]+J["p"].T)/2
ev,Qall=np.linalg.eigh(p)
order=np.argsort(ev)[::-1]
ev=ev[order]; Qall=Qall[:,order]
rank=int(np.sum(ev>ev[0]*1e-10))
assert rank==15
Q=Qall[:,:rank]
a=Q.T@J["a"]@Q
b=Q.T@J["b"]
scale=0.01
H=72
out=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),
         V=np.zeros((8,H)),c=np.r_[D["A_c"],D["B_c"]].copy())
out["b_ih"][:rank]=40.0
out["b_ih"][H:H+rank]=-40.0
out["W_ih"][2*H:2*H+rank]=scale*b[:,:8]
out["b_ih"][2*H:2*H+rank]=scale*b[:,8]
out["W_hh"][2*H:2*H+rank,:rank]=a
offset=rank
lo=0
for sn,s in enumerate(("A","B")):
    L=Ldata[s+"_L"]; N=Ldata[s+"_N"]
    q=Q[lo:lo+len(L)]
    target=np.arange(offset,offset+len(N))
    for g in range(3):
        out["W_ih"][g*H+target]=D[s+"_W_ih"][g*64+N]
        out["b_ih"][g*H+target]=D[s+"_b_ih"][g*64+N]
        out["b_hh"][g*H+target]=D[s+"_b_hh"][g*64+N]
        rr=D[s+"_W_hh"][g*64+N]
        out["W_hh"][np.ix_(g*H+target,np.arange(rank))]=rr[:,L]@q/scale
        out["W_hh"][np.ix_(g*H+target,target)]=rr[:,N]
    out["V"][sn*4:sn*4+4,:rank]=D[s+"_V"][:,L]@q/scale
    out["V"][np.ix_(np.arange(sn*4,sn*4+4),target)]=D[s+"_V"][:,N]
    lo+=len(L); offset+=len(N)
np.savez("/work/answer.npz",**out)
np.savez("/work/merge_design.npz",Q=Q,a=a,b=b,scale=np.array(scale),rank=np.array(rank),eigenvalues=ev)
print("active units",offset,"zero units",H-offset)
print("controllability eigenvalues around rank cutoff",ev[12:20])
print("invariance residual norm",np.linalg.norm(J["a"]@Q-Q@a))
print("drive residual norm",np.linalg.norm(J["b"]-Q@b))
print("retained spectral radius",np.max(np.abs(np.linalg.eigvals(a))))
print("max weight",max(np.max(np.abs(v)) for v in out.values()))
# Domain-wide linear impulse-response bounds, not responses to particular inputs.
for s in ("A","B"):
    A=Ldata[s+"_a"]; B=np.column_stack([Ldata[s+"_b"],Ldata[s+"_d"]])
    term=B.copy(); bound=np.zeros(len(A))
    for _ in range(2048):
        bound+=np.sum(np.abs(term),axis=1)
        term=A@term
    print(s,"linearized input-box coordinate bounds: max",bound.max(),"median",np.median(bound))
# Public input law. This is input generation only.
rng=np.random.default_rng(904173)
X=np.zeros((64,256,8),dtype=np.float64)
pulse_values=np.r_[np.arange(-64,-31),np.arange(32,65)]
for seq in X:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            seq[t:min(256,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        seq[:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4)); val=rng.choice(pulse_values)/64
            multiplier=rng.choice([1,-1,0],p=[.5,.25,.25])
            seq[t:min(256,t+length),6]=val
            seq[t:min(256,t+length),7]=val*multiplier
            t+=length
        else:
            t+=1
np.save("/work/test_inputs.npy",X)
for i in range(0,64,4):
    np.save(f"/work/test_inputs_{i//4:02d}.npy",X[i:i+4])
print("Saved one fixed candidate and 64 generated test sequences.")
