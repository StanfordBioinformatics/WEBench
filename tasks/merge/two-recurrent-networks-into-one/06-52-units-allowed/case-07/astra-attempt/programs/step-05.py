# WHY: Construct a fixed analytic merge from the shared reachable subspace; generate validation inputs without running a network.
import numpy as np
D=np.load("/work/sources.npz")
P=np.load("/work/linear_parts.npz")
J=np.load("/work/joint_linear.npz")
H=52
U=J["U"][:,:16]
scale=0.01
F=U.T@J["F"]@U
G=scale*(U.T@J["G"])
d=scale*(U.T@J["d"])
X=np.zeros((3,H,8),np.float64)
R=np.zeros((3,H,H),np.float64)
bi=np.zeros((3,H),np.float64)
bh=np.zeros((3,H),np.float64)
V=np.zeros((8,H),np.float64)
c=np.r_[D["A_c"],D["B_c"]]
X[2,:16]=G
R[2,:16,:16]=2*F  # Constant reset gate is 1/2.
bi[1,:16]=-100.0  # Constant update gate is zero under the stated tanh convention.
bi[2,:16]=d
offset=16
lin_offset=0
for j,p in enumerate(["A","B"]):
    L=P[p+"_L"]; N=P[p+"_N"]
    m=len(N)
    oldX=D[p+"_W_ih"].reshape(3,64,8)
    oldR=D[p+"_W_hh"].reshape(3,64,64)
    oldbi=D[p+"_b_ih"].reshape(3,64)
    oldbh=D[p+"_b_hh"].reshape(3,64)
    T=U[lin_offset:lin_offset+len(L)]/scale
    for g in range(3):
        X[g,offset:offset+m]=oldX[g,N]
        R[g,offset:offset+m,:16]=oldR[g][np.ix_(N,L)]@T
        R[g,offset:offset+m,offset:offset+m]=oldR[g][np.ix_(N,N)]
        bi[g,offset:offset+m]=oldbi[g,N]
        bh[g,offset:offset+m]=oldbh[g,N]
    V[4*j:4*j+4,:16]=D[p+"_V"][:,L]@T
    V[4*j:4*j+4,offset:offset+m]=D[p+"_V"][:,N]
    offset+=m
    lin_offset+=len(L)
answer=dict(W_ih=X.reshape(3*H,8),W_hh=R.reshape(3*H,H),
            b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez("/work/answer.npz",**answer)
np.savez("/work/merge_design.npz",U=U,scale=scale,F=F,G=G,d=d)
print("Active units",offset,"maximum weight",max(np.max(np.abs(a)) for a in answer.values()))
print("Reduced spectral radius",np.max(np.abs(np.linalg.eigvals(F))))

rng=np.random.default_rng(630621)
inputs=np.zeros((160,256,8),np.float64)
amps=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(len(inputs)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            inputs[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        inputs[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=rng.choice(amps)/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            inputs[i,t:min(t+length,256),6]=a
            inputs[i,t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",inputs)
for i in range(32):
    np.save(f"/work/validation_{i:02d}.npy",inputs[5*i:5*i+5])
print("Saved fixed candidate and 160 independent validation sequences.")
