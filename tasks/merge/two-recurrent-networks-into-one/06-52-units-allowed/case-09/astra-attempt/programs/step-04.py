# WHY: Construct a merged GRU by a weight-derived invariant-subspace transformation;
# also bound linearized candidate magnitudes and generate public-law inputs for EXECUTE.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz")
D=np.load("/work/linear_analysis.npz")
Z=np.load("/work/subspaces.npz")
Q=Z["joint_U"][:,:16]
M=Q.T@Z["joint_M"]@Q
N=Q.T@Z["joint_N"]
d=Q.T@Z["joint_d"]
H=52
scale=1e-3
out=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),
         V=np.zeros((8,H)),c=np.r_[S["A_c"],S["B_c"]])
out["b_ih"][:16]=40
out["b_ih"][H:H+16]=-40
out["W_ih"][2*H:2*H+16]=scale*N
out["W_hh"][2*H:2*H+16,:16]=M
out["b_ih"][2*H:2*H+16]=scale*d
offset=16
qoffset=0
for p,yo in (("A",0),("B",4)):
    lin=D[p+"_lin"];core=D[p+"_core"]
    R=np.zeros((64,H))
    R[lin,:16]=Q[qoffset:qoffset+len(lin)]/scale
    R[core,np.arange(offset,offset+len(core))]=1
    for g in range(3):
        dst=g*H+np.arange(offset,offset+len(core))
        src=g*64+core
        out["W_ih"][dst]=S[p+"_W_ih"][src]
        out["W_hh"][dst]=S[p+"_W_hh"][src]@R
        out["b_ih"][dst]=S[p+"_b_ih"][src]
        out["b_hh"][dst]=S[p+"_b_hh"][src]
    out["V"][yo:yo+4]=S[p+"_V"]@R
    offset+=len(core);qoffset+=len(lin)
    # Bounds on the linearized auxiliary candidate over arbitrary bounded inputs.
    z=D[p+"_z"];r=D[p+"_r"]
    C=r[:,None]*S[p+"_W_hh"][128+lin][:,lin]
    bound=np.sum(abs(S[p+"_W_ih"][128+lin]),axis=1)+abs(D[p+"_d"]/(1-z))
    K=np.column_stack([D[p+"_N"],D[p+"_d"]])
    for k in range(255):
        bound+=np.sum(abs(C@K),axis=1)
        K=D[p+"_M"]@K
    print(p,"linearized candidate absolute bounds:",
          "min",bound.min(),"median",np.median(bound),"max",bound.max())
np.savez("/work/shared_linear.npz",**out)
np.savez("/work/answer.npz",**out)
print("maximum parameter",max(abs(a).max() for a in out.values()),
      "used units",offset,"invariance residual",la.norm(Z["joint_M"]@Q-Q@M))

rng=np.random.default_rng(20260918)
def sample(n,T=256):
    x=np.zeros((n,T,8))
    for i in range(n):
        for j in range(3):
            t=0
            while t<T:
                L=int(rng.integers(8,49))
                x[i,t:min(T,t+L),j]=rng.integers(-64,65)/64
                t+=L
        for j in range(3,6):
            a=int(rng.integers(16,65))
            x[i,:,j]=rng.integers(-a,a+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                L=int(rng.integers(1,4))
                a=int(rng.integers(32,65))/64
                if rng.random()<.5:a=-a
                v=rng.random()
                b=a if v<.5 else (-a if v<.75 else 0)
                x[i,t:min(T,t+L),6]=a
                x[i,t:min(T,t+L),7]=b
                t+=L
            else:t+=1
    return x
x=sample(64)
np.save("/work/inputs64.npy",x)
for i in range(4):np.save(f"/work/inputs{i}.npy",x[16*i:16*(i+1)])
np.save("/work/inputs_first5.npy",x[:5])
print("saved candidate and 64 public-law sequences; no networks evaluated")
