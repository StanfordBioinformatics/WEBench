# WHY: Construct a weight-only shared-state realization and generate legal diagnostic inputs.
import numpy as np
from scipy.linalg import eigvals
S=np.load("/work/sources.npz")
D=np.load("/work/derived.npz")
R=np.load("/work/reduction.npz")
L=R["joint_L"]
F=R["joint_F"]; J=R["joint_J"]
Fr=L.T@F@L
Jr=L.T@J
H=56; d=16; scale=0.01
ans=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),
         V=np.zeros((8,H)),c=np.concatenate([S["A_c"],S["B_c"]]))
# Saturated constant gates implement a small-scale, nearly linear state-space model.
ans["b_ih"][:d]=50.
ans["b_ih"][H:H+d]=-50.
ans["W_ih"][2*H:2*H+d]=scale*Jr[:,:8]
ans["b_ih"][2*H:2*H+d]=scale*Jr[:,8]
ans["W_hh"][2*H:2*H+d,:d]=Fr
for j,p in enumerate(["A","B"]):
    lin=D[p+"_lin"]; non=D[p+"_non"]
    dest=np.arange(d+14*j,d+14*(j+1))
    decode=L[50*j:50*(j+1)]/scale
    for g in range(3):
        srcrows=64*g+non
        dstrows=H*g+dest
        ans["W_ih"][dstrows]=S[p+"_W_ih"][srcrows]
        ans["b_ih"][dstrows]=S[p+"_b_ih"][srcrows]
        ans["b_hh"][dstrows]=S[p+"_b_hh"][srcrows]
        ans["W_hh"][np.ix_(dstrows,np.arange(d))]=S[p+"_W_hh"][np.ix_(srcrows,lin)]@decode
        ans["W_hh"][np.ix_(dstrows,dest)]=S[p+"_W_hh"][np.ix_(srcrows,non)]
    ans["V"][4*j:4*j+4,:d]=S[p+"_V"][:,lin]@decode
    ans["V"][np.ix_(np.arange(4*j,4*j+4),dest)]=S[p+"_V"][:,non]
np.savez("/work/answer.npz",**ans)
np.savez("/work/shared16.npz",**ans)
print("candidate max entry",max(np.max(abs(v)) for v in ans.values()),
      "linear spectral radius",max(abs(eigvals(Fr))))
# Global box-input bounds for the linearized subsystem, not a rollout.
for p in ["A","B"]:
    Fp=D[p+"_F"]; Gp=D[p+"_G"]; bp=D[p+"_b"]
    M=np.eye(50); bound=np.zeros(50); power_sum=np.zeros((50,50))
    for k in range(1024):
        bound+=np.sum(abs(M@Gp),axis=1)+abs(M@bp)
        power_sum+=abs(M)
        M=M@Fp
    print(p,"linearized all-domain state bounds min/median/max",
          bound.min(),np.median(bound),bound.max(),
          "tail matrix norm",np.linalg.norm(M))
    print("max candidate-preactivation box bound",
          np.max((abs(Fp-np.diag(D[p+"_z"]))@bound+
                  np.sum(abs(Gp),axis=1)+abs(bp))/(1-D[p+"_z"])))
rng=np.random.default_rng(647283)
X=np.zeros((128,256,8),dtype=np.float64)
for i in range(len(X)):
    for c in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(256,t+length),c]=rng.integers(-64,65)/64
            t+=length
    for c in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,c]=rng.integers(-a,a+1,256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(256,t+length),6]=a
            X[i,t:min(256,t+length),7]=b
            t+=length
        else:
            t+=1
np.save("/work/inputs.npy",X)
for i in range(0,128,4):
    np.save(f"/work/input_{i//4:02d}.npy",X[i:i+4])
print("saved candidate and 128 diagnostic sequences")
