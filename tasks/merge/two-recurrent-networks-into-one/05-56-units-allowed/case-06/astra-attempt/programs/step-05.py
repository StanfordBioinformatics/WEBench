# WHY: Construct the merged GRU by a weight-only invariant-subspace transformation, and generate test inputs without running networks.
import numpy as np
from pathlib import Path
D=np.load("/work/sources.npz")
P=np.load("/work/linear_parts.npz")
K=np.load("/work/reachability.npz")
Q=K["joint_U"][:,:16]
L=Q.T@K["joint_L"]@Q
G=Q.T@K["joint_G"]
scale=1e-3
H=56
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.concatenate((D["A_c"],D["B_c"]))
I[2,:16]=scale*G[:,:8]
R[2,:16,:16]=L
bi[2,:16]=scale*G[:,8]
bi[0,:16]=100.
bi[1,:16]=-100.
offset=16
loff=0
for p,yo in (("A",0),("B",4)):
    u=P[p+"_u"]; l=P[p+"_l"]
    inds=np.arange(offset,offset+len(u))
    M=Q[loff:loff+len(l)]/scale
    si=D[p+"_W_ih"].reshape(3,64,8)
    sr=D[p+"_W_hh"].reshape(3,64,64)
    sbi=D[p+"_b_ih"].reshape(3,64)
    sbh=D[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        I[g,inds]=si[g,u]
        R[g][np.ix_(inds,np.arange(16))]=sr[g][np.ix_(u,l)]@M
        R[g][np.ix_(inds,inds)]=sr[g][np.ix_(u,u)]
        bi[g,inds]=sbi[g,u]
        bh[g,inds]=sbh[g,u]
    V[yo:yo+4,:16]=D[p+"_V"][:,l]@M
    V[yo:yo+4,inds]=D[p+"_V"][:,u]
    offset+=len(u); loff+=len(l)
answer=dict(W_ih=I.reshape(3*H,8),W_hh=R.reshape(3*H,H),
            b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez("/work/answer.npz",**answer)
np.savez("/work/linear_merge.npz",**answer)
print("Active units",offset,"padding",H-offset,"max parameter",max(np.max(abs(v)) for v in answer.values()))
print("joint invariance",np.linalg.norm(K["joint_L"]@Q-Q@L))
# Weight-only domain bound on the reduced linear state, using absolute matrix impulse sums.
powerG=G.copy()
bound=np.zeros(16)
for t in range(256):
    bound+=np.sum(abs(powerG),axis=1)
    powerG=L@powerG
print("All-domain linear-state coordinate bounds",bound)
print("Scaled maximum bound",scale*bound.max())

def inputs(seed,n,T):
    rng=np.random.default_rng(seed)
    x=np.zeros((n,T,8))
    for i in range(n):
        for j in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                x[i,t:min(T,t+length),j]=rng.integers(-64,65)/64
                t+=length
        for j in range(3,6):
            a=int(rng.integers(16,65))
            x[i,:,j]=rng.integers(-a,a+1,T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=rng.choice([-1,1])*rng.integers(32,65)/64
                q=rng.choice([1,-1,0],p=[.5,.25,.25])
                x[i,t:min(T,t+length),6]=a
                x[i,t:min(T,t+length),7]=q*a
                t+=length
            else:t+=1
    return x
x=inputs(513701,80,256)
np.save("/work/test_inputs.npy",x)
for k in range(16):
    np.save(f"/work/test_{k:02d}.npy",x[5*k:5*k+5])
print("Saved candidate and 80 law-distributed test sequences in batches of five.")
