# WHY: Construct a shared reachable subspace solely from weight-derived operators, then encode it as small-amplitude GRU units.
import numpy as np
from scipy.linalg import block_diag
D=np.load("/work/sources.npz"); P=np.load("/work/linear_parts.npz")
L=block_diag(P["A_L"],P["B_L"])
K=np.vstack([P["A_K"],P["B_K"]]); d=np.r_[P["A_d"],P["B_d"]]
F=np.column_stack([K,d])
powers=[F]
for j in range(1,128):
    powers.append(L@powers[-1])
M=np.concatenate(powers,axis=1)
U,s,_=np.linalg.svd(M,full_matrices=False)
print("Joint reachability singular values:",s)
U=U[:,:16]
Ar=U.T@L@U; Br=U.T@K; dr=U.T@d
print("invariance residual",np.linalg.norm(L@U-U@Ar))
print("input residual",np.linalg.norm(K-U@Br),"bias residual",np.linalg.norm(d-U@dr))
print("reduced eigenvalues",np.sort_complex(np.linalg.eigvals(Ar)))
scale=0.05
H=44
I=np.zeros((3,H,8)); R=np.zeros((3,H,H)); bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.r_[D["A_c"],D["B_c"]]
bi[0,:16]=40.; bi[1,:16]=-40.
I[2,:16]=scale*Br; R[2,:16,:16]=Ar; bi[2,:16]=scale*dr
for j,p in enumerate(["A","B"]):
    q=P[p+"_q"]; l=P[p+"_l"]; idx=np.arange(16+14*j,30+14*j)
    srcI=D[p+"_W_ih"].reshape(3,64,8); srcR=D[p+"_W_hh"].reshape(3,64,64)
    I[:,idx]=srcI[:,q]
    bi[:,idx]=D[p+"_b_ih"].reshape(3,64)[:,q]
    bh[:,idx]=D[p+"_b_hh"].reshape(3,64)[:,q]
    lift=U[50*j:50*(j+1)]/scale
    for g in range(3):
        R[g][np.ix_(idx,idx)]=srcR[g][np.ix_(q,q)]
        R[g][np.ix_(idx,np.arange(16))]=srcR[g][np.ix_(q,l)]@lift
    V[4*j:4*(j+1),idx]=D[p+"_V"][:,q]
    V[4*j:4*(j+1),:16]=D[p+"_V"][:,l]@lift
candidate=dict(W_ih=I.reshape(132,8),W_hh=R.reshape(132,44),b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez("/work/linear_shared.npz",**candidate)
np.savez("/work/answer.npz",**candidate)
np.savez("/work/shared_basis.npz",U=U,Ar=Ar,Br=Br,dr=dr,scale=scale)
print("candidate max magnitude",max(np.max(np.abs(a)) for a in candidate.values()))

# Generate inputs from the published law, without running a network.
rng=np.random.default_rng(184759)
X=np.zeros((60,256,8))
for x in X:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49)); value=rng.integers(-64,65)/64
            x[t:min(t+length,256),ch]=value; t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=rng.integers(32,65)/64 * rng.choice([-1,1])
            fac=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[t:min(t+length,256),6]=a
            x[t:min(t+length,256),7]=a*fac
            t+=length
        else:
            t+=1
np.save("/work/inputs60.npy",X)
np.save("/work/inputs5.npy",X[:5])
