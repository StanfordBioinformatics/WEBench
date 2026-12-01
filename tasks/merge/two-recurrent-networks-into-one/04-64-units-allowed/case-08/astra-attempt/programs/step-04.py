# WHY: Construct reduced GRUs by projecting weight-derived reachable subspaces,
# and generate public-law inputs for later EXECUTE validation. No network is run.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz"); D=np.load("/work/linear_parts.npz")
def reach_basis(M,U,d):
    J=np.column_stack([U,d]); terms=[]
    for k in range(160):
        terms.append(J)
        J=M@J
    Q,sv,_=la.svd(np.concatenate(terms,axis=1),full_matrices=False)
    print("reachability singular values",sv)
    rank=int(np.sum(sv>sv[0]*1e-7))
    return Q[:,:rank]

def build(shared,path):
    Ms=[D[p+"_M"] for p in ["A","B"]]
    Us=[D[p+"_U"] for p in ["A","B"]]
    ds=[D[p+"_d"] for p in ["A","B"]]
    M=la.block_diag(*Ms); U=np.vstack(Us); d=np.concatenate(ds)
    if shared:
        Q=reach_basis(M,U,d)
    else:
        Q=la.block_diag(*[reach_basis(Ms[i],Us[i],ds[i]) for i in range(2)])
    print(path,"linear rank",Q.shape[1],
          "invariance residual",la.norm(M@Q-Q@(Q.T@M@Q)),
          "input residual",la.norm(U-Q@(Q.T@U)),
          "bias residual",la.norm(d-Q@(Q.T@d)))
    H=64; width=30+Q.shape[1]; assert width<=H
    X=np.zeros((3,H,8)); R=np.zeros((3,H,H))
    bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H)); c=np.r_[S["A_c"],S["B_c"]]
    scale=1e-3
    off=0; loff=0
    for j,p in enumerate(["A","B"]):
        N=D[p+"_N"]; L=D[p+"_L"]
        ni=np.arange(off,off+len(N)); li=np.arange(30,width)
        Qj=Q[loff:loff+len(L)]
        sx=S[p+"_W_ih"].reshape(3,64,8); sr=S[p+"_W_hh"].reshape(3,64,64)
        sbi=S[p+"_b_ih"].reshape(3,64); sbh=S[p+"_b_hh"].reshape(3,64)
        X[:,ni]=sx[:,N]; bi[:,ni]=sbi[:,N]; bh[:,ni]=sbh[:,N]
        for g in range(3):
            R[g][np.ix_(ni,ni)]=sr[g][np.ix_(N,N)]
            R[g][np.ix_(ni,li)]=sr[g][np.ix_(N,L)]@Qj/scale
        V[4*j:4*j+4,ni]=S[p+"_V"][:,N]
        V[4*j:4*j+4,30:width]=S[p+"_V"][:,L]@Qj/scale
        off+=len(N); loff+=len(L)
    lin=np.arange(30,width)
    bi[0,lin]=40.; bi[1,lin]=-40.
    X[2,lin]=scale*(Q.T@U)
    R[2][np.ix_(lin,lin)]=Q.T@M@Q
    bi[2,lin]=scale*(Q.T@d)
    np.savez(path,W_ih=X.reshape(192,8),W_hh=R.reshape(192,64),
             b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
    np.savez(path.replace(".npz","_map.npz"),Q=Q,scale=scale)
build(False,"/work/separate_linear.npz")
build(True,"/work/shared_linear.npz")

rng=np.random.default_rng(705137)
n=80; T=256; inp=np.zeros((n,T,8))
for i in range(n):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            inp[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        inp[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4)); a=rng.integers(32,65)*rng.choice([-1,1])/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            inp[i,t:min(T,t+length),6]=a
            inp[i,t:min(T,t+length),7]=b
            t+=length
        else:t+=1
np.save("/work/inputs.npy",inp)
np.save("/work/probe5.npy",inp[:5])
