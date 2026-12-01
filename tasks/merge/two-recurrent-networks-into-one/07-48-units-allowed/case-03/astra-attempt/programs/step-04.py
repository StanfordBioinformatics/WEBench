# WHY: Construct a merged GRU by weight-only reachable-subspace reduction of the shared
# constant-gate subsystem, retaining every fully gated unit unchanged.
import numpy as np
from scipy.linalg import block_diag
w=np.load("/work/sources.npz"); p=np.load("/work/linear_parts.npz")
F=block_diag(p["A_F"],p["B_F"])
G=np.vstack([p["A_G"],p["B_G"]])
d=np.r_[p["A_d"],p["B_d"]]
D=np.column_stack([G,d])
K=np.concatenate([np.linalg.matrix_power(F,j)@D for j in range(64)],axis=1)
U,s,_=np.linalg.svd(K,full_matrices=False)
print("Joint reachable singular values:",s)
q=16; U=U[:,:q]
Fr=U.T@F@U; Gr=U.T@G; dr=U.T@d
print("Invariant residual:",np.linalg.norm(F@U-U@Fr))
print("Drive residual:",np.linalg.norm(D-U@(U.T@D)))
print("Reduced spectral radius:",max(abs(np.linalg.eigvals(Fr))))
H=48; scale=1e-3
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
bi[0,:q]=80; bi[1,:q]=-80
I[2,:q]=scale*Gr; R[2,:q,:q]=Fr; bi[2,:q]=scale*dr
for ip,name in enumerate(["A","B"]):
    L=p[name+"_L"]; N=p[name+"_N"]; ni=np.arange(q+ip*14,q+(ip+1)*14)
    lift=U[ip*50:(ip+1)*50]/scale
    wi=w[name+"_W_ih"].reshape(3,64,8)
    wr=w[name+"_W_hh"].reshape(3,64,64)
    b1=w[name+"_b_ih"].reshape(3,64); b2=w[name+"_b_hh"].reshape(3,64)
    for g in range(3):
        I[g,ni]=wi[g,N]
        bi[g,ni]=b1[g,N]; bh[g,ni]=b2[g,N]
        R[g][np.ix_(ni,np.arange(q))]=wr[g][np.ix_(N,L)]@lift
        R[g][np.ix_(ni,ni)]=wr[g][np.ix_(N,N)]
    V[ip*4:(ip+1)*4,:q]=w[name+"_V"][:,L]@lift
    V[np.ix_(np.arange(ip*4,(ip+1)*4),ni)]=w[name+"_V"][:,N]
ans=dict(W_ih=I.reshape(3*H,8),W_hh=R.reshape(3*H,H),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[w["A_c"],w["B_c"]])
np.savez("/work/answer.npz",**ans)
np.savez("/work/shared_reduction.npz",U=U,F=Fr,G=Gr,d=dr,scale=np.array(scale))
print("Written answer; max magnitude:",max(np.max(abs(v)) for v in ans.values()))
# Generate public-law inputs without evaluating any network.
rng=np.random.default_rng(802631)
n=64; T=256; x=np.zeros((n,T,8))
for i in range(n):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            x[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            mode=int(rng.choice([1,-1,0],p=[.5,.25,.25]))
            x[i,t:min(t+length,T),6]=a
            x[i,t:min(t+length,T),7]=a*mode
            t+=length
        else:
            t+=1
np.save("/work/inputs.npy",x)
np.save("/work/probe.npy",x[:5])
