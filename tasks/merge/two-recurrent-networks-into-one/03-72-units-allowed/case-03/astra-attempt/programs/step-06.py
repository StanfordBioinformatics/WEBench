# WHY: Construct the merged GRU by an analytic shared-subspace transformation; generate independent test inputs without running networks.
import numpy as np
D=np.load("/work/sources.npz")
S=np.load("/work/linear_analysis.npz")
J=np.load("/work/joint_linear.npz")
H=72; k=16; scale=1e-4
R=J["R"]; M=R.T@J["M"]@R; U=R.T@J["U"]; d=R.T@J["d"]
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.r_[D["A_c"],D["B_c"]]
# Saturated constant gates give r=1 and z=0 in the stated float64 sigmoid.
bi[0,:k]=40.0
bi[1,:k]=-40.0
wi[2,:k]=scale*U
wh[2,:k,:k]=M
bi[2,:k]=scale*d
for j,p in enumerate(["A","B"]):
    L=S[p+"_L"]; N=S[p+"_N"]
    loc=np.arange(k+j*14,k+(j+1)*14)
    Rp=R[j*50:(j+1)*50]/scale
    srcwi=D[p+"_W_ih"].reshape(3,64,8)
    srcwh=D[p+"_W_hh"].reshape(3,64,64)
    srcbi=D[p+"_b_ih"].reshape(3,64)
    srcbh=D[p+"_b_hh"].reshape(3,64)
    wi[:,loc]=srcwi[:,N]
    bi[:,loc]=srcbi[:,N]; bh[:,loc]=srcbh[:,N]
    for g in range(3):
        wh[g][np.ix_(loc,np.arange(k))]=srcwh[g][np.ix_(N,L)]@Rp
        wh[g][np.ix_(loc,loc)]=srcwh[g][np.ix_(N,N)]
    V[j*4:j*4+4,:k]=D[p+"_V"][:,L]@Rp
    V[np.ix_(np.arange(j*4,j*4+4),loc)]=D[p+"_V"][:,N]
ans=dict(W_ih=wi.reshape(216,8),W_hh=wh.reshape(216,72),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez("/work/answer.npz",**ans)
np.savez("/work/shared_linear_candidate.npz",**ans)
print("Candidate active units:",44,"maximum parameter magnitude:",max(np.abs(a).max() for a in ans.values()))
print("Reduced spectral radius:",max(abs(np.linalg.eigvals(M))))
rng=np.random.default_rng(819274)
X=np.zeros((64,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))/64
            a*=int(rng.choice([-1,1]))
            factor=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=factor*a
            t+=length
        else:
            t+=1
np.save("/work/test_inputs.npy",X)
for start in range(0,64,5):
    np.save(f"/work/inputs_{start:02d}.npy",X[start:start+5])
print("Saved 64 independently generated input sequences.")
