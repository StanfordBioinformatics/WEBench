# WHY: Construct the merged GRU by a weight-derived invariant-subspace projection;
# generate independent public-law inputs solely for later EXECUTE validation.
import numpy as np
S=np.load("/work/sources.npz"); Z=np.load("/work/structure.npz")
J=np.load("/work/linear_analysis.npz")
U=J["reach_vec"][:,-15:]
M=J["M"]; D=J["D"]
R=U.T@M@U
B=U.T@D
print("invariant-subspace residual",np.linalg.norm(M@U-U@R))
print("input projection residual",np.linalg.norm(D-U@B))
print("reduced spectral radius",np.max(np.abs(np.linalg.eigvals(R))))
scale=1e-3
wi=np.zeros((3,64,8));wh=np.zeros((3,64,64))
bi=np.zeros((3,64));bh=np.zeros((3,64))
V=np.zeros((8,64));c=np.concatenate([S["A_c"],S["B_c"]])
bi[0,:15]=40;bi[1,:15]=-40
wi[2,:15]=scale*B[:,:8]
bi[2,:15]=scale*B[:,8]
wh[2,:15,:15]=R
start=15; offset=0
for j,p in enumerate(["A","B"]):
    L=Z[p+"_L"];N=Z[p+"_N"]
    rows=np.arange(start,start+len(N))
    Up=U[offset:offset+len(L)]
    oldwi=S[p+"_W_ih"].reshape(3,64,8)
    oldwh=S[p+"_W_hh"].reshape(3,64,64)
    oldbi=S[p+"_b_ih"].reshape(3,64)
    oldbh=S[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        wi[g,rows]=oldwi[g,N]
        bi[g,rows]=oldbi[g,N]
        bh[g,rows]=oldbh[g,N]
        wh[g][np.ix_(rows,rows)]=oldwh[g][np.ix_(N,N)]
        wh[g][np.ix_(rows,np.arange(15))]=oldwh[g][np.ix_(N,L)]@Up/scale
    V[4*j:4*j+4,:15]=S[p+"_V"][:,L]@Up/scale
    V[4*j:4*j+4,rows]=S[p+"_V"][:,N]
    start+=len(N);offset+=len(L)
candidate=dict(W_ih=wi.reshape(192,8),W_hh=wh.reshape(192,64),
               b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez("/work/answer.npz",**candidate)
np.savez("/work/design.npz",U=U,R=R,B=B,scale=scale)
print("used units",start,"maximum weight",max(np.max(np.abs(a)) for a in candidate.values()))
rng=np.random.default_rng(762841)
X=np.zeros((100,256,8))
for x in X:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            x[t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        x[:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            v7=rng.choice([amp,-amp,0],p=[.5,.25,.25])
            x[t:min(t+length,256),6]=amp
            x[t:min(t+length,256),7]=v7
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for i in range(20):
    np.save(f"/work/inputs_{i:02d}.npy",X[5*i:5*i+5])
print("Saved candidate and 100 validation sequences.")
