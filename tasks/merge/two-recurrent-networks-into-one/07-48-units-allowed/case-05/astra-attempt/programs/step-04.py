# WHY: Construct a weight-only shared-state reduction and generate legal inputs for EXECUTE.
import numpy as np
D=np.load("/work/sources.npz"); S=np.load("/work/structure.npz"); J=np.load("/work/joint.npz")
Q=J["Q"][:,:15]; scale=0.01
H=48
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
Mred=Q.T@J["M"]@Q; Gred=Q.T@J["G"]
wi[2,:15]=scale*Gred[:,:8]
wh[2,:15,:15]=Mred
bi[0,:15]=40.; bi[1,:15]=-40.; bi[2,:15]=scale*Gred[:,8]
offset=15; qoffset=0
for p,oy in (("A",0),("B",4)):
    lin=S[p+"_lin"]; non=S[p+"_non"]
    qp=Q[qoffset:qoffset+len(lin)]/scale
    ow=D[p+"_W_ih"].reshape(3,64,8); oh=D[p+"_W_hh"].reshape(3,64,64)
    ob=D[p+"_b_ih"].reshape(3,64); ohb=D[p+"_b_hh"].reshape(3,64)
    ids=np.arange(offset,offset+len(non))
    wi[:,ids]=ow[:,non]; bi[:,ids]=ob[:,non]; bh[:,ids]=ohb[:,non]
    for g in range(3):
        wh[g][np.ix_(ids,np.arange(15))]=oh[g][np.ix_(non,lin)]@qp
        wh[g][np.ix_(ids,ids)]=oh[g][np.ix_(non,non)]
    V[oy:oy+4,:15]=D[p+"_V"][:,lin]@qp
    V[oy:oy+4,ids]=D[p+"_V"][:,non]
    offset+=len(non); qoffset+=len(lin)
ans=dict(W_ih=wi.reshape(144,8),W_hh=wh.reshape(144,48),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[D["A_c"],D["B_c"]])
np.savez("/work/shared15.npz",**ans)
np.savez("/work/answer.npz",**ans)
print("invariance residual",np.linalg.norm(J["M"]@Q-Q@Mred))
print("input projection residual",np.linalg.norm(J["G"]-Q@Gred))
print("maximum parameter",max(np.abs(a).max() for a in ans.values()))
# Input generation only; no network evaluation.
rng=np.random.default_rng(472910)
X=np.zeros((64,256,8))
for x in X:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            x[t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        x[:,ch]=rng.integers(-amp,amp+1,256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            choice=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[t:min(t+length,256),6]=amp
            x[t:min(t+length,256),7]=choice*amp
            t+=length
        else:
            t+=1
np.save("/work/test_inputs.npy",X)
for i in range(16):
    np.save(f"/work/input_{i:02d}.npy",X[4*i:4*i+4])
