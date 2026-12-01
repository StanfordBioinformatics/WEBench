# WHY: Construct the merged GRU by a weight-derived invariant-subspace transformation; generate inputs only for later EXECUTE validation.
import numpy as np
S=np.load("/work/structure.npz")
R=np.load("/work/reduction.npz")
src=np.load("/work/sources.npz")
Q=R["U"][:,:16]
F=Q.T@R["F"]@Q
G=Q.T@R["G"]
b=Q.T@R["b"]
scale=0.01
H=56
wi=np.zeros((3,H,8),dtype=np.float64)
wh=np.zeros((3,H,H),dtype=np.float64)
bi=np.zeros((3,H),dtype=np.float64)
bh=np.zeros((3,H),dtype=np.float64)
V=np.zeros((8,H),dtype=np.float64)
c=np.concatenate([src["A_c"],src["B_c"]])
wi[2,:16]=scale*G
wh[2,:16,:16]=F
bi[2,:16]=scale*b
bi[0,:16]=40.0
bi[1,:16]=-40.0
rowoff=0
noff=16
for op,p in enumerate(["A","B"]):
    lin=S[p+"_lin"]; non=S[p+"_non"]
    q=Q[rowoff:rowoff+len(lin)]
    inds=np.arange(noff,noff+len(non))
    sw=src[p+"_W_ih"].reshape(3,64,8)
    sh=src[p+"_W_hh"].reshape(3,64,64)
    sbi=src[p+"_b_ih"].reshape(3,64)
    sbh=src[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        wi[g,inds]=sw[g,non]
        wh[g][np.ix_(inds,inds)]=sh[g][np.ix_(non,non)]
        wh[g][np.ix_(inds,np.arange(16))]=sh[g][np.ix_(non,lin)]@q/scale
        bi[g,inds]=sbi[g,non]
        bh[g,inds]=sbh[g,non]
    V[4*op:4*op+4,:16]=src[p+"_V"][:,lin]@q/scale
    V[np.ix_(np.arange(4*op,4*op+4),inds)]=src[p+"_V"][:,non]
    rowoff+=len(lin)
    noff+=len(non)
out=dict(W_ih=wi.reshape(168,8),W_hh=wh.reshape(168,56),
         b_ih=bi.reshape(168),b_hh=bh.reshape(168),V=V,c=c)
np.savez("/work/answer.npz",**out)
print("Active units",noff,"zero units",56-noff)
print("Largest parameter magnitude",max(np.abs(a).max() for a in out.values()))
print("Reduced affine spectral radius",np.max(np.abs(np.linalg.eigvals(F))))
print("Invariant residual",np.linalg.norm(R["F"]@Q-Q@F))

rng=np.random.default_rng(20260917)
X=np.zeros((40,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(256,t+length),ch]=rng.integers(-64,65)/64.
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64.
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64.
            m=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(256,t+length),6]=a
            X[i,t:min(256,t+length),7]=a*m
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for i in range(8):
    np.save(f"/work/validation_{i}.npy",X[i*5:i*5+5])
