# WHY: Build the merged network by weight-only state partitioning, algebraic folding,
# constrained SVD, and exact nonnegative lifts for signed linear maps.
import numpy as np
from scipy.linalg import helmert

m0=np.load("/work/masks_v1.npz")
T=np.load("/work/pool_taps.npy")
m={}
for p in ["A","B"]:
    for key in ["cl","co","cn"]:
        m[p+"_"+key]=m0[p+"_"+key].copy()
    dn=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
    rs=W[p+"_fc1_w"][:,m[p+"_cl"]].sum(1)
    m[p+"_fl"]=np.flatnonzero(((dn<.55)&(rs>.8)) | (rs>3.0))
    m[p+"_fo"]=np.flatnonzero((dn<.5)&(rs<-.25))
    m[p+"_fn"]=np.setdiff1d(np.arange(128),np.union1d(m[p+"_fl"],m[p+"_fo"]))

nc=sum(len(m[p+"_cn"]) for p in ["A","B"])
nf=sum(len(m[p+"_fn"]) for p in ["A","B"])
rank=127-nc
assert nf+15 <= 128
print("Retained nonlinear conv6 / fc1:",nc,nf,"linear conv6 rank:",rank)

N=np.zeros((nf,nc))
MN=np.zeros((nf,1024))
bn=np.zeros(nf)
C=np.zeros((16,nf))
F=np.zeros((16,nc))
MO=np.zeros((16,1024))
bo=np.zeros(16)
origK=[]
nw=[]
nb=[]
ci=hi=0
for gi,p in enumerate(["A","B"]):
    cl,cn,fl,fn=[m[p+"_"+key] for key in ["cl","cn","fl","fn"]]
    csl=slice(ci,ci+len(cn)); hsl=slice(hi,hi+len(fn)); osl=slice(8*gi,8*gi+8)
    K=(W[p+"_conv6_w"][cl,:,:,0]@T).reshape(len(cl),1024)
    origK.append(K)
    w1=W[p+"_fc1_w"]; b1=W[p+"_fc1_b"]
    head=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    b2=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    bc=W[p+"_conv6_b"][cl]
    N[hsl,csl]=w1[np.ix_(fn,cn)]
    MN[hsl]=w1[np.ix_(fn,cl)]@K
    bn[hsl]=b1[fn]+w1[np.ix_(fn,cl)]@bc
    C[osl,hsl]=head[:,fn]
    fold=head[:,fl]@w1[fl]
    F[osl,csl]=fold[:,cn]
    MO[osl]=fold[:,cl]@K
    bo[osl]=b2+head[:,fl]@b1[fl]+fold[:,cl]@bc
    nw.append(W[p+"_conv6_w"][cn])
    nb.append(W[p+"_conv6_b"][cn])
    ci+=len(cn); hi+=len(fn)
    print(p,"conv6 L/O/N",len(cl),len(m[p+"_co"]),len(cn),
          "fc1 L/O/N",len(fl),len(m[p+"_fo"]),len(fn))

# Preserve the complete affine-output row space exactly.
_,so,vto=np.linalg.svd(MO,full_matrices=False)
q=vto[so > so[0]*1e-11].copy()
print("Exact affine-output rank",len(q))
# Also preserve products with three upstream weight-derived directions.
Kall=np.concatenate(origK)
_,sk,vtk=np.linalg.svd(Kall,full_matrices=False)
ks=vtk[sk>sk[0]*1e-11]
w5=W["base_conv5_w"].reshape(128,-1)
u5,_,_=np.linalg.svd(w5,full_matrices=False)
directions=[np.linalg.norm(w5,axis=1),W["base_conv5_b"],u5[:,0]]
for v in directions:
    v=np.repeat(v[:,None],8,axis=1).reshape(-1)
    v=(v@ks.T)@ks
    for _ in range(2):
        v-= (v@q.T)@q
    nv=np.linalg.norm(v)
    if nv>1e-10:
        q=np.concatenate([q,(v/nv)[None]],axis=0)
print("Exact constraint rank",len(q))

# Minimize the remaining coefficient error, weighted by outgoing head norms.
sens=np.linalg.norm(C,axis=0)
weighted=sens[:,None]*MN
res=weighted-(weighted@q.T)@q
_,sr,vtr=np.linalg.svd(res,full_matrices=False)
extra=rank-len(q)
basis=np.concatenate([q,vtr[:extra]],axis=0)
assert np.linalg.norm(basis@basis.T-np.eye(rank))<1e-8
LN=MN@basis.T
LO=MO@basis.T
print("Weighted coefficient residual norm",
      np.linalg.norm(sens[:,None]*(MN-LN@basis)))
print("Exact affine coefficient residual",np.linalg.norm(MO-LO@basis))

# Convert pooled coefficient rows back into vertical convolution kernels.
V=(basis.reshape(rank,128,8)@np.linalg.pinv(T)).reshape(rank,128,7,1)
recovered=(V[:,:,:,0]@T).reshape(rank,1024)
print("Pooling geometry reconstruction error",np.linalg.norm(recovered-basis))
scale=np.linalg.norm(V.reshape(rank,-1),axis=1)
V=V/scale[:,None,None,None]
carrier=np.maximum(0,-V.min(axis=0))
linear_filters=V+carrier[None]

ans={}
for name in W:
    if name.startswith("base_"):
        short=name[5:]
        if short not in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
            ans[short]=W[name].copy()
ans["conv6_w"]=np.concatenate(nw+[linear_filters,carrier[None]],axis=0)
ans["conv6_b"]=np.concatenate(nb+[np.zeros(rank+1)])
assert ans["conv6_w"].shape==(128,128,7,1)

GN=np.zeros((nf,128))
GN[:,:nc]=N
GN[:,nc:nc+rank]=LN*scale
GN[:,-1]=-(LN*scale).sum(1)
GF=np.zeros((16,128))
GF[:,:nc]=F
GF[:,nc:nc+rank]=LO*scale
GF[:,-1]=-(LO*scale).sum(1)

# Fourteen independent within-group contrasts, plus one shared positive lift.
H=np.zeros((16,14))
H[:8,:7]=helmert(8,full=False).T
H[8:,7:]=helmert(8,full=False).T
J=H.T@GF
fc_carrier=np.maximum(0,-J.min(axis=0))
ans["fc1_w"]=np.zeros((128,128))
ans["fc1_b"]=np.zeros(128)
ans["fc1_w"][:nf]=GN
ans["fc1_b"][:nf]=bn
ans["fc1_w"][nf:nf+14]=J+fc_carrier[None]
ans["fc1_w"][nf+14]=fc_carrier
ans["fc2_w"]=np.zeros((16,128))
ans["fc2_w"][:,:nf]=C
ans["fc2_w"][:,nf:nf+14]=H
ans["fc2_w"][:,nf+14]=-H.sum(1)
ans["fc2_b"]=bo
print("Affine lift coefficient identity error",
      np.linalg.norm(H@(J+fc_carrier[None])-H.sum(1)[:,None]*fc_carrier[None]-GF))
print("Lifted conv6/fc1 minimum coefficients",
      linear_filters.min(),ans["fc1_w"][nf:].min())
for key in ans:
    ans[key]=np.asarray(ans[key],dtype=np.float64)
    assert np.isfinite(ans[key]).all() and np.max(np.abs(ans[key]))<=1e6
print("Largest submitted magnitude",max(np.max(np.abs(x)) for x in ans.values()))
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_masks.npz",**m)
np.savez("/work/merge_algebra.npz",basis=basis,MN=MN,MO=MO,LN=LN,LO=LO,
         scale=scale,C=C,N=N,F=F,bn=bn,bo=bo,singular_residual=sr)
print("Saved /work/answer.npz")
