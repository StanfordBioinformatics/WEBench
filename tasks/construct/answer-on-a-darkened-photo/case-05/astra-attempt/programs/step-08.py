# WHY: Construct linear head operators and compress their ridge directions using weight-only error bounds.
import numpy as np, sys, json, os
sys.path.insert(0,"/work")
from weight_design import *
S=np.load("/work/source_weights.npz")
F=np.load("/work/four_blocks.npz")
B=np.load("/work/bias_coordinates.npz")
P5=F["P5"]; ap=F["ap"]
V=S["fc2_w"]-S["fc2_w"].mean(axis=0,keepdims=True)
bv=S["fc2_b"]-S["fc2_b"].mean()
A=S["fc1_w"]; ba=S["fc1_b"]
W6=contract_input(S["conv6_w"],P5)[:,:,:,0]
# Row-normalized horizontal support moved across the fifth-layer ReLU.
smooth=np.zeros((8,8))
for x in range(8):
    valid=np.flatnonzero(np.abs(np.arange(8)-x)<=3)
    smooth[x,valid]=1/len(valid)
# These are parameter operators, not network activations.
ops=np.zeros((128,8,8,16,8,8))
bops=np.broadcast_to(S["conv6_b"][:,None,None],(128,8,8)).copy()
for y in range(8):
    for x in range(8):
        for k in range(7):
            src=y+k-3
            if 0<=src<8:
                ops[:,y,x,:,src,:]+=W6[:,:,k,None]*smooth[x][None,None,:]
                bops[:,y,x]+=S["conv6_w"][:,:,k,0]@F["d5"]
pool=ap[:,None]*ap[None,:]
Z=np.einsum("yx,oyxihw->oihw",pool,ops,optimize=True).reshape(128,1024)
bz=np.einsum("yx,oyx->o",pool,bops)
m=np.repeat(F["m5"],64)
pos=np.array([(y,x) for y in range(8) for x in range(8)])
Lc=np.linalg.cholesky(spatial_cov(pos,ell=1.5,white=.025))
def metric(M):
    weight=M[:,:-1].reshape(-1,16,64)
    z=(.6*(weight@Lc)).reshape(len(M),-1)
    return np.c_[z,M[:,-1]+M[:,:-1]@m]
# Estimate only operator dispersion for the pooling-commutation correction.
mean_energy=np.sum((Z.reshape(128,16,64)@Lc)**2,axis=(1,2))
local_energy=np.zeros(128)
for y in range(8):
    for x in range(8):
        z=ops[:,y,x].reshape(128,16,64)@Lc
        local_energy+=pool[y,x]*np.sum(z*z,axis=(1,2))
ratio=np.clip(mean_energy/(local_energy+1e-30),.05,1)
norm6=np.linalg.norm(S["conv6_w"].reshape(128,-1),axis=1)
sigma6=.9*norm6/np.median(norm6)
k_total=sigma6/np.sqrt(2*np.pi)
k_eff=k_total*np.sqrt(ratio)
j=k_total-k_eff
H=.5*A@Z
bh=.5*A@bz+A@k_total+ba
Mhead=np.c_[H,bh]
Minner=np.c_[Z,bz]
Thead=metric(Mhead); Tinner=metric(Minner)
Oinner=.25*V@A
Oouter=.5*V
print("Head operator pooling ratios:",np.round(np.quantile(ratio,[0,.25,.5,.75,1]),3))
print("Pooling correction range:",np.round(np.quantile(j,[0,.25,.5,.75,1]),3))
np.savez("/work/head_operators.npz",Z=Z,bz=bz,H=H,bh=bh,k_total=k_total,k_eff=k_eff,j=j,
         V=V,bv=bv,Oinner=Oinner,Oouter=Oouter,Mhead=Mhead,Minner=Minner,
         Thead=Thead,Tinner=Tinner,metric_chol=Lc,m=m)
del ops,bops
os.makedirs("/work/head_factors",exist_ok=True)
records=[]
for family,MM,TT,OO,axial,ks in [
    ("inner",Minner,Tinner,Oinner,True,range(3,17)),
    ("outer_abs",Mhead,Thead,Oouter,True,range(4,19)),
    ("outer_pos",Mhead,Thead,V,False,range(16,43,2)),
]:
    imp=np.linalg.norm(OO,axis=0)
    for k in ks:
        P,R,info=coalesce(MM,TT,k,imp,axial=axial,trials=20,seed=300+k)
        bound=float(np.linalg.norm(OO,axis=0)@info["row_error"])
        out=OO@(np.abs(P) if axial else P)
        np.savez(f"/work/head_factors/{family}_{k}.npz",R=R,out=out,P=P,bound=bound)
        records.append(dict(family=family,k=k,bound=bound,relative_error=info["relative_error"]))
    print(family,[(r["k"],round(r["bound"],3)) for r in records if r["family"]==family])
# Linear term: truncated SVD in the same spatial parameter metric.
L=.25*V@A@Z
LM=(.6*(L.reshape(10,16,64)@Lc)).reshape(10,1024)
U,s,vt=np.linalg.svd(LM,full_matrices=False)
np.savez("/work/linear_head.npz",L=L,U=U,s=s)
print("Linear-term metric singular values:",np.round(s,4))
with open("/work/head_bounds.json","w") as f:json.dump(records,f)
