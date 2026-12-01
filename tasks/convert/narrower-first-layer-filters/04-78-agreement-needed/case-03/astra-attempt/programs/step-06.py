# WHY: Optimize a purely weight-space objective involving fixed conv2–conv1 tensor products.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
des=np.load("/work/projection_design.npz")
v=des["source_modes"]
vp0=des["baseline_modes"]
C=des["C"]; Ct=des["Ct"]; q=des["q"]
scales=des["scales"]; sel=des["sel"]; pos=des["pos"]
covgrids=des["covgrids"]; Q=des["Q"]
D=des["dc_part"]
V=z["conv2_w"]
d=np.sum(V*V,axis=(0,2,3))
coords=[(y-2,x-1) for y in range(5) for x in range(3)]
mats=[V[:,:,y+2,x+1] for y,x in coords]
G={}
for a,(y1,x1) in enumerate(coords):
    for b,(y2,x2) in enumerate(coords):
        key=(y1-y2,x1-x2)
        if key not in G:
            G[key]=np.zeros((32,32))
        G[key]+=mats[a].T@mats[b]
dy=pos[:,None,0]-pos[None,:,0]
dx=pos[:,None,1]-pos[None,:,1]
hc=[]
hd=[]
for k in range(3):
    h=np.zeros((32,15,32,15))
    cg=covgrids[k]; n=cg.shape[0]
    for (y,x),g in G.items():
        cr=cg[(dy+2*y)%n,(dx+2*x)%n]
        h+=np.einsum("op,st->ospt",g,cr)
    h=h.reshape(480,480)
    hc.append((h+h.T)/2)
    hd.append(np.kron(np.diag(d),C[k]))
hc=np.array(hc); hd=np.array(hd)
it=np.array([o*15+s for o in range(32) for s in sel])
H=hc+3*hd
htt=H[:,it][:,:,it]
rhs=np.array([H[k,it]@v[:,k].reshape(-1) for k in range(3)])
const=sum(scales[k]*(v[:,k].reshape(-1)@H[k]@v[:,k].reshape(-1)) for k in range(3))
B=null_space(np.ones((1,9)))
F=[]
for k in range(3):
    L=np.linalg.cholesky(B.T@Ct[k]@B)
    F.append(np.linalg.solve(L,B.T)/np.sqrt(scales[k]))
F=np.array(F)
Es=np.einsum("oki,kij,okj,k->o",v,C,v,scales)
Ed=np.einsum("oki,kij,okj,k->o",D,Ct,D,scales)
rad=np.sqrt(Es-Ed)
U0=np.einsum("oki,kij,kaj,k->oka",vp0-D,Ct,F,scales)
Z0=(U0/rad[:,None,None]).reshape(32,24)
def unpack(x):
    zz=x.reshape(32,24)
    nn=np.linalg.norm(zz,axis=1,keepdims=True)
    unit=zz/nn
    uu=(unit*rad[:,None]).reshape(32,3,8)
    p=D+np.einsum("oka,kaj->okj",uu,F)
    return p,unit,nn
def fun(x):
    p,unit,nn=unpack(x)
    val=const
    gp=np.empty_like(p)
    for k in range(3):
        pk=p[:,k].reshape(-1)
        hp=htt[k]@pk
        val+=scales[k]*(pk@hp-2*pk@rhs[k])
        gp[:,k]=(2*scales[k]*(hp-rhs[k])).reshape(32,9)
    gu=np.einsum("okj,kaj->oka",gp,F).reshape(32,24)
    gz=(rad[:,None]/nn)*(gu-unit*np.sum(unit*gu,axis=1,keepdims=True))
    return float(val),gz.reshape(-1)
res=minimize(fun,Z0.reshape(-1),jac=True,method="L-BFGS-B",
             options={"maxiter":600,"ftol":1e-13,"gtol":1e-8,"maxls":40})
vp,_,_=unpack(res.x)
wt=np.einsum("kc,okuv->ocuv",Q,vp.reshape(32,3,3,3))
np.savez("/work/composed_variant.npz",conv1_w=wt.astype(np.float64),
         conv1_b=z["conv1_b"].astype(np.float64))
np.savez("/work/composed_diagnostics.npz",hc=hc,hd=hd,modes=vp)
def errors(p):
    ep=np.zeros((32,3,15))
    ep[:,:,sel]=p
    err=ep-v
    return np.array([sum(scales[k]*(err[:,k].reshape(-1)@h[k]@err[:,k].reshape(-1))
                         for k in range(3)) for h in [hd,hc]])
baseerr=errors(vp0)
newerr=errors(vp)
print("Optimizer:",res.success,res.message,"iterations",res.nit)
print("Baseline [diagonal metric error, composed metric error]:",baseerr)
print("Variant  [diagonal metric error, composed metric error]:",newerr)
print("Relative changes:",newerr/baseerr-1)
Et=np.einsum("oki,kij,okj,k->o",vp,Ct,vp,scales)
pert=np.einsum("oki,kij,okj,k->o",vp-vp0,Ct,vp-vp0,scales)
print("Per-filter relative squared perturbation from baseline:",np.round(pert/Es,5))
print("Max relative norm error:",np.max(np.abs(Et/Es-1)))
print("Max DC error:",np.max(np.abs(vp.sum(axis=2)-v.sum(axis=2))))
