# WHY: Build weight-only affine offsets, mosaic-aware kernel calibration, and the composed tail operator.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
B=np.load("/work/bias_algebra.npz")
P=np.load("/work/camera_projection.npz")
C0=np.load("/work/camera_regularized.npz")

def dense(n):
    w=S[f"conv{n}_w"]
    if n!=4: return w.copy()
    z=np.zeros((96,96,3,3))
    for g in range(4):
        z[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return z

# Stabilize square / poorly conditioned cancellation systems using weight-norm priors.
m1=B["cancel1"]; m2=B["cancel2"]
n3=np.linalg.norm(S["conv3_w"].reshape(96,-1),axis=1)
prior3=n3*np.median(B["cancel3"])/np.median(n3)
prior4=np.maximum(B["cancel4"],prior3+.08)
A4,A5=B["dc4"],B["dc5"]
ridge=.065
# Variables are m3 and nonnegative residual increment; m4=m3+increment.
AA=np.block([[A4,np.zeros_like(A4)],[A5,A5],
             [ridge*np.eye(96),np.zeros((96,96))],
             [ridge*np.eye(96),ridge*np.eye(96)]])
bb=np.r_[-S["conv4_b"],-S["conv5_b"],ridge*prior3,ridge*prior4]
sol=lsq_linear(AA,bb,bounds=(.025,np.inf),tol=1e-10,max_iter=300).x
m3=sol[:96]; m4=m3+sol[96:]
a6=B["dc6"]
n5=np.linalg.norm(S["conv5_w"].reshape(128,-1),axis=1)
prior5=n5*np.median(B["cancel5"])/np.median(n5)
m5=lsq_linear(np.vstack([a6,.05*np.eye(128)]),
              np.r_[-S["conv6_b"],.05*prior5],
              bounds=(.025,np.inf),tol=1e-10,max_iter=300).x
for n,m in [(2,m1),(3,m2),(4,m3),(5,m4),(6,m5)]:
    print("offset",n-1,"range",np.round(np.quantile(m,[0,.25,.5,.75,1]),3),
          "bias residual",round(np.linalg.norm(B[f"dc{n}"]@m+S[f"conv{n}_b"])/np.linalg.norm(S[f"conv{n}_b"]),4))

# Mosaic-aware first-layer kernel projection.
freq=P["freq"]; metric=P["metric"]
fy,fx=np.meshgrid(freq,freq,indexing="ij")
tap=np.arange(-5,6)
blur=(np.einsum("t,tyx->yx",S["cam_blur"],np.exp(1j*tap[:,None,None]*fy))*
      np.einsum("t,tyx->yx",S["cam_blur"],np.exp(1j*tap[:,None,None]*fx))).real
yy,xx=np.meshgrid(np.arange(-1,2),np.arange(-1,2),indexing="ij")
basis=np.exp(1j*(yy.ravel()[:,None,None]*fy+xx.ravel()[:,None,None]*fx))
hold=np.cos(fy/2)*np.cos(fx/2)
mos=np.stack([np.exp(-.5j*(fy+fx))*hold,
              np.cos(.5*(fy-fx))*hold,
              np.exp(.5j*(fy+fx))*hold])
design=mos[:,None]*basis[None]*blur[None,None]
F=np.linalg.inv(P["M"])
color=.8*np.ones((3,3))+.2*np.eye(3)
camera_color=F@color@F.T
normal=np.einsum("cky x,dly x,yx->ckdl",design.conj(),design,metric,optimize=True).real if False else None
normal=np.einsum("ckuv,dluv,uv->ckdl",design.conj(),design,metric,optimize=True).real
normal*=camera_color[:,None,:,None]
normal=normal.reshape(27,27)+np.kron(np.diag(C0["noisevar"]),np.eye(9))
oy,ox=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
oldbasis=np.exp(1j*(oy.ravel()[:,None,None]*fy+ox.ravel()[:,None,None]*fx))
old=np.einsum("oik,kuv->oiuv",S["conv1_w"].reshape(32,3,15),oldbasis)
rhs=np.einsum("ckuv,oiuv,ic,uv->ock",design.conj(),old,color@F.T,metric,optimize=True).real.reshape(32,27)
constraint=np.kron(np.eye(3),np.ones((1,9)))
KKT=np.block([[normal,constraint.T],[constraint,np.zeros((3,3))]])
dc=S["conv1_w"].sum((2,3))@P["M"]
cw=np.linalg.solve(KKT,np.concatenate([rhs,dc],axis=1).T).T[:,:27].reshape(32,3,3,3)
cb=S["conv1_b"]+S["conv1_w"].sum((2,3))@P["offset"]

# Exact weight-path composition, with average finite-grid validity of each path.
R4=.75*dense(4)
R4[:,:,1,1]+=np.eye(96)
W5=S["conv5_w"][:,:,0,:]
W6=S["conv6_w"][:,:,:,0]
tail=np.zeros((128,96,9,9))
for cy in range(-3,4):
    for bx in range(-3,4):
        mid=W6[:,:,cy+3]@W5[:,:,bx+3]
        for ay in range(-1,2):
            for ax in range(-1,2):
                dy,dx=cy+ay,bx+ax
                valid_y=(8-(max(0,cy,cy+ay)-min(0,cy,cy+ay)))/8
                valid_x=(8-(max(0,bx,bx+ax)-min(0,bx,bx+ax)))/8
                final_valid=(1-abs(dy)/8)*(1-abs(dx)/8)
                tail[:,:,dy+4,dx+4]+=(valid_y*valid_x/final_valid)*(mid@R4[:,:,ay+1,ax+1])

# A common spatial weight metric, used only for tensor norm calibration.
r=np.exp(-np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])/1.5)
v5=np.einsum("oit,i->oit",W5,m4)
v6=np.einsum("oit,i->oit",W6,m5)
scale5=np.sqrt(np.einsum("oit,ts,ois->o",v5,r,v5))
scale6=np.sqrt(np.einsum("oit,ts,ois->o",v6,r,v6))
gain56=float(scale5@m5/(scale5@scale5))
m6=np.maximum(.04,gain56*scale6)
print("Tail norm-transfer coefficient",gain56)
print("Final feature scale quantiles",np.round(np.quantile(m6,[0,.25,.5,.75,1]),3))
print("Mosaic-aware camera kernel norms",
      np.round(np.quantile(np.linalg.norm(cw.reshape(32,-1),axis=1),[0,.25,.5,.75,1]),3))
np.savez("/work/construction_base.npz",
         m1=m1,m2=m2,m3=m3,m4=m4,m5=m5,m6=m6,
         camera_w=cw,camera_b=cb,camera_metric=normal,
         tail=tail,tail_norm_reference=scale6,
         tail_center=B["dc6"]@m5+S["conv6_b"])
