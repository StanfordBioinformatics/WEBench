# WHY: Build the final candidate from weight-only refinements and analytic camera/kernel transformations.
from pathlib import Path
code=r'''
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr
from design_utils import *
from refine_weights import refine_basis
S=np.load("/work/source_weights.npz")
Q=np.load("/work/weight_coordinates.npz")
T=np.load("/work/kernel_metric.npz")
C=np.load("/work/camera_projection.npz")
L=np.load("/work/late_contraction.npz")
pos3=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
p=C["basis_pos"]; E=C["basis"]
bases=[(ci,ell) for ci in range(2) for ell in T["lengths"]]
def cammetric(delta):
    d=p[:,None]-p[None,:]+np.asarray(delta)
    d2=np.sum(d*d,axis=-1)
    V=sum(a*np.kron(T["colors"][ci],np.exp(-d2/(2*ell**2)))
          for a,(ci,ell) in zip(T["coef"],bases) if a>1e-12)
    out=E@V@E.T
    nv=np.diag(C["camera_noise"]).reshape(3,9)[:,0]
    for ci in range(3):
        z=pos3[:,None]-pos3[None,:]+np.asarray(delta)
        out[ci*9:(ci+1)*9,ci*9:(ci+1)*9]+=nv[ci]*np.all(z==0,axis=-1)
    return out
def compressed(raw,M,count,imp):
    w,P,D,groups,initial=merge_filters(raw,M,count,imp)
    w,P,D,err,defect,hist=refine_basis(raw,M,P,imp)
    print("compression",len(raw),"->",count,
          "kernel errors",round(float(initial),4),round(float(err),4),
          "max triangle defect",round(float(defect.max()),4),
          "refinement iterations",len(hist)-1)
    return w,P,D
def inferred_length(k,Mzero,Mtwo_x,Mtwo_y,common):
    a=k.reshape(len(k),-1)
    v=np.einsum("ij,jk,ik->i",a,Mzero,a)
    r=(np.einsum("ij,jk,ik->i",a,Mtwo_x,a)+
       np.einsum("ij,jk,ik->i",a,Mtwo_y,a))/(2*np.maximum(v,1e-12))
    r=np.clip(np.mean(.75*r+.25*r*r),common+.02,.97)
    return float(np.clip(np.sqrt(-.5/np.log((r-common)/(1-common))),.65,2.5))

M0=C["camera_gram"]+C["camera_noise"]
Mx=cammetric((1,0)); My=cammetric((0,1))
Md=(cammetric((1,1))+cammetric((1,-1)))/2
imp1=np.sum(S["conv2_w"]**2,axis=(0,2,3))
k1,p1,d1=compressed(C["kernels"],M0,16,imp1)
base1=p1@(S["conv1_b"]+S["conv1_w"].sum((2,3))@C["mu0"])
pool1,ps1=pool_geometry(k1,M0,Mx,My,Md)
pre1=k1.reshape(16,-1)@M0@k1.reshape(16,-1).T
k1/=ps1[:,None,None,None]; d1*=ps1; p1/=ps1[:,None]
beta1=base1/ps1
b1=(base1-pool1)/ps1-k1.sum((2,3))@C["cam_center"]
m1=normal_positive_coordinate(beta1)
ch1=relu_gram_prior(pre1)
ell1=inferred_length(k1,M0,cammetric((2,0)),cammetric((0,2)),.3)

raw2=np.einsum("oihw,ij->ojhw",S["conv2_w"],d1)
old2=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
red2,sp2=spatial_project(raw2,old2,pos3,length=ell1,ridge=.04)
red2=red2.reshape(64,16,3,3)
G2=patch_metric(ch1,pos3,ell1,.3)
imp2=np.sum(S["conv3_w"]**2,axis=(0,2,3))
k2,p2,d2=compressed(red2,G2,32,imp2)
base2=p2@Q["residual2"]
G2x=shifted_metric(ch1,pos3,(1,0),ell1,.3)
G2y=shifted_metric(ch1,pos3,(0,1),ell1,.3)
G2d=(shifted_metric(ch1,pos3,(1,1),ell1,.3)+shifted_metric(ch1,pos3,(1,-1),ell1,.3))/2
pool2,ps2=pool_geometry(k2,G2,G2x,G2y,G2d)
pre2=k2.reshape(32,-1)@G2@k2.reshape(32,-1).T
k2/=ps2[:,None,None,None]; d2*=ps2; p2/=ps2[:,None]
beta2=base2/ps2
b2=(base2-pool2)/ps2-coverage(k2,32)@m1
m2=normal_positive_coordinate(beta2)
ch2=relu_gram_prior(pre2)
ell2=inferred_length(k2,G2,shifted_metric(ch1,pos3,(2,0),ell1,.3),
                     shifted_metric(ch1,pos3,(0,2),ell1,.3),.25)

raw3=np.einsum("oihw,ij->ojhw",S["conv3_w"],d2)
old3=np.array([(y,x) for y in (-2,0,2) for x in (-2,0,2)])
red3,sp3=spatial_project(raw3,old3,pos3,length=ell2,ridge=.05)
red3=red3.reshape(96,32,3,3)
G3=patch_metric(ch2,pos3,ell2,.25)
head_importance=np.sum(L["head"]**2,axis=0)
q=S["attn_q"]
head_importance+=.2*np.sum(L["head"]**2)*q*q/max(float(q@q),1e-12)
imp3=np.einsum("o,oihw->i",head_importance,L["kernel"]**2)
k3,p3,d3=compressed(red3,G3,64,imp3)
beta3=p3@Q["residual3"]
b3=beta3-coverage(k3,16)@m2
G3x=shifted_metric(ch2,pos3,(1,0),ell2,.25)
G3y=shifted_metric(ch2,pos3,(0,1),ell2,.25)
G3d=(shifted_metric(ch2,pos3,(1,1),ell2,.25)+shifted_metric(ch2,pos3,(1,-1),ell2,.25))/2
pool3,ps3=pool_geometry(k3,G3,G3x,G3y,G3d)
pre3=k3.reshape(64,-1)@G3@k3.reshape(64,-1).T
bc=beta3+pool3
m3=normal_positive_coordinate(bc,ps3)
t=bc/ps3
gp=ndtr(t); phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
v3=np.maximum((bc*bc+ps3*ps3)*gp+bc*ps3*phi-m3*m3,1e-8)
r3=np.sqrt(np.maximum(v3-(gp*ps3)**2,1e-8))
ch3=np.outer(gp*ps3,gp*ps3)*pre3+np.outer(r3,r3)*pre3*pre3
ell3=inferred_length(k3,G3,shifted_metric(ch2,pos3,(2,0),ell2,.25),
                     shifted_metric(ch2,pos3,(0,2),ell2,.25),.35)

raw4=np.einsum("oihw,ij->ojhw",L["kernel"],d3)
old4=np.array([(y,x) for y in range(-4,5) for x in range(-4,5)])
red4,sp4=spatial_project(raw4,old4,pos3,length=ell3,ridge=.06)
red4=red4.reshape(128,64,3,3)
f=1-np.abs(np.arange(-1,2))/8
red4/=f[None,None,:,None]*f[None,None,None,:]
G4=patch_metric(ch3,pos3,ell3,.35)
k4,p4,d4=compressed(red4,G4,64,head_importance)
beta4=p4@Q["residual6"]
b4=beta4-coverage(k4,8)@m3
m4=normal_positive_coordinate(beta4)
fc=L["head"]@d4
fb=L["head_bias"]-fc@m4
answer={"c1_w":k1,"c1_b":b1,"c2_w":k2,"c2_b":b2,
        "c3_w":k3,"c3_b":b3,"c4_w":k4,"c4_b":b4,
        "fc_w":fc,"fc_b":fb}
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez("/work/final_weight_state.npz",
         d1=d1,d2=d2,d3=d3,d4=d4,p1=p1,p2=p2,p3=p3,p4=p4,
         m1=m1,m2=m2,m3=m3,m4=m4,ch1=ch1,ch2=ch2,ch3=ch3,
         pool1=pool1,pool2=pool2,pool3=pool3,ps1=ps1,ps2=ps2,ps3=ps3,
         beta1=beta1,beta2=beta2,beta3=beta3,beta4=beta4,
         ell=np.array([ell1,ell2,ell3]),
         spatial2=sp2,spatial3=sp3,spatial4=sp4)
print("Spatial metric lengths:",np.round([ell1,ell2,ell3],4))
for key,v in answer.items():
    print(key,v.shape,v.dtype,"max magnitude",round(float(np.max(np.abs(v))),6),
          "finite",bool(np.isfinite(v).all()))
print("Total numbers:",sum(v.size for v in answer.values()))
'''
Path("/work/build_final.py").write_text(code)
exec(compile(code,"/work/build_final.py","exec"))
