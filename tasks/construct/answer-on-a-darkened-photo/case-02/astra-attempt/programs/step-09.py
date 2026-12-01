# WHY: Rebuild early blocks using a declared, weight-only importance blend: 75% class-directed and 25% local.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_design import *
D=np.load("/work/class_tensor_directions.npz")
def importance(local,i):
    return .25*local/local.mean()+.75*D[f"imp{i}"]
c=input_cov(); mu=IM["mu"]; xy=grid(range(-1,2),range(-1,2)); saved={}
w=Z["conv1_w"].reshape(32,3,-1)
imp=importance(np.sum(Z["conv2_w"]**2,axis=(0,2,3)),1)
v,bet,mm,c,a,d,sel,sig=compress(w,grid(range(-1,2),range(-2,3)),
    IM["beta"],IM["sig"],P["m1"],c,xy,imp,16,64,2)
saved.update(c1_w=v.reshape(16,3,3,3),c1_b=bet-v.sum(2)@mu,A1=a,d1=d,m1=mm,s1=sig)
w=np.einsum("oihw,ij->ojhw",Z["conv2_w"],a).reshape(64,16,-1)
beta=P["beta2"]; sig0=sigma_from_mean(beta,P["m2"])
imp=importance(np.sum(Z["conv3_w"]**2,axis=(0,2,3)),2)
v,bet,mm2,c2,a2,d2,sel,sig=compress(w,grid(range(-2,3),range(-1,2)),
    beta,sig0,P["m2"],c,xy,imp,32,32,2)
saved.update(c2_w=v.reshape(32,16,3,3),c2_b=bet-average_kernel(v,xy,32,2)@mm,
             A2=a2,d2=d2,m2=mm2,s2=sig)
raw=np.einsum("oihw,ij->ojhw",Z["conv3_w"],a2)
xyraw=grid([-2,0,2],[-2,0,2]); xyold=grid(range(-2,4),range(-2,4))
meanw=np.zeros((96,32,6,6))
for ky in range(3):
    for kx in range(3):
        for py in range(2):
            for px in range(2): meanw[:,:,2*ky+py,2*kx+px]+=raw[:,:,ky,kx]*.25
fr=raw.reshape(96,-1); fm=meanw.reshape(96,-1)
vr=np.einsum("ij,jk,ik->i",fr,patch_cov(c2,xyraw,xyraw),fr)
va=np.einsum("ij,jk,ik->i",fm,patch_cov(c2,xyold,xyold),fm)
rho=np.clip((4*va/np.maximum(vr,1e-12)-1)/3,0,1)
sig0=.85*np.sqrt(rho+.491715*(1-rho))
beta=beta_from_mean(sig0,P["m3"])
out4=np.zeros((96,96,3,3))
for g in range(4): out4[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
out4[np.arange(96),np.arange(96),1,1]+=1
imp=importance(np.sum(out4*out4,axis=(0,2,3)),3)
v,bet,mm3,c3,a3,d3,sel,sig=compress(meanw.reshape(96,32,-1),xyold,
    beta,sig0,P["m3"],c2,xy,imp,48,16,2)
saved.update(c3_w=v.reshape(48,32,3,3),c3_b=bet-average_kernel(v,xy,16,2)@mm2,
             A3=a3,d3=d3,m3=mm3,s3=sig,C3=c3)
np.savez("/work/early_final.npz",**saved)
