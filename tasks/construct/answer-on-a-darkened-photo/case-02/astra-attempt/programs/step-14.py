# WHY: Build joint source/candidate coefficient-tensor inner products and project early composed filters directly.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, shutil, numpy as np
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
shutil.copyfile("/work/answer.npz","/work/answer_local_tensor.npz")
E=np.load("/work/early_final.npz"); D=np.load("/work/class_tensor_directions.npz")
xy=grid(range(-1,2),range(-1,2))
def imp(local,i): return .25*local/local.mean()+.75*D[f"imp{i}"]
def joint_project(w,oldxy,newxy,cjoint,ns,nt,beta,sigma,anchor,importance,k):
    co=patch_cov(cjoint[:ns,:ns],oldxy,oldxy)
    cn=patch_cov(cjoint[ns:,ns:],newxy,newxy)
    cx=patch_cov(cjoint[:ns,ns:],oldxy,newxy)
    f=w.reshape(len(w),-1)
    reg=2e-5*np.trace(cn)/len(cn)
    v=solve(cn+reg*np.eye(len(cn)),(f@cx).T,assume_a="pos").T
    goo=f@co@f.T; gnn=v@cn@v.T; gon=f@cx@v.T
    so=np.sqrt(np.maximum(np.diag(goo),1e-12))
    sn=np.sqrt(np.maximum(np.diag(gnn),1e-12))
    newsig=sigma*sn/so
    oc=coeff(beta,sigma); nc=coeff(beta,newsig)
    cross=tensor_gram(oc,nc,gon/(so[:,None]*sn[None,:]))
    gram=tensor_gram(nc,nc,gnn/(sn[:,None]*sn[None,:]))
    sel,a=select_dictionary(cross,gram,importance,k)
    mm=anchor[sel]+moments(beta,newsig)[0][sel]-moments(beta,sigma)[0][sel]
    diag=(oc*oc).sum(0)
    err=diag-2*np.sum(a*cross[:,sel],axis=1)+np.einsum("ij,jk,ik->i",a,gram[np.ix_(sel,sel)],a)
    print("joint selected",sel.tolist(),"cumulative tensor residual",
          float(np.dot(importance,np.maximum(err,0))/np.dot(importance,diag)))
    return v[sel].reshape(k,nt,len(newxy)),beta[sel],newsig[sel],mm,a,anchor-a@mm
# Joint first-layer coefficient metric.
w1j=np.zeros((48,3,3,5))
w1j[:32]=Z["conv1_w"]; w1j[32:,:,:,1:4]=E["c1_w"]
beta1c=E["c1_b"]+E["c1_w"].sum((2,3))@IM["mu"]
pre=cov_after_filters(w1j.reshape(48,3,15),grid(range(-1,2),range(-2,3)),input_cov(),2)
c1j=coefficient_cov(pre,np.r_[IM["beta"],beta1c],np.r_[IM["sig"],E["s1"]])
saved={k:E[k] for k in ["c1_w","c1_b","m1","s1"]}
beta=P["beta2"]; sig=sigma_from_mean(beta,P["m2"])
v,beta2c,sig2c,m2c,a2,d2=joint_project(Z["conv2_w"],grid(range(-2,3),range(-1,2)),xy,
    c1j,32,16,beta,sig,P["m2"],imp(np.sum(Z["conv3_w"]**2,axis=(0,2,3)),2),32)
b2=beta2c-average_kernel(v,xy,32,2)@E["m1"]
saved.update(c2_w=v.reshape(32,16,3,3),c2_b=b2,m2=m2c,s2=sig2c,A2=a2,d2=d2)
# Joint second-layer metric, using original source filters, not a pointwise reconstruction.
w2j=np.zeros((96,48,5,3))
w2j[:64,:32]=Z["conv2_w"]
w2j[64:,32:,1:4,:]=v.reshape(32,16,3,3)
pre=cov_after_filters(w2j.reshape(96,48,15),grid(range(-2,3),range(-1,2)),c1j,2)
c2j=coefficient_cov(pre,np.r_[beta,beta2c],np.r_[sig,sig2c])
del c1j,pre,w2j
# Source third-layer mean-pool coefficient tensor.
raw=Z["conv3_w"]; meanw=np.zeros((96,64,6,6))
for ky in range(3):
    for kx in range(3):
        for py in range(2):
            for px in range(2): meanw[:,:,2*ky+py,2*kx+px]+=raw[:,:,ky,kx]*.25
xyraw=grid([-2,0,2],[-2,0,2]); xyold=grid(range(-2,4),range(-2,4))
fr=raw.reshape(96,-1); fm=meanw.reshape(96,-1)
vr=np.einsum("ij,jk,ik->i",fr,patch_cov(c2j[:64,:64],xyraw,xyraw),fr)
va=np.einsum("ij,jk,ik->i",fm,patch_cov(c2j[:64,:64],xyold,xyold),fm)
r=np.clip((4*va/np.maximum(vr,1e-12)-1)/3,0,1)
sig=.85*np.sqrt(r+.491715*(1-r)); beta=beta_from_mean(sig,P["m3"])
out4=np.zeros((96,96,3,3))
for g in range(4): out4[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
out4[np.arange(96),np.arange(96),1,1]+=1
v,beta3c,sig3c,m3c,a3,d3=joint_project(meanw,xyold,xy,c2j,64,32,beta,sig,P["m3"],
    imp(np.sum(out4*out4,axis=(0,2,3)),3),48)
b3=beta3c-average_kernel(v,xy,16,2)@m2c
w3j=np.zeros((144,96,6,6))
w3j[:96,:64]=meanw
w3j[96:,64:,1:4,1:4]=v.reshape(48,32,3,3)
pre=cov_after_filters(w3j.reshape(144,96,36),xyold,c2j,2)
c3j=coefficient_cov(pre,np.r_[beta,beta3c],np.r_[sig,sig3c])
saved.update(c3_w=v.reshape(48,32,3,3),c3_b=b3,m3=m3c,s3=sig3c,
             A3=a3,d3=d3,C3=c3j[96:,96:],C3joint=c3j)
np.savez("/work/early_joint.npz",**saved)
print("saved joint tensor construction",c3j.shape)
