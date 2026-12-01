# WHY: Project the source tail's composed weight tensors directly through the joint early-layer tensor metric.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve,cho_factor,cho_solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
E=np.load("/work/early_joint.npz"); D=np.load("/work/class_tensor_directions.npz")
k4=conv_operator(Z["conv4_w"],groups=4)+sparse.eye(6144,format="csr")
k5=conv_operator(Z["conv5_w"])
gate=D["gate4"]; off=P["m4"]-gate*D["mu4"]
l5=(k5@sparse.diags(np.repeat(gate,64))@k4).toarray()
b5=k5@(np.repeat(gate*Z["conv4_b"]+off,64))+np.repeat(Z["conv5_b"],64)
del k4,k5
xy=grid(range(8),range(8)); cj=E["C3joint"]
cs=patch_cov(cj[:96,:96],xy,xy)
cn=patch_cov(cj[96:,96:],xy,xy)
cx=patch_cov(cj[:96,96:],xy,xy)
ls=l5@cs; lx=l5@cx
del cs,cx
rawvar=np.maximum(np.sum(l5*ls,axis=1),1e-10)
beta5=l5@np.repeat(P["m3"],64)+b5
sigbase=sigma_from_mean(P["beta5"],P["m5"])
rawbase=np.sqrt(rawvar.reshape(128,64).mean(1))
sig5=np.repeat(np.maximum(sigbase,rawbase)/rawbase,64)*np.sqrt(rawvar)
mu5,var5=moments(beta5,sig5)
mu5=mu5.reshape(128,64)
mu5+=P["m5"][:,None]-mu5.mean(1,keepdims=True)
mu5=np.maximum(mu5,0).reshape(-1)
cf5=coeff(beta5,sig5)
# Direct projection of spatial-sum filter coefficients into the retained channels.
dcsource=l5.reshape(128,64,96,64).sum(3).mean(1)
cz=cj[96:,96:,0,0]
crosszero=cj[:96,96:,0,0]
reg=1e-4*np.trace(cz)/48
dc=solve(cz+reg*np.eye(48),(dcsource@crosszero).T,assume_a="pos").T
gdc=dc@cz@dc.T
sd=np.sqrt(np.maximum(np.diag(gdc),1e-12))
dc*= (sigbase/sd)[:,None]
gdc=dc@cz@dc.T; sd=np.sqrt(np.maximum(np.diag(gdc),1e-12))
cfdc=coeff(P["beta5"],sd)
gd=tensor_gram(cfdc,cfdc,gdc/(sd[:,None]*sd[None,:]))
sel,_=select_dictionary(gd,gd,D["imp5"],16)
bw=dc[sel]; betac4=P["beta5"][sel]; bn=betac4-bw@E["m3"]
pre44=np.einsum("ai,ipjq,bj->apbq",bw,cn.reshape(48,64,48,64),bw,optimize=True).reshape(1024,1024)
sig4=np.sqrt(np.maximum(np.diag(pre44),1e-12))
cf4=coeff(np.repeat(betac4,64),sig4)
g44=tensor_gram(cf4,cf4,pre44/(sig4[:,None]*sig4[None,:]))
m4n=moments(np.repeat(betac4,64),sig4)[0]
crosspre=np.einsum("rip,ji->rjp",lx.reshape(8192,48,64),bw,optimize=True).reshape(8192,1024)
g54=tensor_gram(cf5,cf4,crosspre/(sig5[:,None]*sig4[None,:]))
reg=.003*np.mean(np.diag(g44))
a5=cho_solve(cho_factor(g44+reg*np.eye(1024),lower=True),g54.T).T
d5=mu5-a5@m4n
ratio=rawvar/(sig5*sig5)
energy=sum(cf5[n]**2*ratio**(n+1) for n in range(ORDER))
err=energy-2*np.sum(a5*g54,axis=1)+np.sum((a5@g44)*a5,axis=1)
print("joint c4 dictionary",sel.tolist())
print("cumulative conv5 coefficient residual",float(np.maximum(err,0).sum()/energy.sum()))
# Tail spatial metrics remain derived from original source filter tensors.
center=np.arange(128)*64+36
ccpre=ls[center]@l5[center].T
c5chan=tensor_gram(cf5[:,center],cf5[:,center],
                  ccpre/(sig5[center,None]*sig5[None,center]))
vv=var5.reshape(128,64); ix=np.arange(128)
c5chan[ix,ix]+=np.maximum(vv[:,36]-np.diag(c5chan),0)
st=np.sqrt(np.maximum(np.diag(c5chan),1e-12)); sa=np.sqrt(vv.mean(1))
c5chan=c5chan/(st[:,None]*st[None,:])*sa[:,None]*sa[None,:]
samepre=ls.reshape(128,64,6144)@l5.reshape(128,64,6144).transpose(0,2,1)
ss=sig5.reshape(128,64)
rho=np.clip(samepre/(ss[:,:,None]*ss[:,None,:]),-1,1)
cf=cf5.reshape(ORDER,128,64); samecov=np.zeros_like(samepre); power=np.ones_like(samepre)
for n in range(ORDER):
    power*=rho; samecov+=cf[n,:,:,None]*cf[n,:,None,:]*power
pp=np.arange(64); samecov[:,pp,pp]+=np.maximum(vv-samecov[:,pp,pp],0)
r5=(samecov/np.sqrt(np.maximum(vv[:,:,None]*vv[:,None,:],1e-15))).mean(0)
scale5=np.sqrt(vv/np.maximum(vv.mean(1,keepdims=True),1e-12))
np.savez("/work/bottleneck_joint.npz",c4_w=bw.reshape(16,48,1,1),c4_b=bn,
         A5=a5,d5=d5,m4=m4n,G44=g44,m5=mu5,C5channel=c5chan,R5=r5,
         scale5=scale5,var5=var5,beta5=beta5,sigma5=sig5)
print("joint bottleneck saved; maximum reconstruction coefficient",np.max(np.abs(a5)))
