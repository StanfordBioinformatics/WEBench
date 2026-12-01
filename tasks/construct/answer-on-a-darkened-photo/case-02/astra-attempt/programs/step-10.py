# WHY: Compose convolution weight operators and match their coefficient tensors to a 16-channel pointwise bottleneck.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0,"/work")
from tensor_design import *
E=np.load("/work/early_final.npz")
D=np.load("/work/class_tensor_directions.npz")
def conv_operator(w,n=8,groups=1):
    out,ig,kh,kw=w.shape; inc=ig*groups
    result=sparse.csr_matrix((out*n*n,inc*n*n))
    for y in range(kh):
        for x in range(kw):
            rows=[]; cols=[]
            for r in range(n):
                for c in range(n):
                    rr=r+y-kh//2; cc=c+x-kw//2
                    if 0<=rr<n and 0<=cc<n:
                        rows.append(r*n+c); cols.append(rr*n+cc)
            shift=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n*n,n*n))
            channel=np.zeros((out,inc))
            for g in range(groups):
                channel[g*(out//groups):(g+1)*(out//groups),g*ig:(g+1)*ig]=w[g*(out//groups):(g+1)*(out//groups),:,y,x]
            result+=sparse.kron(sparse.csr_matrix(channel),shift,format="csr")
    return result
open("/work/conv_operator.py","w").write(
    "import numpy as np\nfrom scipy import sparse\n"+__import__("inspect").getsource(conv_operator)
    if False else "")
# Save its definition independently for later blocks.
optext=r'''
import numpy as np
from scipy import sparse
def conv_operator(w,n=8,groups=1):
    out,ig,kh,kw=w.shape; inc=ig*groups
    result=sparse.csr_matrix((out*n*n,inc*n*n))
    for y in range(kh):
        for x in range(kw):
            rows=[]; cols=[]
            for r in range(n):
                for c in range(n):
                    rr=r+y-kh//2; cc=c+x-kw//2
                    if 0<=rr<n and 0<=cc<n:
                        rows.append(r*n+c); cols.append(rr*n+cc)
            shift=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n*n,n*n))
            channel=np.zeros((out,inc))
            for g in range(groups):
                channel[g*(out//groups):(g+1)*(out//groups),g*ig:(g+1)*ig]=w[g*(out//groups):(g+1)*(out//groups),:,y,x]
            result+=sparse.kron(sparse.csr_matrix(channel),shift,format="csr")
    return result
'''
open("/work/conv_operator.py","w").write(optext)
k4=conv_operator(Z["conv4_w"],groups=4)+sparse.eye(96*64,format="csr")
k5=conv_operator(Z["conv5_w"])
gate=D["gate4"]; off=P["m4"]-gate*D["mu4"]
rec=sparse.kron(sparse.csr_matrix(E["A3"]),sparse.eye(64),format="csr")
l4=sparse.diags(np.repeat(gate,64))@k4@rec
b4lin=np.repeat(gate,64)*(k4@np.repeat(E["d3"],64)+np.repeat(Z["conv4_b"],64))+np.repeat(off,64)
l5=(k5@l4).toarray()
b5=k5@b4lin+np.repeat(Z["conv5_b"],64)
del k4,k5,l4,rec
xy=grid(range(8),range(8))
cin=patch_cov(E["C3"],xy,xy)
lc=l5@cin
rawvar=np.maximum(np.sum(l5*lc,axis=1),1e-10)
beta5=l5@np.repeat(E["m3"],64)+b5
sig5base=sigma_from_mean(P["beta5"],P["m5"])
base_raw=np.sqrt(rawvar.reshape(128,64).mean(1))
# Any coefficient variance lost by affine residual reduction is treated as
# unrepresented tensor directions, rather than generated observations.
totalbase=np.maximum(sig5base,base_raw)
sig5=np.repeat(totalbase/base_raw,64)*np.sqrt(rawvar)
mu5,var5=moments(beta5,sig5)
mu5=mu5.reshape(128,64)
mu5+=P["m5"][:,None]-mu5.mean(1,keepdims=True)
mu5=np.maximum(mu5,0)
mu5=mu5.reshape(-1)
cf5=coeff(beta5,sig5)
# Pointwise dictionary directions are obtained from spatial sums of l5.
dc=l5.reshape(128,64,48,64).sum(3).mean(1)
cz=E["C3"][:,:,0,0]
gdc=dc@cz@dc.T
sd=np.sqrt(np.maximum(np.diag(gdc),1e-12))
dc=dc*(sig5base/sd)[:,None]
gdc=dc@cz@dc.T
sigdc=np.sqrt(np.maximum(np.diag(gdc),1e-12))
cfdc=coeff(P["beta5"],sigdc)
gd=tensor_gram(cfdc,cfdc,gdc/(sigdc[:,None]*sigdc[None,:]))
sel,_=select_dictionary(gd,gd,D["imp5"],16)
bw=dc[sel]; beta4=P["beta5"][sel]
bn=beta4-bw@E["m3"]
# Exact Gram matrices between the composed filter tensors.
c4pre=np.einsum("ai,ipjq,bj->apbq",bw,cin.reshape(48,64,48,64),bw,optimize=True).reshape(1024,1024)
sig4=np.sqrt(np.maximum(np.diag(c4pre),1e-12))
beta4flat=np.repeat(beta4,64)
cf4=coeff(beta4flat,sig4)
g44=tensor_gram(cf4,cf4,c4pre/(sig4[:,None]*sig4[None,:]))
m4n,_=moments(beta4flat,sig4)
crosspre=np.einsum("rip,ji->rjp",lc.reshape(8192,48,64),bw,optimize=True).reshape(8192,1024)
g54=tensor_gram(cf5,cf4,crosspre/(sig5[:,None]*sig4[None,:]))
reg=.003*np.mean(np.diag(g44))
factor=cho_factor(g44+reg*np.eye(1024),lower=True)
a5=cho_solve(factor,g54.T).T
d5=mu5-a5@m4n
latent_ratio=rawvar/(sig5*sig5)
latent_energy=sum(cf5[n]**2*latent_ratio**(n+1) for n in range(ORDER))
res=latent_energy-2*np.sum(a5*g54,axis=1)+np.sum((a5@g44)*a5,axis=1)
print("c4 dictionary",sel.tolist())
print("conv5 coefficient residual",float(np.maximum(res,0).sum()/latent_energy.sum()))
print("residual variance scale",np.quantile(totalbase/base_raw,[0,.25,.5,.75,1]))
# Weight-derived separable metric for the next spatial convolution.
center=np.arange(128)*64+36
ccpre=lc[center]@l5[center].T
c5chan=tensor_gram(cf5[:,center],cf5[:,center],
    ccpre/(sig5[center,None]*sig5[None,center]))
vv=var5.reshape(128,64)
ix=np.arange(128)
c5chan[ix,ix]+=np.maximum(vv[:,36]-np.diag(c5chan),0)
stdcenter=np.sqrt(np.maximum(np.diag(c5chan),1e-12))
stdavg=np.sqrt(vv.mean(1))
c5chan=c5chan/(stdcenter[:,None]*stdcenter[None,:])*stdavg[:,None]*stdavg[None,:]
samepre=lc.reshape(128,64,3072)@l5.reshape(128,64,3072).transpose(0,2,1)
ss=sig5.reshape(128,64)
rho=np.clip(samepre/(ss[:,:,None]*ss[:,None,:]),-1,1)
cf=cf5.reshape(ORDER,128,64)
samecov=np.zeros_like(samepre); power=np.ones_like(samepre)
for n in range(ORDER):
    power*=rho
    samecov+=cf[n,:,:,None]*cf[n,:,None,:]*power
pp=np.arange(64)
samecov[:,pp,pp]+=np.maximum(vv-samecov[:,pp,pp],0)
r5=(samecov/np.sqrt(np.maximum(vv[:,:,None]*vv[:,None,:],1e-15))).mean(0)
scale5=np.sqrt(vv/np.maximum(vv.mean(1,keepdims=True),1e-12))
np.savez("/work/bottleneck.npz",c4_w=bw.reshape(16,48,1,1),c4_b=bn,
         A5=a5,d5=d5,m4=m4n,G44=g44,m5=mu5,C5channel=c5chan,
         R5=r5,scale5=scale5,var5=var5,beta5=beta5,sigma5=sig5)
print("saved bottleneck", "A5 range",a5.min(),a5.max(),
      "mean offset range",d5.min(),d5.max())
