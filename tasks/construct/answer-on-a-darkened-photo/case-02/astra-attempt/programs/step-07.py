# WHY: Define weight-tensor algebra for the construction and build the first three compressed blocks.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.special import ndtr, gammaln
from scipy.optimize import brentq
from scipy.linalg import solve
Z=np.load("/work/source_weights.npz")
P=np.load("/work/parameter_centers.npz")
IM=np.load("/work/input_metric.npz")
ORDER=16
def phi(x): return np.exp(-.5*x*x)/np.sqrt(2*np.pi)
def moments(b,s):
    s=np.maximum(s,1e-9); t=b/s
    m=s*phi(t)+b*ndtr(t)
    v=(s*s+b*b)*ndtr(t)+b*s*phi(t)-m*m
    return m,np.maximum(v,0)
def coeff(b,s,order=ORDER):
    # Coefficients of homogeneous tensor orders; no input examples are used.
    b=np.asarray(b); s=np.maximum(np.asarray(s),1e-9); t=-b/s
    out=[s*ndtr(-t)]
    h0=np.ones_like(t); h1=t
    for n in range(2,order+1):
        if n==2: h=h0
        elif n==3: h=h1
        else:
            h=t*h1-(n-3)*h0; h0,h1=h1,h
        out.append(s*phi(t)*h*np.exp(-.5*gammaln(n+1)))
    return np.stack(out)
def sigma_from_mean(b,m):
    return np.array([brentq(lambda s:moments(bb,s)[0]-max(mm,max(bb,0)+1e-4),
                           1e-5,30) for bb,mm in zip(b,m)])
def beta_from_mean(s,m):
    return np.array([brentq(lambda b:moments(b,ss)[0]-mm,-30,30)
                     for ss,mm in zip(s,m)])
def tensor_gram(ca,cb,rho):
    rho=np.clip(rho,-1,1)
    out=np.zeros_like(rho); power=np.ones_like(rho)
    for a,b in zip(ca,cb):
        power=power*rho
        out+=a[:,None]*b[None,:]*power
    return out
def select_dictionary(cross, gram, importance, k, ridge=0.002):
    cross=cross.copy(); gram=(gram+gram.T)/2
    reg=ridge*max(np.mean(np.diag(gram)),1e-8)
    work=gram+reg*np.eye(len(gram))
    rem=cross.copy(); selected=[]; used=np.zeros(len(gram),bool)
    importance=np.maximum(importance,1e-10)
    for _ in range(k):
        diag=np.maximum(np.diag(work),1e-15)
        score=(importance[:,None]*rem*rem).sum(0)/diag
        score[used]=-np.inf
        j=int(np.argmax(score)); selected.append(j); used[j]=True
        col=work[:,j].copy(); r=rem[:,j].copy()
        rem-=r[:,None]*col[None,:]/diag[j]
        work-=col[:,None]*col[None,:]/diag[j]
    s=np.array(selected)
    a=solve(gram[np.ix_(s,s)]+reg*np.eye(k),cross[:,s].T,
            assume_a="pos").T
    return s,a
def patch_cov(c,xa,xb):
    xa=np.asarray(xa); xb=np.asarray(xb); n=c.shape[-1]
    d=xb[None,:,:]-xa[:,None,:]
    return c[:,:,d[:,:,0]%n,d[:,:,1]%n].transpose(0,2,1,3).reshape(
        c.shape[0]*len(xa),c.shape[1]*len(xb))
def projection(w,oldxy,newxy,c):
    # Least squares between filter tensors in the stated spatial metric.
    co=patch_cov(c,oldxy,oldxy); cn=patch_cov(c,newxy,newxy)
    cross=patch_cov(c,oldxy,newxy)
    reg=2e-5*np.trace(cn)/len(cn)
    f=w.reshape(len(w),-1)
    v=solve(cn+reg*np.eye(len(cn)),(f@cross).T,assume_a="pos").T
    goo=f@co@f.T; gnn=v@cn@v.T; gon=f@cross@v.T
    return v.reshape(len(w),c.shape[0],len(newxy)),goo,gnn,gon
def average_kernel(w,xy,n,stride):
    xy=np.asarray(xy); p=np.arange(0,n,stride)
    frac=np.array([np.mean((p+y>=0)&(p+y<n))*np.mean((p+x>=0)&(p+x<n))
                   for y,x in xy])
    return np.einsum("oik,k->oi",w.reshape(len(w),w.shape[1],-1),frac)
def cov_after_filters(w,xy,c,stride):
    n=c.shape[-1]; out,inc,_=w.shape
    kernel=np.zeros((out,inc,n,n))
    for j,(y,x) in enumerate(xy): kernel[:,:,y%n,x%n]+=w[:,:,j]
    f=np.fft.fft2(kernel).transpose(2,3,0,1)
    spec=np.fft.fft2(c).transpose(2,3,0,1)
    g=f@spec@f.conj().transpose(0,1,3,2)
    pre=np.fft.ifft2(g.transpose(2,3,0,1)).real
    return pre[:,:,::stride,::stride]
def coefficient_cov(pre,b,s):
    raw=np.sqrt(np.maximum(np.diag(pre[:,:,0,0]),1e-12))
    rho=np.clip(pre/(raw[:,None,None,None]*raw[None,:,None,None]),-1,1)
    cc=coeff(b,s); out=np.zeros_like(pre); power=np.ones_like(pre)
    for cn in cc:
        power*=rho
        out+=cn[:,None,None,None]*cn[None,:,None,None]*power
    _,var=moments(b,s)
    idx=np.arange(len(b)); out[idx,idx,0,0]+=np.maximum(var-out[idx,idx,0,0],0)+1e-7
    return out
def compress(w,xy,beta,sigma,mean_anchor,cin,newxy,importance,k,n,stride):
    v,goo,gnn,gon=projection(w,xy,newxy,cin)
    so=np.sqrt(np.maximum(np.diag(goo),1e-12))
    sn=np.sqrt(np.maximum(np.diag(gnn),1e-12))
    newsig=sigma*sn/so
    oldcf=coeff(beta,sigma); newcf=coeff(beta,newsig)
    gs=tensor_gram(oldcf,newcf,gon/(so[:,None]*sn[None,:]))
    gg=tensor_gram(newcf,newcf,gnn/(sn[:,None]*sn[None,:]))
    sel,a=select_dictionary(gs,gg,importance,k)
    vm=v[sel]; sigm=newsig[sel]; betam=beta[sel]
    oldmean,_=moments(beta,sigma); newmean,_=moments(beta,newsig)
    mm=mean_anchor[sel]+newmean[sel]-oldmean[sel]
    cov=coefficient_cov(cov_after_filters(vm,newxy,cin,stride),betam,sigm)
    diag=np.sum(oldcf*oldcf,axis=0)
    err=diag-2*np.sum(a*gs[:,sel],axis=1)+np.einsum("ij,jk,ik->i",a,gg[np.ix_(sel,sel)],a)
    print("selected",sel.tolist(),"tensor residual",
          float(np.dot(importance,np.maximum(err,0))/np.dot(importance,diag)))
    return vm,betam,mm,cov,a,mean_anchor-a@mm,sel,sigm
def input_cov(n=128):
    axis=np.minimum(np.arange(n),n-np.arange(n))
    d2=axis[:,None]**2+axis[None,:]**2
    c=np.zeros((3,3,n,n)); ix=0
    for direction in IM["rgbdirs"]:
        for ell in IM["lengths"]:
            if ell==0:
                spatial=np.zeros((n,n)); spatial[0,0]=1
            else: spatial=np.exp(-d2/(2*ell*ell))
            c+=IM["coef"][ix]*np.outer(direction,direction)[:,:,None,None]*spatial
            ix+=1
    return c
def grid(ys,xs): return np.array([(y,x) for y in ys for x in xs])
'''
open("/work/tensor_design.py","w").write(code)
exec(compile(code,"/work/tensor_design.py","exec"))
c=input_cov(); mu=IM["mu"]; newxy=grid(range(-1,2),range(-1,2))
saved={}
# c1: 3x5 -> 3x3, 32 -> 16.
w=Z["conv1_w"].reshape(32,3,-1)
imp=np.sum(Z["conv2_w"]**2,axis=(0,2,3))
v,bet,mm,c,a,d,sel,sig=compress(w,grid(range(-1,2),range(-2,3)),
    IM["beta"],IM["sig"],P["m1"],c,newxy,imp,16,64,2)
b=bet-v.sum(2)@mu
saved.update(c1_w=v.reshape(16,3,3,3),c1_b=b,A1=a,d1=d,m1=mm,s1=sig)
# c2: use the c1 channel reconstruction, then reduce spatial support.
w=np.einsum("oihw,ij->ojhw",Z["conv2_w"],a).reshape(64,16,-1)
beta=P["beta2"]; sig0=sigma_from_mean(beta,P["m2"])
imp=np.sum(Z["conv3_w"]**2,axis=(0,2,3))
v,bet,mm2,c2,a2,d2,sel,sig=compress(w,grid(range(-2,3),range(-1,2)),
    beta,sig0,P["m2"],c,newxy,imp,32,32,2)
b=bet-average_kernel(v,newxy,32,2)@mm
saved.update(c2_w=v.reshape(32,16,3,3),c2_b=b,A2=a2,d2=d2,m2=mm2,s2=sig)
# c3: mean-pool the dilated coefficient tensor; the pool shift is anchored
# by the folded-bias parameter centering equations.
raw=np.einsum("oihw,ij->ojhw",Z["conv3_w"],a2)
xyraw=grid([-2,0,2],[-2,0,2])
meanw=np.zeros((96,32,6,6))
for ky in range(3):
    for kx in range(3):
        for py in range(2):
            for px in range(2):
                meanw[:,:,2*ky+py,2*kx+px]+=raw[:,:,ky,kx]*.25
xyold=grid(range(-2,4),range(-2,4))
fr=raw.reshape(96,-1); fm=meanw.reshape(96,-1)
vr=np.einsum("ij,jk,ik->i",fr,patch_cov(c2,xyraw,xyraw),fr)
va=np.einsum("ij,jk,ik->i",fm,patch_cov(c2,xyold,xyold),fm)
rho=np.clip((4*va/np.maximum(vr,1e-12)-1)/3,0,1)
sig0=.85*np.sqrt(rho+.491715*(1-rho))
beta=beta_from_mean(sig0,P["m3"])
print("pool coefficient shifts range",np.min(beta-P["beta3"]),np.max(beta-P["beta3"]))
# Include the residual skip when assigning downstream tensor importance.
out4=np.zeros((96,96,3,3))
for g in range(4): out4[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
out4[np.arange(96),np.arange(96),1,1]+=1
imp=np.sum(out4*out4,axis=(0,2,3))
v,bet,mm3,c3,a3,d3,sel,sig=compress(meanw.reshape(96,32,-1),xyold,
    beta,sig0,P["m3"],c2,newxy,imp,48,16,2)
b=bet-average_kernel(v,newxy,16,2)@mm2
saved.update(c3_w=v.reshape(48,32,3,3),c3_b=b,A3=a3,d3=d3,m3=mm3,s3=sig,C3=c3)
np.savez("/work/early_blocks.npz",**saved)
print("saved first three blocks; channel-center ranges",
      [(k,float(saved[k].min()),float(saved[k].max())) for k in ["m1","m2","m3"]])
