# WHY: Implement the pooled, padding-aware weight-tensor objective and check its derivatives.
# All targets are contractions of the supplied parameters and derived coefficient tensors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from tensor_compress import S,F,V,FT,L,CT,E,eig,DIM,coeff
SG=np.load("/work/spatial_geometry.npz")
OFF=SG["offset"].copy()
RP=SG["R"].copy()
budget=np.maximum(1-np.mean(OFF**2,axis=0),.5)
RP*=np.sqrt(budget)[None,:,None,None]*np.sqrt(budget)[None,None,None,:]
T=E[:,:DIM].T/np.sqrt(eig[:DIM])[:,None]
HP=np.einsum("piql,al->piqa",RP,T,optimize=True)
GP=np.einsum("ai,piqb->paqb",T,HP,optimize=True)
MP=OFF@T.T
SP=np.sqrt(np.array([np.diag(RP[p,:,p,:]) for p in range(8)]))
GA=S["bn6_gamma"].astype(float)
BE=S["bn6_beta"].astype(float)
N=8
RIDGE=.0005
TC=coeff((BE[None,:]/GA[None,:]+OFF)/SP)[0]*SP[None,:,:]*GA[None,None,:]
RN=RP.reshape(1024,1024)/(SP.ravel()[:,None]*SP.ravel()[None,:])
FF=(FT.T@FT)
FFP=np.tile(FF,(8,8))/64
CONST_DEG=[]
pp=np.ones_like(RN)
for n in range(1,N+1):
    pp=pp*RN
    cn=TC[n].ravel()
    CONST_DEG.append(np.sum(FFP*(cn[:,None]*cn[None,:])*pp))
CONST=sum(CONST_DEG)
def unpack(x):
    zr=x[:24*DIM].reshape(24,DIM)
    nr=np.maximum(np.linalg.norm(zr,axis=1,keepdims=True),1e-12)
    return zr/nr,x[24*DIM:],nr
def evaluate(x,details=False):
    z,t,norm=unpack(x)
    cr=np.einsum("piqa,ja->piqj",HP,z,optimize=True).reshape(1024,192)
    dr=np.einsum("ja,paqb,kb->pjqk",z,GP,z,optimize=True).reshape(192,192)
    sig=np.sqrt(np.maximum(np.diag(dr),1e-12)).reshape(8,24)
    mu=t[None,:]+MP@z.T
    cn,cd=coeff(mu/sig)
    cs=cn*sig[None,:,:]
    dc_mu=cd
    dc_sig=cn-(mu/sig)[None,:,:]*cd
    sf=sig.ravel()
    c=cr/(SP.ravel()[:,None]*sf[None,:])
    d=dr/(sf[:,None]*sf[None,:])
    cps=[np.ones_like(c)]; dps=[np.ones_like(d)]
    kt=np.zeros((1024,192)); ks=np.zeros((192,192))
    for n in range(1,N+1):
        cps.append(cps[-1]*c);dps.append(dps[-1]*d)
        st=TC[n].ravel(); sc=cs[n].ravel()
        kt+=(st[:,None]*sc[None,:])*cps[n]
        ks+=(sc[:,None]*sc[None,:])*dps[n]
    kts=kt.reshape(8,128,8,24).sum((0,2))/64
    kss=ks.reshape(8,24,8,24).sum((0,2))/64
    fac=cho_factor(kss+RIDGE*np.eye(24),lower=True)
    rhs=FT@kts
    b=cho_solve(fac,rhs.T).T
    loss=CONST-np.sum(rhs*b)
    bb=np.tile(b.T@b,(8,8))/64
    fb=np.tile(FT.T@b,(8,8))/64
    gc=np.zeros_like(c);gd=np.zeros_like(d)
    gm=np.zeros(192);gs=np.zeros(192)
    errors=[]
    for n in range(1,N+1):
        st=TC[n].ravel();sc=cs[n].ravel()
        a=bb*(sc[:,None]*sc[None,:])
        h=fb*(st[:,None]*sc[None,:])
        gc-=2*n*h*cps[n-1]
        gd+=n*a*dps[n-1]
        gcoeff=2*((bb*dps[n])@sc-np.sum(fb*st[:,None]*cps[n],axis=0))
        gm+=gcoeff*dc_mu[n].ravel()
        gs+=gcoeff*dc_sig[n].ravel()
        if details:errors.append(float(CONST_DEG[n-1]+np.sum(a*dps[n])-2*np.sum(h*cps[n])))
    gs-=np.sum(gc*c,axis=0)/sf
    gs-=2*np.sum(gd*d,axis=1)/sf
    gcr=gc/(SP.ravel()[:,None]*sf[None,:])
    gdr=gd/(sf[:,None]*sf[None,:])
    gz=np.einsum("piqj,piqa->ja",gcr.reshape(8,128,8,24),HP,optimize=True)
    gz+=2*np.einsum("pjqk,paqb,kb->ja",gdr.reshape(8,24,8,24),GP,z,optimize=True)
    for p in range(8):
        gz+=(gs.reshape(8,24)[p]/sig[p])[:,None]*(z@GP[p,:,p,:])
    gm=gm.reshape(8,24)
    gz+=gm.T@MP
    gt=gm.sum(0)
    gz=(gz-z*np.sum(z*gz,axis=1,keepdims=True))/norm
    if details:
        br=cho_solve(fac,(F@kts).T).T
        return float(loss),errors,br,z,t,cs,kss
    return float(loss),np.r_[gz.ravel(),gt]
def save(x,path):
    loss,es,b,z,t,cs,kss=evaluate(x,True)
    a=z@T
    cw=(a@V).reshape(24,128,7,1)
    off=(S["conv6_b"].astype(float)-S["bn6_mean"])/np.sqrt(S["bn6_var"]+1e-5)
    cb=a@off+t
    bf=S["fc1_b"].astype(float)+F@TC[0].mean(0)-b@cs[0].mean(0)
    np.savez(path,conv6_w=cw.astype(np.float64),conv6_b=cb.astype(np.float64),
             fc1_w=b.astype(np.float64),fc1_b=bf.astype(np.float64))
    return dict(loss=loss,degrees=es,fc_norm=float(np.linalg.norm(b)),
                mixing_norm=float(np.linalg.norm(a)),
                threshold_range=[float(t.min()),float(t.max())],
                kernel_eig_min=float(np.linalg.eigvalsh(kss).min()))
'''
open("/work/pooled_compress.py","w").write(code)
import sys,time
sys.path.insert(0,"/work")
exec(code)
x=np.load("/work/best_tensor.npy")
tic=time.time()
loss,grad=evaluate(x)
rng=np.random.default_rng(118)
idx=np.r_[rng.choice(24*DIM,8,replace=False),24*DIM+np.array([0,4,11,20])]
errors=[]
for j in idx:
    xp=x.copy();xm=x.copy();xp[j]+=1e-5;xm[j]-=1e-5
    fd=(evaluate(xp)[0]-evaluate(xm)[0])/(2e-5)
    errors.append(abs(fd-grad[j]))
print("Pooled gradient max discrepancy",max(errors))
print("Pooled tensor target energies",CONST_DEG)
print("Current parameter initialization error",evaluate(x,True)[:2])
print("Seconds",time.time()-tic)
