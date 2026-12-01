# WHY: Refine the weight-derived analytic centering/scaling model using covariance
# identities. This propagates coefficient/covariance tensors, never an image or
# a specific input's activations, and uses no EXECUTE results.
import numpy as np, math
from scipy.optimize import lsq_linear, brentq
from scipy.special import ndtr, eval_hermitenorm
w=np.load("/work/source_weights.npz")
f={k:np.array(v) for k,v in np.load("/work/folding.npz").items()}
def moments(mu,s):
    a=mu/s; ph=np.exp(-a*a/2)/np.sqrt(2*np.pi); d=ndtr(a)
    m=s*ph+mu*d
    var=(s*s+mu*mu)*d+mu*s*ph-m*m
    return m,d,np.maximum(var,0)
def relucov(C,mu,s):
    rho=np.clip(C/(s[:,None,None,None]*s[None,:,None,None]),-1,1)
    _,d,var=moments(mu,s)
    result=C*d[:,None,None,None]*d[None,:,None,None]
    power=rho.copy()
    eta=mu/s; ph=np.exp(-eta*eta/2)/np.sqrt(2*np.pi)
    used=(s*d)**2
    for n in range(2,25):
        power*=rho
        a=s*ph*eval_hermitenorm(n-2,-eta)/math.sqrt(math.factorial(n))
        result+=a[:,None,None,None]*a[None,:,None,None]*power
        used+=a*a
    ii=np.arange(len(s))
    result[ii,ii,0,0]+=np.maximum(var-used,0)
    return result
# Infer an input mean direction only from first-layer weights and biases.
dc1=w["conv1_w"].sum((2,3))
rgbmean=np.linalg.lstsq(dc1,-w["conv1_b"],rcond=None)[0]
mu1=dc1@rgbmean+w["conv1_b"]
s1=np.array([brentq(lambda s:moments(u,s)[0]-max(m,u+1e-5),1e-6,20)
             for u,m in zip(mu1,f["m1"])])
color=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
color/=np.linalg.norm(color,axis=1)[:,None]
lengths=[0.,.7,1.5,3.,6.,np.inf]
yx=np.array([(y,x) for y in range(3) for x in range(5)])
dist=((yx[:,None]-yx[None,:])**2).sum(-1)
F=w["conv1_w"].reshape(32,45)
bases=[]
for length in lengths:
    spatial=np.eye(15) if length==0 else (np.ones((15,15)) if np.isinf(length) else np.exp(-dist/(2*length**2)))
    for c in color:
        bases.append(np.kron(np.outer(c,c),spatial))
A=np.array([np.einsum("oi,ij,oj->o",F,B,F) for B in bases]).T
lam=.015*np.linalg.norm(A)/np.sqrt(A.shape[1])
prior=np.array([[.03,.008,.008],[.06,.01,.01],[.12,.015,.015],
                [.30,.02,.02],[.60,.025,.025],[1.2,.03,.03]]).reshape(-1)
alpha=lsq_linear(np.vstack((A,lam*np.eye(18))),np.r_[s1*s1,lam*prior],
                 bounds=(0,np.inf),tol=1e-12).x
print("input mean direction",np.round(rgbmean,4))
print("covariance coefficients, length x color",np.round(alpha.reshape(6,3),4))
print("relative quadratic-weight residual",round(np.linalg.norm(A@alpha-s1*s1)/np.linalg.norm(s1*s1),4))
n=64
dy=np.minimum(np.arange(n),n-np.arange(n))
d2=dy[:,None]**2+dy[None,:]**2
C=np.zeros((3,3,n,n))
for j,length in enumerate(lengths):
    S=(d2==0).astype(float) if length==0 else (np.ones_like(d2,dtype=float) if np.isinf(length) else np.exp(-d2/(2*length**2)))
    for k,c in enumerate(color):
        C+=alpha[3*j+k]*np.outer(c,c)[:,:,None,None]*S
covs={}
def linear_cov(C,K,stride=1,dilation=1,pool=False):
    n=C.shape[-1]
    ni=K.shape[1]; no=K.shape[0]
    pad=np.zeros((no,ni,n,n))
    kh,kw=K.shape[2:]
    for y in range(kh):
     for x in range(kw):
      pad[:,:,(-(y-kh//2)*dilation)%n,(-(x-kw//2)*dilation)%n]+=K[:,:,y,x]
    H=np.fft.rfft2(pad,axes=(-2,-1)).transpose(2,3,0,1)
    S=np.fft.rfft2(C,axes=(-2,-1)).transpose(2,3,0,1)
    Z=H@S@H.conj().swapaxes(-1,-2)
    out=np.fft.irfft2(Z.transpose(2,3,0,1),s=(n,n),axes=(-2,-1))
    if pool:
        # Covariance of a 2x2 average, followed by downsampling.
        avg=np.zeros_like(out)
        for y1 in range(2):
         for x1 in range(2):
          for y2 in range(2):
           for x2 in range(2):
            avg+=np.roll(out,(y1-y2,x1-x2),axis=(-2,-1))/16
        out=avg
    return out[:,:,::stride,::stride]
for l in range(1,7):
    if l==1: K=w["conv1_w"]; stride=2; dilation=1; pool=False; mu=mu1; sig=s1
    elif l==2: K=w["conv2_w"]; stride=2; dilation=1; pool=False; mu=f["mu2"]; sig=f["sig2"]
    elif l==3: K=w["conv3_w"]; stride=2; dilation=2; pool=True; mu=f["mu3"]; sig=f["sig3"]
    else: K=f[f"K{l}"]; stride=1; dilation=1; pool=False; mu=f[f"mu{l}"]; sig=f[f"sig{l}"]
    Cz=linear_cov(C,K,stride,dilation,pool)
    raw=np.sqrt(np.maximum(np.diag(Cz[:,:,0,0]),1e-12))
    scale=sig/raw
    Cz*=scale[:,None,None,None]*scale[None,:,None,None]
    C=relucov(Cz,mu,sig)
    covs[f"cov{l}"]=C
    if l==1: covs["sig1"]=s1; covs["mu1"]=mu1
    print("covariance layer",l,"grid",C.shape[-1],"raw sigma",round(raw.mean(),3),
          "relative mean-field variance",round(np.trace(C.mean((2,3)))/np.trace(C[:,:,0,0]),3))
# First-order softmax pooling tilt and its Gaussian covariance correction.
C0=C[:,:,0,0]; Cmean=C.mean((2,3)); q=w["attn_q"]
gmean=f["m6"]+(C0-Cmean)@q
D=C-Cmean[:,:,None,None]
extra=np.zeros((128,128))
for y in range(8):
 for x in range(8):
    A=D[:,:,y,x]
    extra+=(q@A@q)*A+np.outer(A@q,q@A)
extra/=64
Cg=(Cmean+extra); Cg=(Cg+Cg.T)/2
ev,U=np.linalg.eigh(Cg); Cg=(U*np.maximum(ev,1e-10))@U.T
mu7=w["fc1_w"]@gmean+w["fc1_b"]
sig7=np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",w["fc1_w"],Cg,w["fc1_w"]),1e-8))
m7,d7,v7=moments(mu7,sig7)
f["mu7"]=mu7; f["sig7"]=sig7; f["d7"]=d7
f["mean7"]=m7; f["m7"]=m7; f["rstd7"]=np.sqrt(np.maximum(v7-(d7*sig7)**2,0))
f["gmean"]=gmean
covs["Cg"]=Cg
covs["rgbmean"]=rgbmean; covs["alpha"]=alpha; covs["lengths"]=np.array(lengths); covs["color"]=color
# Recompute downstream coefficient norms with the refined analytic head slopes.
contrast=np.eye(8)-np.ones((8,8))/8
B=np.tile((contrast@w["fc2_w"]*d7[None,:])@w["fc1_w"],(64,1,1))/64
for l in range(6,1,-1):
    f[f"S{l}"]=B.sum(0)
    K=f[f"K{l}"]; kh,kw=K.shape[2:]
    prev=np.zeros((64,8,K.shape[1]))
    for y in range(8):
     for x in range(8):
      mat=B[8*y+x]*f[f"d{l}"][None,:]
      for iy in range(kh):
       for ix in range(kw):
        yy=y+iy-kh//2; xx=x+ix-kw//2
        if 0<=yy<8 and 0<=xx<8: prev[8*yy+xx]+=mat@K[:,:,iy,ix]
    B=prev
f["S1"]=B.sum(0); f["S7"]=contrast@w["fc2_w"]
all_units=[]
for l in range(2,8):
    f[f"importance{l}"]=np.linalg.norm(f[f"S{l}"],axis=0)*f[f"rstd{l}"]
    all_units.extend((float(v),l,i) for i,v in enumerate(f[f"importance{l}"]))
all_units.sort(reverse=True)
f["selected"]=np.array([(l,i) for _,l,i in all_units[:114]],dtype=np.int64)
f["head_constant"]=contrast@(w["fc2_w"]@m7+w["fc2_b"])
print("head proxy sigma",np.round([sig7.min(),sig7.mean(),sig7.max()],3))
print("head constant coefficients",np.round(f["head_constant"],3))
print("selected counts",{l:int((f["selected"][:,0]==l).sum()) for l in range(2,8)})
np.savez("/work/folding.npz",**f)
np.savez("/work/covariances.npz",**covs)
