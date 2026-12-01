# WHY: Derive folding coefficients from bias-implied normalization scales and
# analytic covariance kernels on weights. No concrete input or neural activation
# is evaluated; all normalization targets come from supplied parameter vectors.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.special import factorial
w=np.load("/work/source_weights.npz")
c=np.load("/work/centering.npz")
met=np.load("/work/input_metric.npz")
rt2pi=np.sqrt(2*np.pi)
def rect_mom(b,s):
    a=b/np.maximum(s,1e-15); p=ndtr(a); ph=np.exp(-a*a/2)/rt2pi
    mean=s*ph+b*p
    var=(s*s+b*b)*p+b*s*ph-mean*mean
    return mean,np.maximum(var,0),p
def inv_scale(b,mean):
    return np.array([brentq(lambda s:rect_mom(bb,s)[0]-mm,1e-8,20)
                     for bb,mm in zip(np.asarray(b),np.asarray(mean))])
def cov_rect(V,b,order=20):
    # Hermite expansion of the Gaussian rectifier covariance kernel.
    s=np.sqrt(np.maximum(np.diagonal(V[0,0] if V.ndim==4 else V),1e-20))
    a=b/s
    mean,var,p=rect_mom(b,s)
    ph=np.exp(-a*a/2)/rt2pi
    coeff=[s*p]
    h0=np.ones_like(a); h1=-a
    for n in range(2,order+1):
        if n==2:h=h0
        elif n==3:h=h1
        else:
            h2=(-a)*h1-(n-3)*h0; h0,h1=h1,h2; h=h2
        coeff.append(s*ph*h/np.sqrt(float(factorial(n))))
    coeff=np.array(coeff)
    # Match exact marginal variance while retaining a PSD kernel expansion.
    tail=(coeff[1:]**2).sum(0)
    coeff[1:]*=np.sqrt(np.maximum(var-coeff[0]**2,0)/np.maximum(tail,1e-20))
    R=np.clip(V/np.outer(s,s),-1,1)
    power=R.copy(); out=np.zeros_like(R)
    for co in coeff:
        out+=power*np.outer(co,co)
        power*=R
    return out
def renorm(V,s):
    d=np.sqrt(np.maximum(np.diag(V[0,0]),1e-20))
    return V*np.outer(s/d,s/d)
def conv_cov(V,K,stride=1,dilation=1,residual=False):
    n=V.shape[0]; co,ci,kh,kw=K.shape
    pad=np.zeros((n,n,co,ci))
    for y in range(kh):
        for x in range(kw):
            pad[((y-kh//2)*dilation)%n,((x-kw//2)*dilation)%n]+=K[:,:,y,x]
    if residual:pad[0,0]+=np.eye(co)
    A=np.fft.ifft2(pad,axes=(0,1))*n*n
    S=np.fft.fft2(V,axes=(0,1))
    T=(A@S)@np.swapaxes(A.conj(),-1,-2)
    del A,S
    U=np.fft.ifft2(T,axes=(0,1)).real
    return U[::stride,::stride].copy()
# Periodized version of the weight-derived stationary input metric.
n=128
d=np.minimum(np.arange(n),n-np.arange(n))
d2=d[:,None]**2+d[None,:]**2
Cin=np.zeros((n,n,3,3)); j=0
for col in met["colors"]:
    for ell in met["lengths"]:
        if ell==0:
            R=np.zeros((n,n)); R[0,0]=1
        else:
            R=np.zeros((n,n))
            coord=np.arange(n)
            signed=np.where(coord<=n//2,coord,coord-n)
            for sy in [-n,0,n]:
                for sx in [-n,0,n]:
                    R+=np.exp(-((signed[:,None]+sy)**2+(signed[None,:]+sx)**2)/(2*ell*ell))
            R/=R[0,0]
        Cin+=met["coef"][j]*R[:,:,None,None]*np.outer(col,col)
        j+=1
s1=inv_scale(c["beta1"],c["mu1"])
V1=renorm(conv_cov(Cin,w["conv1_w"],stride=2),s1)
del Cin
C1=cov_rect(V1,c["beta1"]); del V1
s2=inv_scale(c["beta2"],c["mu2"])
V2=renorm(conv_cov(C1,w["conv2_w"],stride=2),s2)
del C1
C2=cov_rect(V2,c["beta2"]); del V2
V3=conv_cov(C2,w["conv3_w"],dilation=2); del C2
Vavg=np.zeros_like(V3)
for y1 in range(2):
    for x1 in range(2):
        for y2 in range(2):
            for x2 in range(2):
                Vavg+=np.roll(V3,shift=(y1-y2,x1-x2),axis=(0,1))/16
av=np.sqrt(np.maximum(np.diag(Vavg[0,0])/np.diag(V3[0,0]),1e-6))
rho=np.clip((4*av*av-1)/3,0,.99)
shift=1.029375373*np.sqrt(1-rho)
s3=np.array([brentq(lambda s:rect_mom(bb+hh*s,aa*s)[0]-mm,1e-8,20)
             for bb,hh,aa,mm in zip(c["beta3"],shift,av,c["mu3"])])
Vavg=Vavg*np.outer(s3/np.sqrt(np.diag(V3[0,0])),s3/np.sqrt(np.diag(V3[0,0])))
del V3
bpool=c["beta3"]+shift*s3
D3=ndtr(bpool/(av*s3))
C3=cov_rect(Vavg[::2,::2].copy(),bpool); del Vavg
K4=np.zeros((96,96,3,3))
for g in range(4):K4[24*g:24*g+24,24*g:24*g+24]=w["conv4_w"][24*g:24*g+24]
b4=c["mu3"]+c["beta4"]
s4=inv_scale(b4,c["mu4"])
V4=renorm(conv_cov(C3,K4,residual=True),s4); del C3
D4=ndtr(b4/s4)
C4=cov_rect(V4,b4); del V4
s5=inv_scale(c["beta5"],c["mu5"])
V5=renorm(conv_cov(C4,w["conv5_w"]),s5); del C4
D5=ndtr(c["beta5"]/s5)
C5=cov_rect(V5,c["beta5"]); del V5
# Final layer: exact position-dependent kernel masks, applied to this weight metric.
K6=w["conv6_w"][:,:,:,0]
means=[]; covs=[]; J6=np.zeros((128,128)); sd6=[]; gates6=[]
for pos in range(8):
    valid=[k for k in range(7) if 0<=pos+k-3<8]
    B=w["conv6_b"]+K6[:,:,valid].sum(2)@c["mu5"]
    V=np.zeros((128,128))
    for a in valid:
        for b in valid:
            V+=K6[:,:,a]@C5[(a-b)%C5.shape[0],0]@K6[:,:,b].T
    V=(V+V.T)/2
    s=np.sqrt(np.maximum(np.diag(V),1e-12))
    mm,vv,pp=rect_mom(B,s)
    means.append(mm); sd6.append(s); gates6.append(pp)
    covs.append(cov_rect(V,B))
    J6+=pp[:,None]*K6[:,:,valid].sum(2)/8
means=np.array(means)
mu6=means.mean(0)
C6=np.mean(covs,axis=0)+np.cov(means,rowvar=False,bias=True)
attshift=C6@w["attn_q"]
gcenter=mu6+attshift
J3=D3[:,None]*c["S3"]
J4=D4[:,None]*(np.eye(96)+c["S4"])
J5=D5[:,None]*c["S5"]
J=J6@J5@J4@J3
for name,a in [("s1",s1),("s2",s2),("s3",s3),("s4",s4),("s5",s5),
               ("pool rho",rho),("D3",D3),("D4",D4),("D5",D5),
               ("s6",np.array(sd6)),("D6",np.array(gates6)),
               ("mu6",mu6),("attention shift",attshift)]:
    print(name,np.round(np.quantile(a,[0,.1,.5,.9,1]),4))
print("pooled-map norm",np.linalg.norm(J),"center range",gcenter.min(),gcenter.max())
np.savez("/work/folding.npz",s1=s1,s2=s2,s3=s3,s4=s4,s5=s5,D3=D3,D4=D4,D5=D5,
         J3=J3,J4=J4,J5=J5,J6=J6,J=J,mu6=mu6,gcenter=gcenter,C6=C6)
# Save reusable scalar/kernel formulas without any network-evaluation routine.
open("/work/moment_helpers.py","w").write('''import numpy as np
from scipy.special import ndtr, factorial
from scipy.optimize import brentq
def rect_mom(b,s):
    a=b/np.maximum(s,1e-15); p=ndtr(a); ph=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    mean=s*ph+b*p
    var=(s*s+b*b)*p+b*s*ph-mean*mean
    return mean,np.maximum(var,0),p
def cov_rect(V,b,order=20):
    s=np.sqrt(np.maximum(np.diag(V),1e-20)); a=b/s
    mean,var,p=rect_mom(b,s); ph=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    coeff=[s*p]; h0=np.ones_like(a); h1=-a
    for n in range(2,order+1):
        if n==2:h=h0
        elif n==3:h=h1
        else:
            h2=(-a)*h1-(n-3)*h0; h0,h1=h1,h2; h=h2
        coeff.append(s*ph*h/np.sqrt(float(factorial(n))))
    coeff=np.array(coeff); tail=(coeff[1:]**2).sum(0)
    coeff[1:]*=np.sqrt(np.maximum(var-coeff[0]**2,0)/np.maximum(tail,1e-20))
    R=np.clip(V/np.outer(s,s),-1,1); power=R.copy(); out=np.zeros_like(R)
    for co in coeff:
        out+=power*np.outer(co,co); power*=R
    return out
''')
