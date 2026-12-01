# WHY: Refine the analytic attention correction using only weight-derived spatial
# covariance matrices. This subtracts the covariance of the spatial mean; it does
# not evaluate attention or any network on a particular input.
import numpy as np
from scipy.special import ndtr,factorial
import sys
sys.path.insert(0,"/work")
from moment_helpers import rect_mom,cov_rect
w=np.load("/work/source_weights.npz")
c=np.load("/work/centering.npz")
f=dict(np.load("/work/folding.npz"))
met=np.load("/work/input_metric.npz")
def ck(V,b,order=20):
    s=np.sqrt(np.maximum(np.diag(V[0,0]),1e-20))
    a=b/s; mean,var,p=rect_mom(b,s)
    ph=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    coeff=[s*p]; h0=np.ones_like(a); h1=-a
    for j in range(2,order+1):
        if j==2:h=h0
        elif j==3:h=h1
        else:
            h2=(-a)*h1-(j-3)*h0;h0,h1=h1,h2;h=h2
        coeff.append(s*ph*h/np.sqrt(float(factorial(j))))
    coeff=np.array(coeff)
    coeff[1:]*=np.sqrt(np.maximum(var-coeff[0]**2,0)/np.maximum((coeff[1:]**2).sum(0),1e-20))
    R=np.clip(V/np.outer(s,s),-1,1); power=R.copy(); out=np.zeros_like(R)
    for co in coeff:out+=power*np.outer(co,co);power*=R
    return out
def convcov(V,K,stride=1,dil=1,res=False):
    n=V.shape[0];co,ci,kh,kw=K.shape
    pad=np.zeros((n,n,co,ci))
    for y in range(kh):
        for x in range(kw):pad[((y-kh//2)*dil)%n,((x-kw//2)*dil)%n]+=K[:,:,y,x]
    if res:pad[0,0]+=np.eye(co)
    A=np.fft.ifft2(pad,axes=(0,1))*n*n
    S=np.fft.fft2(V,axes=(0,1))
    U=np.fft.ifft2((A@S)@A.conj().swapaxes(-1,-2),axes=(0,1)).real
    return U[::stride,::stride].copy()
def renorm(V,s):
    d=np.sqrt(np.maximum(np.diag(V[0,0]),1e-20))
    return V*np.outer(s/d,s/d)
n=128
a=np.arange(n); a=np.where(a<=n//2,a,a-n)
C=np.zeros((n,n,3,3)); k=0
for col in met["colors"]:
    for ell in met["lengths"]:
        if ell==0:
            R=np.zeros((n,n));R[0,0]=1
        else:
            R=sum(np.exp(-((a[:,None]+sy)**2+(a[None,:]+sx)**2)/(2*ell*ell))
                  for sy in [-n,0,n] for sx in [-n,0,n])
            R/=R[0,0]
        C+=met["coef"][k]*R[:,:,None,None]*np.outer(col,col);k+=1
C=ck(renorm(convcov(C,w["conv1_w"],stride=2),f["s1"]),c["beta1"])
C=ck(renorm(convcov(C,w["conv2_w"],stride=2),f["s2"]),c["beta2"])
V=convcov(C,w["conv3_w"],dil=2);del C
A=sum(np.roll(V,(y1-y2,x1-x2),(0,1))/16
      for y1 in range(2) for x1 in range(2) for y2 in range(2) for x2 in range(2))
av=np.sqrt(np.maximum(np.diag(A[0,0])/np.diag(V[0,0]),1e-6))
rho=np.clip((4*av*av-1)/3,0,.99)
shift=1.029375373*np.sqrt(1-rho)
d=f["s3"]/np.sqrt(np.diag(V[0,0]))
C=ck((A*np.outer(d,d))[::2,::2].copy(),c["beta3"]+shift*f["s3"])
del V,A
K4=np.zeros((96,96,3,3))
for g in range(4):K4[24*g:24*g+24,24*g:24*g+24]=w["conv4_w"][24*g:24*g+24]
C=ck(renorm(convcov(C,K4,res=True),f["s4"]),c["mu3"]+c["beta4"])
C5=ck(renorm(convcov(C,w["conv5_w"]),f["s5"]),c["beta5"])
del C
np.save("/work/metric_layer5.npy",C5)
K=w["conv6_w"][:,:,:,0]
posmean=[];posvar=[];prevar=[]
for pos in range(8):
    valid=[k for k in range(7) if 0<=pos+k-3<8]
    b=w["conv6_b"]+K[:,:,valid].sum(2)@c["mu5"]
    V=sum(K[:,:,a]@C5[(a-bb)%len(C5),0]@K[:,:,bb].T for a in valid for bb in valid)
    vv=np.maximum(np.diag(V),1e-12)
    mm,rr,pp=rect_mom(b,np.sqrt(vv))
    posmean.append(mm);posvar.append(rr);prevar.append(vv)
Vstat=renorm(convcov(C5,w["conv6_w"]),np.sqrt(np.mean(prevar,axis=0)))
Cstat=ck(Vstat,c["beta6"]);del Vstat
d=np.sqrt(np.mean(posvar,axis=0)/np.diag(Cstat[0,0]))
Cstat*=np.outer(d,d)
Cbar=np.zeros((128,128))
for dy in range(-7,8):
    for dx in range(-7,8):
        Cbar+=(8-abs(dy))*(8-abs(dx))*Cstat[dy%len(Cstat),dx%len(Cstat)]/4096
Cwithin=Cstat[0,0]-Cbar+np.cov(np.array(posmean),rowvar=False,bias=True)
Cwithin=(Cwithin+Cwithin.T)/2
val,vec=np.linalg.eigh(Cwithin)
print("within-image metric eigenvalue range",val[0],val[-1])
Cwithin=(vec*np.maximum(val,0))@vec.T
q=w["attn_q"]
shift=Cwithin@q
f["gcenter"]=f["mu6"]+shift
f["Cwithin"]=Cwithin
f["Cbar"]=Cbar
print("attention score standard deviation",np.sqrt(q@Cwithin@q))
print("refined attention shift",np.round(np.quantile(shift,[0,.1,.5,.9,1]),4))
print("center range",np.quantile(f["gcenter"],[0,.1,.5,.9,1]))
np.savez("/work/folding.npz",**f)
