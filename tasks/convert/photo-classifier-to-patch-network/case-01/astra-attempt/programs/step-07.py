# WHY: Contract kernel tensors into stationary Gram matrices and derive fixed compression factors.
# No image, network output, or hidden activation for a specific input is computed.
import numpy as np
from scipy.special import ndtr, ndtri
d=np.load("/work/source_weights.npz")
f=np.load("/work/algebraic_factors.npz")
s=np.load("/work/scale_factors.npz")
phi=lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)

def gram_rectify(C,b,target_sd=None):
    sd=np.sqrt(np.maximum(np.diag(C[0,0]),1e-12))
    if target_sd is not None:
        z=target_sd/sd
        C=C*np.outer(z,z)[None,None]
        sd=target_sd.copy()
    rho=np.clip(C/np.outer(sd,sd)[None,None],-1,1)
    a=b/sd; gate=ndtr(a); ph=phi(a)
    arc=(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho)/(2*np.pi)
    R=np.outer(sd,sd)[None,None]*(np.outer(gate,gate)[None,None]*rho+
       2*np.pi*np.outer(ph,ph)[None,None]*(arc-1/(2*np.pi)-rho/4))
    mean=sd*ph+b*gate
    var=(sd*sd+b*b)*gate+b*sd*ph-mean*mean
    z=np.sqrt(np.maximum(var,1e-12)/np.maximum(np.diag(R[0,0]),1e-12))
    return R*np.outer(z,z)[None,None],mean,gate

def kernel_gram(C,w,stride=1,dilation=1,residual=False):
    n=C.shape[0];co,ci,kh,kw=w.shape
    K=np.zeros((n,n,co,ci))
    for y in range(kh):
        for x in range(kw):
            K[((y-kh//2)*dilation)%n,((x-kw//2)*dilation)%n]+=w[:,:,y,x]
    if residual: K[0,0]+=np.eye(co)
    H=np.fft.fft2(K,axes=(0,1)).conj()
    S=np.fft.fft2(C,axes=(0,1))
    T=H@S@H.swapaxes(-1,-2).conj()
    R=np.fft.ifft2(T,axes=(0,1)).real
    return R[::stride,::stride].copy()

def grouped4():
    w=np.zeros((96,96,3,3))
    for g in range(4):
        w[g*24:(g+1)*24,g*24:(g+1)*24]=d["conv4_w"][g*24:(g+1)*24]
    return w

n=128
freq=np.fft.fftfreq(n)
rad=freq[:,None]**2+freq[None,:]**2
modes=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
modes/=np.linalg.norm(modes,axis=1)[:,None]
lengths=[0,.6,1.2,2.5,5.,10.,32.,1e6]
S=np.zeros((n,n,3,3))
coef=s["cov_coeff"].reshape(3,8)
for j,mode in enumerate(modes):
    for k,ell in enumerate(lengths):
        spec=np.exp(-2*np.pi**2*ell**2*rad)
        spec*=n*n/spec.sum()
        S+=coef[j,k]*spec[:,:,None,None]*np.outer(mode,mode)[None,None]
C=np.fft.ifft2(S,axes=(0,1)).real
out={}
C=kernel_gram(C,d["conv1_w"],stride=2)
C,_,_=gram_rectify(C,f["beta1"],s["s1"])
print("Gram stage 1",C.shape, "trace",np.trace(C[0,0]))
C=kernel_gram(C,d["conv2_w"],stride=2)
C,_,gate2=gram_rectify(C,f["beta2"],s["s2"])
out["C2"]=C[0,0];out["gate2"]=gate2
print("Gram stage 2",C.shape,"trace",np.trace(C[0,0]))
C=kernel_gram(C,d["conv3_w"],dilation=2)
# Linear 2x2 pooling operator, followed by the stated shifted-hinge surrogate.
Cp=np.zeros_like(C)
for y1,x1 in [(0,0),(0,1),(1,0),(1,1)]:
    for y2,x2 in [(0,0),(0,1),(1,0),(1,1)]:
        Cp+=np.roll(C,(y1-y2,x1-x2),axis=(0,1))/16
C=Cp[::2,::2].copy()
del Cp
C,_,gate3=gram_rectify(C,s["b3"],s["s3"])
out["C3"]=C[0,0];out["gate3"]=gate3
print("Gram stage 3",C.shape,"trace",np.trace(C[0,0]))
C=kernel_gram(C,grouped4(),residual=True)
C,_,gate4=gram_rectify(C,s["b4"],s["s4"])
out["C4"]=C[0,0];out["gate4"]=gate4
print("Gram stage 4",C.shape,"trace",np.trace(C[0,0]))
C=kernel_gram(C,d["conv5_w"])
C,_,gate5=gram_rectify(C,f["beta5"],s["s5"])
out["C5"]=C[0,0];out["gate5"]=gate5
print("Gram stage 5",C.shape,"trace",np.trace(C[0,0]))
C5=C
C6pre=kernel_gram(C5,d["conv6_w"])
w6=d["conv6_w"][:,:,:,0]
terms={}
for k in range(7):
    for l in range(7):
        terms[k,l]=w6[:,:,k]@C5[(k-l)%16,0]@w6[:,:,l].T
means=[]; gates=[]; point_cov=[]; H=[]; raw_sd=[]
for p in range(8):
    valid=[k for k in range(7) if 0<=p+k-3<8]
    K=w6[:,:,valid].sum(2)
    b=K@f["mu5"]+d["conv6_b"]
    cp=sum(terms[k,l] for k in valid for l in valid)
    cp=(cp+cp.T)/2
    R,mu,ga=gram_rectify(cp[None,None],b)
    means.append(mu);gates.append(ga);point_cov.append(R[0,0])
    H.append(ga[:,None]*K)
    raw_sd.append(np.sqrt(np.maximum(np.diag(cp),1e-12)))
means=np.array(means);gates=np.array(gates);raw_sd=np.array(raw_sd)
mu6=means.mean(0);gate6=gates.mean(0)
Cpoint=np.mean(point_cov,axis=0)+(means-mu6).T@(means-mu6)/8
s6=np.sqrt(np.mean(raw_sd**2,axis=0))
b6eq=ndtri(np.clip(gate6,1e-5,1-1e-5))*s6
C6stat,_,_=gram_rectify(C6pre,b6eq,s6)
r=np.sqrt(np.maximum(np.diag(Cpoint),1e-12)/np.maximum(np.diag(C6stat[0,0]),1e-12))
C6stat*=np.outer(r,r)[None,None]
Cg=np.zeros((128,128))
for dy in range(-7,8):
    for dx in range(-7,8):
        Cg+=(8-abs(dy))*(8-abs(dx))/4096*C6stat[dy%16,dx%16]
within=(Cpoint-Cg)
within=(within+within.T)/2
ev,U=np.linalg.eigh(within)
within=(U*np.maximum(ev,0))@U.T
shift=within@d["attn_q"]
mu6att=mu6+shift
out.update(mu6=mu6,mu6att=mu6att,s6=s6,b6eq=b6eq,gate6=gate6,
           A6eff=np.mean(H,axis=0)/gate6[:,None],C6=Cpoint,Cg=Cg,within6=within,
           attention_shift=shift)
print("last scale percentiles",np.round(np.percentile(s6,[0,25,50,75,100]),3))
print("last centering percentiles",np.round(np.percentile(mu6,[0,25,50,75,100]),3))
print("attention correction percentiles",np.round(np.percentile(shift,[0,25,50,75,100]),3))
print("attention quadratic scale",float(d["attn_q"]@within@d["attn_q"]))
print("gate means",*[float(out[f"gate{i}"].mean()) for i in range(2,7)])
np.savez("/work/gram_factors.npz",**out)
