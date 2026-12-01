# WHY: Fit a low-dimensional covariance model to weight-only norm balance, not to examples, activations, or outputs.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].reshape(32,3,15)
n2=np.sqrt(np.sum(D["conv2_w"]**2,axis=(0,2,3)))
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel=np.flatnonzero(abs(pos[:,1])<=1)
N=128
om=2*np.pi*np.fft.fftfreq(N)
oy,ox=np.meshgrid(om,om,indexing="ij")
r2=ox**2+oy**2
ds=pos[:,None,:]-pos[None,:,:]
valid=np.array([np.all((2*np.arange(32)[:,None]+pos[:,a]>=0)&
                           (2*np.arange(32)[:,None]+pos[:,a]<64),axis=0)
                for a in []]) if False else None
mask=np.ones((15,15))
for ax in range(2):
    ok=(2*np.arange(32)[:,None]+pos[:,ax]>=0)&(2*np.arange(32)[:,None]+pos[:,ax]<64)
    mask*=ok.astype(float).T@ok.astype(float)/32
B=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
B/=np.linalg.norm(B,axis=1)[:,None]
wb=np.einsum("ac,oci->oai",B,w)
def spatial(a,blur,k0):
    p=(r2+k0*k0)**(-a/2)*np.exp(-blur*blur*r2)
    c=np.fft.ifft2(p).real
    c/=c[0,0]
    return c[ds[:,:,0]%N,ds[:,:,1]%N],c
def calc(t,pad=True):
    a,blur,lk,c1,c2,rho=t
    S,_=spatial(a,blur,np.exp(lk))
    if pad: S=S*mask
    C=np.array([[1,0,0],[0,np.exp(c1),np.tanh(rho)*np.exp((c1+c2)/2)],
                 [0,np.tanh(rho)*np.exp((c1+c2)/2),np.exp(c2)]])
    e=np.einsum("oai,ab,ij,obj->o",wb,C,S,wb)
    return e,S,C
bounds=[(1.8,3.1),(.05,.8),(np.log(.025),np.log(.18)),
        (np.log(.002),np.log(.15)),(np.log(.004),np.log(.25)),(-1.5,1.5)]
t0=[2.4,.35,np.log(.06),np.log(.025),np.log(.06),0]
fits=[]
for exponent in [0.,.5,1.]:
    for pad in [False,True]:
        def obj(t):
            e,_,_=calc(t,pad)
            z=.5*np.log(e)-exponent*np.log(n2)
            # Modest regularization avoids inferring an arbitrary spectrum from only 32 filters.
            prior=.003*((t[0]-2.4)/.5)**2+.003*((t[1]-.4)/.3)**2+.002*((t[2]-np.log(.06))/.8)**2
            return np.mean((z-z.mean())**2)+prior
        res=minimize(obj,t0,method="L-BFGS-B",bounds=bounds)
        e,S,C=calc(res.x,pad)
        z=.5*np.log(e)-exponent*np.log(n2)
        a,blur,lk,c1,c2,rho=res.x
        _,c=spatial(a,blur,np.exp(lk))
        print("norm exponent",exponent,"padding",pad,
              "alpha/blur/k0",np.round([a,blur,np.exp(lk)],4),
              "chrom",np.round(C[1:,1:],5).tolist(),
              "log-RMS spread",round(z.std(),4),"r1,r2",np.round(c[0,1:3],4))
        if exponent==1 and pad:
            np.savez("/work/prior_fit.npz",params=res.x,basis=B,spatial=S,color=C,mask=mask,positions=pos,sel=sel)
            print("relative rms",np.round(np.sqrt(e)/n2,3))
            P=np.linalg.solve(S[np.ix_(sel,sel)],S[sel,:])
            u=np.einsum("oai,ji->oaj",wb,P)
            ep=np.einsum("oai,ab,ij,obj->o",u,C,S[np.ix_(sel,sel)],u)
            print("energy fractions",np.round(ep/e,3))
            print("left and right predictors for middle-row outer pixels:")
            print(np.round(P[:,5].reshape(3,3),3))
            print(np.round(P[:,9].reshape(3,3),3))
S=D["conv1_w"].sum(axis=(2,3))
A=np.column_stack([np.ones(32),-S])
p=np.linalg.lstsq(A,D["conv1_b"],rcond=None)[0]
print("Bias/DC weight regression: intercept, implied RGB mean",np.round(p,4),
      "residual std",np.std(A@p-D["conv1_b"]))
