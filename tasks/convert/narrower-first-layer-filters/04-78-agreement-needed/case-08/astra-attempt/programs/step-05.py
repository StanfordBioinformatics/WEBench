# WHY: Assess colour-metric uncertainty from folded kernel norms alone.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
A=np.load("/work/padding_geometry.npz")
w=D["conv1_w"]; Q=A["Q"]; pos=A["pos"]; mask=A["mask"]
wc=np.einsum("ac,ocij->oaij",Q,w).reshape(32,3,15)
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
dy=pos[:,None,0]-pos[None,:,0]
dx=pos[:,None,1]-pos[None,:,1]

def matrices(p,kappa):
    spectrum=(r2+kappa**2)**(-p[0]/2)*np.exp(-p[1]**2*r2)
    cv=np.fft.ifft2(spectrum).real
    cv/=cv[0,0]
    C=cv[dy%N,dx%N]
    s=np.exp(p[2:5]/2)
    L=np.diag(s)
    L[1,0]=s[1]*p[5]
    L[2,0]=s[2]*p[6]
    L[2,1]=s[2]*p[7]
    K=L@L.T
    return C,K

saved={}
for kappa in [.025,.04,.06545]:
    for reg in [0.0,0.15]:
        def resid(p):
            C,K=matrices(p,kappa)
            G=np.einsum("oai,ij,obj->oab",wc,C*mask,wc)
            norms=np.einsum("oab,ab->o",G,K)
            return np.r_[np.log(norms),reg*p[5:]]
        p0=np.r_[2.9,.45,np.log([4.1,.175,.037]),0.,0.,0.]
        low=np.r_[1.5,0.,[-4.]*3,[-2.]*3]
        high=np.r_[4.5,1.,[3.]*3,[2.]*3]
        opt=least_squares(resid,p0,bounds=(low,high),max_nfev=200)
        C,K=matrices(opt.x,kappa)
        Krgb=Q.T@K@Q
        corr=Krgb/np.sqrt(np.outer(np.diag(Krgb),np.diag(Krgb)))
        print("\nkappa",kappa,"reg",reg,"alpha/blur",np.round(opt.x[:2],5),
              "spread",round(np.sqrt(np.mean(opt.fun[:32]**2)),5))
        print("Colour metric in opponent basis:\n",np.round(K,5))
        print("RGB correlation:\n",np.round(corr,5))
        print("Squared kernel norms:",np.round(np.exp(opt.fun[:32]),3))
        if reg==.15:
            key=str(kappa)
            saved["C_"+key]=C
            saved["K_"+key]=Krgb
            saved["params_"+key]=opt.x
np.savez("/work/inferred_metrics.npz",**saved)
