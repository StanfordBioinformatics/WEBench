# WHY: Check whether Adam-style weight-only preconditioning changes the inferred suppressive class set.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
z=np.load("/work/weights.npz")
G=np.repeat(np.eye(4),24,axis=0); b=z["conv4_b"]; B=np.column_stack([G,b])
proj=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
def collapse(a):
    kh,kw=a.shape[-2:]
    return np.einsum("oihw,h,w->oi",a,1-np.abs(np.arange(kh)-(kh-1)/2)/8,
                     1-np.abs(np.arange(kw)-(kw-1)/2)/8)
A5=collapse(z["conv5_w"]); A6=collapse(z["conv6_w"])
C=collapse(z["conv4_w"]); A4=np.zeros((96,96))
for g in range(4):A4[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1)]
mu0=-np.cov(A5.sum(1),z["conv5_b"])[0,1]/np.var(A5.sum(1),ddof=1)
beta=(z["conv5_b"]+mu0*A5.sum(1)).mean()
ref=mu0+np.linalg.solve(A5.T@A5+.03*np.eye(96),A5.T@(beta-z["conv5_b"]-mu0*A5.sum(1)))
r=proj(A4@ref)
F1=z["fc1_w"]; F2=z["fc2_w"]; Fc=F2-F2.mean(0)
linear=Fc@F1@A6@A5
relay=np.maximum(np.maximum(np.maximum(F2,0)@F1,0)@A6,0)@A5
relay-=relay.mean(0)
diagvar=(Fc*Fc).mean(0)@(F1*F1)@np.square(z["conv6_w"]).sum((2,3))@np.square(z["conv5_w"]).sum((2,3))
for kind,d in [("linear",linear),("relay",relay)]:
    for pre in ["none","rms_half","rms","diagvar","column5","signsoft"]:
        if pre=="none":D=d
        elif pre=="rms_half":D=d/np.maximum(np.mean(d*d,0),1e-12)**.25
        elif pre=="rms":D=d/np.maximum(np.mean(d*d,0),1e-12)**.5
        elif pre=="diagvar":D=d/np.sqrt(diagvar)
        elif pre=="column5":D=d/np.sqrt(np.square(z["conv5_w"]).sum((0,2,3)))
        elif pre=="signsoft":D=np.tanh(d/np.std(d,axis=1,keepdims=True))
        D-=D.mean(0)
        V=proj(D.T); V/=np.linalg.norm(V,axis=0)
        ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
        fits=[]
        for ix in combinations(range(16),3):
            co,err=nnls(-V[:,ix],r); fits.append((err,ix,np.round(co,2)))
        fits.sort(key=lambda t:t[0])
        print(kind,pre,"ridge",np.round(ridge,2))
        print("top",[(round(t[0],3),t[1],t[2].tolist()) for t in fits[:3]])
np.savez("/work/reference_analysis.npz",r=r,ref=ref,A4=A4,A5=A5,A6=A6,linear=linear,relay=relay,B=B)
