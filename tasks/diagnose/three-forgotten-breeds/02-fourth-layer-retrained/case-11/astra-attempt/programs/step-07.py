# WHY: Test weight-only suppression alignments with padding-aware sums and class-specific gates.
import numpy as np
from itertools import combinations
from scipy.optimize import nnls
from scipy.special import expit
z=np.load("/work/weights.npz")
G=np.repeat(np.eye(4),24,axis=0); b=z["conv4_b"]; B=np.column_stack([G,b])
project=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
F1=z["fc1_w"]; F2=z["fc2_w"]; Fc=F2-F2.mean(0)
all_scores=[]
for edge in [0,1]:
    def collapse(a):
        kh,kw=a.shape[-2:]
        wy=1-edge*np.abs(np.arange(kh)-(kh-1)/2)/8
        wx=1-edge*np.abs(np.arange(kw)-(kw-1)/2)/8
        return np.einsum("oihw,h,w->oi",a,wy,wx)
    A5=collapse(z["conv5_w"]); A6=collapse(z["conv6_w"])
    A4=collapse(z["conv4_w"])
    r=project(A4.sum(1))
    print("\nEDGE",edge,"resid norm",np.linalg.norm(r))
    for strength in [0,.5,1,2,4,100]:
        def gate(x):
            if strength==0:return np.ones_like(x)
            if strength==100:return (x>0).astype(float)
            return expit(strength*x/(np.std(x,axis=1,keepdims=True)+1e-9))
        mh=gate(F2)
        q1=np.maximum(F2,0)@F1
        m6=gate(q1)
        q2=np.maximum(q1,0)@A6
        m5=gate(q2)
        d=(((Fc*mh)@F1)*m6)@A6
        d=(d*m5)@A5
        d-=d.mean(0)
        V=project(d.T);V/=np.linalg.norm(V,axis=0)
        ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
        fits=[]
        for ix in combinations(range(16),3):
            co,err=nnls(-V[:,ix],r)
            fits.append((err,ix,np.round(co,2)))
        fits.sort(key=lambda t:t[0])
        print("gate",strength,"ridge",np.round(ridge,2),"top",[(round(t[0],3),t[1],t[2].tolist()) for t in fits[:3]])
        all_scores.append(ridge)
np.save("/work/padding_gate_scores.npy",np.array(all_scores))
