# WHY: Compose transposed convolution kernels into spatial weight templates; no forward network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
w=np.load("/work/weights.npz")
def trans(d,k,stride=1,dil=1):
    n,o,h,ww=d.shape
    oo,ii,kh,kw=k.shape
    out=np.zeros((n,ii,(h-1)*stride+(kh-1)*dil+1,(ww-1)*stride+(kw-1)*dil+1),np.float32)
    for y in range(kh):
        for x in range(kw):
            v=np.einsum("nohw,oi->nihw",d,k[:,:,y,x].astype(np.float32),optimize=True)
            out[:,:,y*dil:y*dil+(h-1)*stride+1:stride,x*dil:x*dil+(ww-1)*stride+1:stride]+=v
    return out
def norm(d):
    return d/(np.sqrt((d*d).sum((1,2,3),keepdims=True))+1e-12)
templates={}
for mode in ["linear","positive","sparse"]:
    f=w["fc2_w"]-w["fc2_w"].mean(0)
    if mode!="linear": f=np.maximum(f,0)
    if mode=="sparse":
        f=np.where(f>=np.quantile(f,.9,axis=1,keepdims=True),f,0)
    d=(f@w["fc1_w"])[:,:,None,None].astype(np.float32)
    if mode!="linear":d=np.maximum(d,0)
    d=norm(d)
    for i in [6,5,4,3,2,1]:
        if i==4:
            z=np.pad(d,((0,0),(0,0),(1,1),(1,1)))
            for g in range(4):
                z[:,g*24:g*24+24]+=trans(d[:,g*24:g*24+24],w["conv4_w"][g*24:g*24+24])
            d=z
        else:
            d=trans(d,w[f"conv{i}_w"],stride=2 if i in [1,2] else 1,dil=2 if i==3 else 1)
        if mode!="linear" and i!=1:d=np.maximum(d,0)
        d=norm(d)
        if i==4:d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
        if i in [6,5,4,3,2]:templates[f"{mode}_layer{i}"]=d.copy()
    templates[mode]=d.copy()
np.savez("/work/spatial_templates.npz",**templates)
chars=" .:-=+*#%@"
for mode in ["positive","sparse"]:
    d=templates[mode]
    d=d-d.mean(0)
    print("\nMODE",mode)
    for u in range(12):
        a=gaussian_filter(d[u].sum(0),2)
        a=zoom(a,(24/a.shape[0],24/a.shape[1]),order=1)
        scale=max(np.max(abs(a)),1e-12)
        idx=np.clip(np.rint((a/scale*.5+.5)*(len(chars)-1)),0,len(chars)-1).astype(int)
        print("UNIT",u,"mean RGB",d[u].mean((1,2))*10000)
        for row in idx:print("".join(chars[i] for i in row))
