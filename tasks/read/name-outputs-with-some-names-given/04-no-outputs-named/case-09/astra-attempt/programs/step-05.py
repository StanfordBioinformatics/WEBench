# WHY: Make spatial weight templates with channel-Gram spectral balancing.
# Every direction is derived from supplied weights; no network is evaluated.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def balanced(k,p):
    shape=k.shape
    a=k.reshape(shape[0],-1)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    floor=np.median(s)*0.5
    a=(u*(s/(s*s+floor*floor)**p))@v
    return a.reshape(shape)

def adj(d,k,stride=1,dilation=1):
    n,co,h,w=d.shape
    _,ci,kh,kw=k.shape
    oh=(h-1)*stride+dilation*(kh-1)+1
    ow=(w-1)*stride+dilation*(kw-1)+1
    z=np.zeros((n,ci,oh,ow))
    for y in range(kh):
        for x in range(kw):
            z[:,:,y*dilation:y*dilation+h*stride:stride,x*dilation:x*dilation+w*stride:stride]+=np.einsum("noyx,oi->niyx",d,k[:,:,y,x],optimize=True)
    return z
def norm(d):
    return d/np.maximum(np.sqrt(np.mean(d*d,axis=tuple(range(1,d.ndim)),keepdims=True)),1e-12)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
res={}
for p in [0.25,0.5,0.75,1.0]:
    k={i:balanced(W[f"conv{i}_w"],p) for i in [1,2,3,5,6]}
    k4=np.zeros((96,96,3,3))
    for g in range(4):
        k4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
    k4[:,:,1,1]+=np.eye(96)
    k[4]=balanced(k4,p)
    for clip in [False,True]:
        d=F@balanced(W["fc1_w"],p)
        if clip:d=np.maximum(d,0)
        d=norm(d)[:,:,None,None]
        for i in [6,5,4,3,2,1]:
            if i==3:d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
            d=adj(d,k[i],stride=2 if i<=2 else 1,dilation=2 if i==3 else 1)
            if clip and i!=1:d=np.maximum(d,0)
            d=norm(d)
        key=f"p{p}_clip{clip}"
        res[key]=d
        sm=gaussian_filter(d,(0,0,3,3))
        rgb=sm[:,:,24:72,24:72].mean(axis=(2,3))
        rgb-=rgb.mean(axis=0)
        print(key,"central RGB, luminance, warm:\n",np.column_stack((rgb,rgb.sum(axis=1),rgb[:,0]-rgb[:,2])))
np.savez("/work/balanced_spatial_templates.npz",**res)
a=res["p0.5_clipTrue"]
a=gaussian_filter(a,(0,0,3,3))
a-=a.mean(axis=0)
chars=" .:-=+*#%@"
for u in range(12):
    m=a[u].mean(axis=0)[::4,::4]
    idx=np.clip(np.round((m/max(np.max(np.abs(m)),1e-12)+1)*4.5),0,9).astype(int)
    print("UNIT",u)
    for row in idx:print("".join(chars[i] for i in row))
