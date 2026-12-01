# WHY: Form spatial transpose-weight products from class weight directions.
# These are algebraic filter templates, not forward activations for any input.
import numpy as np
from scipy.ndimage import zoom
D=np.load("/work/weights_copy.npz")
def trans(r,k,stride=1,dilation=1,groups=1):
    n,o,h,w=r.shape
    oo,ii,kh,kw=k.shape
    z=np.zeros((n,ii*groups,(h-1)*stride+(kh-1)*dilation+1,
                              (w-1)*stride+(kw-1)*dilation+1))
    for g in range(groups):
        a=r[:,g*(o//groups):(g+1)*(o//groups)]
        for y in range(kh):
            for x in range(kw):
                v=np.einsum("nohw,oi->nihw",a,k[g*(o//groups):(g+1)*(o//groups),:,y,x],optimize=True)
                z[:,g*ii:(g+1)*ii,y*dilation:y*dilation+h*stride:stride,
                  x*dilation:x*dilation+w*stride:stride]+=v
    return z
def norm(r):
    return r/np.maximum(np.sqrt(np.mean(r*r,axis=(1,2,3),keepdims=True)),1e-12)
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
out={}
for mode in ["clip","balanced","signed"]:
    r=F.copy()
    if mode!="signed": r=np.maximum(r,0)
    r=(r@D["fc1_w"])[:,:,None,None]
    def prep(r):
        r=norm(r)
        if mode=="balanced": r-=r.mean(axis=0,keepdims=True)
        if mode!="signed": r=np.maximum(r,0)
        return r
    for layer in [6,5]:
        r=trans(prep(r),D[f"conv{layer}_w"])
    r=prep(r)
    q=trans(r,D["conv4_w"],groups=4)
    q[:,:,1:-1,1:-1]+=r
    r=prep(q)
    r=np.repeat(np.repeat(r,2,axis=2),2,axis=3)/4
    r=trans(r,D["conv3_w"],dilation=2)
    r=trans(prep(r),D["conv2_w"],stride=2)
    r=trans(prep(r),D["conv1_w"],stride=2)
    out[mode]=r
    print(mode,r.shape)
    h,w=r.shape[2:]
    regions={"all":(slice(None),slice(None)),
             "core":(slice(h//3,2*h//3),slice(w//3,2*w//3))}
    for key,(yy,xx) in regions.items():
        a=r[:,:,yy,xx].mean(axis=(2,3))
        a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
        print(key,"RGB",np.round(a,3))
np.savez("/work/spatial_templates.npz",**out)
print("Balanced template luminance, block-averaged (within-template scale)")
r=out["balanced"]
for u in range(12):
    a=r[u].mean(axis=0)
    a=a[:92,:92].reshape(23,4,23,4).mean(axis=(1,3))
    lo,hi=np.quantile(a,[.05,.95])
    idx=np.clip(((a-lo)/(hi-lo)*9).astype(int),0,9)
    print("UNIT",u)
    for row in idx: print("".join(" .:-=+*#%@"[i] for i in row))
