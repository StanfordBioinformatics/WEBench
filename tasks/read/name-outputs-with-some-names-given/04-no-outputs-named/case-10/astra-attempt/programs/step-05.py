# WHY: Form spatial composite filters by adjoint weight multiplication, starting from classifier rows.
# These are weight-derived templates, not network activations or evaluations of images.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
W=np.load("/work/weights.npz")
def adjoint_full(T, K, stride=1, dilation=1, groups=1):
    n,co,h,w=T.shape
    _,ci,kh,kw=K.shape
    oh=(h-1)*stride+(kh-1)*dilation+1
    ow=(w-1)*stride+(kw-1)*dilation+1
    R=np.zeros((n,ci*groups,oh,ow))
    og=co//groups
    for a in range(kh):
        for b in range(kw):
            for g in range(groups):
                z=np.einsum("nohw,oi->nihw",
                    T[:,g*og:(g+1)*og],K[g*og:(g+1)*og,:,a,b],optimize=True)
                R[:,g*ci:(g+1)*ci,a*dilation:a*dilation+h*stride:stride,
                  b*dilation:b*dilation+w*stride:stride]+=z
    return R
def norm(T):
    return T/(np.sqrt(np.mean(T*T,axis=tuple(range(1,T.ndim)),keepdims=True))+1e-12)
F=W["fc2_w"]; C=F-F.mean(0)
D=C@W["fc1_w"]
saved={}
for mode in ["signed","rectified"]:
    T=D[:,:,None,None]
    for i in [6,5,4,3,2,1]:
        if mode=="rectified": T=np.maximum(T,0)
        if i==3:
            T=np.repeat(np.repeat(T,2,axis=2),2,axis=3)/4
        R=adjoint_full(T,W[f"conv{i}_w"],stride=2 if i in [1,2] else 1,
                       dilation=2 if i==3 else 1,groups=4 if i==4 else 1)
        if i==4:
            R[:,:,1:-1,1:-1]+=T
        T=norm(R)
        saved[f"{mode}_layer{i-1}"]=T
    print("\nMODE",mode, "template shape",T.shape)
    print("RGB spatial means",np.round(T.mean((2,3)),3))
    for u in range(12):
        L=gaussian_filter(T[u].mean(0),2)
        L=zoom(L, (20/L.shape[0],28/L.shape[1]),order=1)
        q=np.quantile(np.abs(L),0.98)+1e-12
        chars=np.array(list(" .:-=+*#%@"))
        idx=np.clip(np.round(4.5+4.5*L/q),0,9).astype(int)
        print("unit",u)
        print("\n".join("".join(chars[r]) for r in idx))
np.savez("/work/spatial_backprojections.npz",**saved)
