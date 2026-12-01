# WHY: Construct reverse-weight receptive-field templates using a fixed transpose-and-clip rule; no source-network forward computation.
import numpy as np
from scipy.ndimage import zoom
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def trans(T,K,stride=1,dilation=1,groups=1):
    # T is a weight-derived direction, not a measured activation.
    n,o,h,w=T.shape
    oo,ip,kh,kw=K.shape
    assert oo==o
    i=ip*groups
    out=np.zeros((n,i,(h-1)*stride+(kh-1)*dilation+1,(w-1)*stride+(kw-1)*dilation+1))
    for a in range(kh):
        for b in range(kw):
            for g in range(groups):
                sl=slice(g*(o//groups),(g+1)*(o//groups))
                z=np.einsum("nohw,oi->nihw",T[:,sl],K[sl,:,a,b],optimize=True)
                out[:,g*ip:(g+1)*ip,a*dilation:a*dilation+h*stride:stride,b*dilation:b*dilation+w*stride:stride]+=z
    return out
def normkern(K):
    return K/np.maximum(np.sqrt((K*K).sum((1,2,3),keepdims=True)),1e-12)
def decode(mode):
    A=W["fc2_w"]-W["fc2_w"].mean(0)
    R=A@W["fc1_w"]
    R=np.maximum(R,0)[:,:,None,None]
    for layer in [6,5,4,3,2,1]:
        K=W[f"conv{layer}_w"]
        if mode.startswith("norm"): K=normkern(K)
        old=R
        R=trans(R,K,stride=2 if layer in (1,2) else 1,dilation=2 if layer==3 else 1,groups=4 if layer==4 else 1)
        if layer==4:
            R[:,:,1:-1,1:-1]+=old
        if layer>1:
            if "center" in mode: R=R-R.mean(0,keepdims=True)
            R=np.maximum(R,0)
            R/=np.maximum(np.sqrt((R*R).mean((1,2,3),keepdims=True)),1e-12)
        if layer==4:
            R=np.repeat(np.repeat(R,2,axis=2),2,axis=3)/4
    return R
chars=" .:-=+*#%@"
saved={}
for mode in ["raw","norm","norm_center"]:
    R=decode(mode)
    saved[mode]=R
    print("\nMODE",mode,"shape",R.shape)
    # Compact luminance templates, normalized separately for display.
    for j in range(12):
        Y=R[j].mean(0)
        Y=zoom(Y,(23/Y.shape[0],23/Y.shape[1]),order=1)
        lo,hi=np.percentile(Y,[3,97])
        Z=np.clip(((Y-lo)/max(hi-lo,1e-12)*9).astype(int),0,9)
        print("unit",j,"mean RGB",np.round(R[j].mean((1,2)),3),"std RGB",np.round(R[j].std((1,2)),3))
        if mode=="norm_center" or j in [1,2,6,7,8,9,10,11]:
            print("\n".join("".join(chars[v] for v in row) for row in Z))
np.savez_compressed("/work/reverse_templates.npz",**saved)
