import numpy as np
def right_kernel(coeff,K):
    n,co,h,ww=coeff.shape
    ci=K.shape[1]; kh,kw=K.shape[2:]; ph=kh//2; pw=kw//2
    out=np.zeros((n,ci,h,ww))
    for a in range(kh):
        dy=a-ph; oy0=max(0,-dy); oy1=min(h,h-dy)
        for b in range(kw):
            dx=b-pw; ox0=max(0,-dx); ox1=min(ww,ww-dx)
            out[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx]+=np.einsum("nohw,oi->nihw",coeff[:,:,oy0:oy1,ox0:ox1],K[:,:,a,b],optimize=True)
    return out
