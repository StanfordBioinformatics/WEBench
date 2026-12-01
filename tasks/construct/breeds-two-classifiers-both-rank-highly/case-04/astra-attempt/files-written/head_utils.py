import numpy as np
def pullback(H,K):
    O,C,h,ww=H.shape
    c=K.shape[1];kh,kw=K.shape[2:];ph=kh//2;pw=kw//2
    R=np.zeros((O,c,h,ww))
    for a in range(kh):
        for b in range(kw):
            dy=a-ph;dx=b-pw
            oy0=max(0,-dy);oy1=min(h,h-dy)
            ox0=max(0,-dx);ox1=min(ww,ww-dx)
            R[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx]+=np.einsum(
                "ochw,ci->oihw",H[:,:,oy0:oy1,ox0:ox1],K[:,:,a,b],optimize=True)
    return R
