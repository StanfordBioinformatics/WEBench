
import numpy as np
def adjoint(D,K,insize,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,ho,wo=D.shape
    cout,ci,kh,kw=K.shape
    hi,wi=insize
    R=np.zeros((n,ci*groups,hi,wi))
    for g in range(groups):
        oc=slice(g*co//groups,(g+1)*co//groups)
        ic=slice(g*ci,(g+1)*ci)
        for y in range(kh):
            iy=np.arange(ho)*stride+y*dilation-pad[0]
            vy=(iy>=0)&(iy<hi)
            for x in range(kw):
                ix=np.arange(wo)*stride+x*dilation-pad[1]
                vx=(ix>=0)&(ix<wi)
                z=np.einsum("nohw,oi->nihw",D[:,oc][:,:,vy][:,:,:,vx],K[oc,:,y,x],optimize=True)
                yy=iy[vy];xx=ix[vx]
                R[:,ic,yy[:,None],xx[None,:]]+=z
    return R
